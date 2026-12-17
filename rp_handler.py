"""
RunPod Serverless handler for Meta SAM 3D Body + Meta SAM 3D Objects.
Caches gated HF weights on /runpod-volume/checkpoints (if mounted) and keeps both
models warm in VRAM across requests on >=32GB GPUs (L40S / A40 / A6000 / A100).
"""
from __future__ import annotations

import base64
import gc
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import runpod
import torch
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image

sys.path.insert(0, "/opt/sam-3d-body")

_BODY_STATE: dict | None = None
_OBJ_PIPE = None


def _ckpt_root() -> Path:
    vol = Path("/runpod-volume")
    if vol.exists() and os.access(str(vol), os.W_OK):
        root = vol / "checkpoints"
    else:
        root = Path("/tmp/checkpoints")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _has_large_vram() -> bool:
    return torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / 1e9) >= 32.0


def _get_body_estimator():
    global _BODY_STATE, _OBJ_PIPE
    if _BODY_STATE is not None:
        return _BODY_STATE
    if not _has_large_vram() and _OBJ_PIPE is not None:
        _OBJ_PIPE = None
        gc.collect()
        torch.cuda.empty_cache()

    ckpt = _ckpt_root() / "sam-3d-body-dinov3"
    if not (ckpt / "model.ckpt").exists() or not (ckpt / "assets" / "mhr_model.pt").exists():
        snapshot_download(repo_id="facebook/sam-3d-body-dinov3", local_dir=str(ckpt))

    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    model_b, model_cfg_b = load_sam_3d_body(
        checkpoint_path=str(ckpt / "model.ckpt"),
        mhr_path=str(ckpt / "assets" / "mhr_model.pt"),
    )
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model_b, model_cfg=model_cfg_b)
    _BODY_STATE = {
        "model": model_b,
        "estimator": estimator,
        "faces": np.asarray(estimator.faces, dtype=np.int32),
    }
    return _BODY_STATE


def _get_obj_pipeline():
    global _BODY_STATE, _OBJ_PIPE
    if _OBJ_PIPE is not None:
        return _OBJ_PIPE
    if not _has_large_vram() and _BODY_STATE is not None:
        _BODY_STATE = None
        gc.collect()
        torch.cuda.empty_cache()

    ckpt = _ckpt_root() / "sam-3d-objects"
    if not (ckpt / "checkpoints" / "pipeline.yaml").exists():
        snapshot_download(repo_id="facebook/sam-3d-objects", local_dir=str(ckpt))

    os.environ.setdefault("CONDA_PREFIX", "/usr/local/cuda")
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["LIDRA_SKIP_INIT"] = "true"
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import sam3d_objects  # noqa: F401

    cfg_obj = OmegaConf.load(str(ckpt / "checkpoints" / "pipeline.yaml"))
    cfg_obj.rendering_engine = "pytorch3d"
    cfg_obj.compile_model = False
    cfg_obj.workspace_dir = str(ckpt / "checkpoints")
    _OBJ_PIPE = instantiate(cfg_obj)
    return _OBJ_PIPE


def _decimate_keep_color(mesh: trimesh.Trimesh, target_tris: int):
    raw_tris = len(mesh.faces)
    has_vc = (
        hasattr(mesh.visual, "vertex_colors")
        and mesh.visual.vertex_colors is not None
        and len(mesh.visual.vertex_colors) == len(mesh.vertices)
    )
    if raw_tris <= target_tris or target_tris <= 100 or has_vc:
        if raw_tris > target_tris * 2:
            import fast_simplification

            ratio = max(0.01, min(0.99, 1.0 - (target_tris / float(raw_tris))))
            v, f = fast_simplification.simplify(
                np.asarray(mesh.vertices, np.float32),
                np.asarray(mesh.faces, np.int32),
                target_reduction=ratio,
            )
            out = trimesh.Trimesh(vertices=v, faces=f, process=True)
            out.fix_normals()
            return out, raw_tris, len(out.faces)
        mesh.fix_normals()
        return mesh, raw_tris, raw_tris
    import fast_simplification

    ratio = max(0.01, min(0.99, 1.0 - (target_tris / float(raw_tris))))
    v, f = fast_simplification.simplify(
        np.asarray(mesh.vertices, np.float32),
        np.asarray(mesh.faces, np.int32),
        target_reduction=ratio,
    )
    out = trimesh.Trimesh(vertices=v, faces=f, process=True)
    out.fix_normals()
    return out, raw_tris, len(out.faces)


def _to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    sid = str(inp.get("scene") or "scene")
    focal_mm = float(inp.get("focal_mm") or 35.0)
    target_tris = int(inp.get("target_tris") or 5000)
    instances = list(inp.get("instances") or [])

    rgb_img = Image.open(io.BytesIO(base64.b64decode(inp["image_b64"]))).convert("RGB")
    rgb_np = np.asarray(rgb_img)
    img_bgr = rgb_np[:, :, ::-1].copy()
    h_im, w_im = rgb_np.shape[:2]

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    peak_vram = 0.0
    out_instances = []

    # Phase 1: SAM 3D Body
    people_items = [it for it in instances if it.get("kind") == "person"]
    t_body = 0.0
    if people_items:
        state_b = _get_body_estimator()
        estimator = state_b["estimator"]
        faces_mhr = state_b["faces"]
        f_px = w_im * (focal_mm / 36.0)
        cam_int_t = torch.tensor(
            [[[f_px, 0.0, w_im * 0.5], [0.0, f_px, h_im * 0.5], [0.0, 0.0, 1.0]]],
            dtype=torch.float32,
        )
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for it in people_items:
            mask_arr = (
                np.asarray(Image.open(io.BytesIO(base64.b64decode(it["mask_b64"]))).convert("L")) > 127
            ).astype(np.uint8)
            bbox = np.array([it["box_px"]], dtype=np.float32)
            outputs = estimator.process_one_image(img_bgr, bboxes=bbox, masks=mask_arr[None, :, :], cam_int=cam_int_t)
            if not outputs:
                continue
            out0 = outputs[0]
            verts = np.asarray(out0["pred_vertices"], dtype=np.float32)
            cam_t = np.asarray(out0.get("pred_cam_t", [0.0, 0.0, 3.0]), dtype=np.float32).reshape(3)
            v_three = verts + cam_t[None, :]
            v_three[:, 1] = -v_three[:, 1]
            v_three[:, 2] = -v_three[:, 2]
            clean, rt, dt_tris = _decimate_keep_color(trimesh.Trimesh(vertices=v_three, faces=faces_mhr, process=False), target_tris)
            glb_bytes = clean.export(file_type="glb")
            out_instances.append({
                "id": it["id"],
                "kind": "person",
                "mask_id": it["mask_id"],
                "file": f"person_{it['id']}.glb",
                "raw_tris": int(rt),
                "decimated_tris": int(dt_tris),
                "raw_pose": None,
                "glb_b64": base64.b64encode(glb_bytes).decode("ascii"),
            })
        t_body = round(time.perf_counter() - t0, 2)
        peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / 1e9, 2))

    # Phase 2: SAM 3D Objects
    thing_items = [it for it in instances if it.get("kind") == "thing"]
    t_obj = 0.0
    if thing_items:
        pipe_obj = _get_obj_pipeline()
        from sam3d_objects.utils.visualization import SceneVisualizer

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        m_zy_inv = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
        for it in thing_items:
            mask_im = Image.open(io.BytesIO(base64.b64decode(it["mask_b64"]))).convert("L")
            mask_u8 = ((np.asarray(mask_im) > 127).astype(np.uint8) * 255)[..., None]
            rgba_np = np.concatenate([rgb_np[..., :3], mask_u8], axis=-1)
            out = pipe_obj.run(
                rgba_np,
                None,
                42,
                stage1_only=False,
                with_mesh_postprocess=False,
                with_texture_baking=False,
                with_layout_postprocess=False,
                use_vertex_color=True,
                stage1_inference_steps=None,
            )
            mesh = out.get("glb")
            if isinstance(mesh, list):
                mesh = mesh[0] if mesh else None
            if mesh is None:
                continue
            if isinstance(mesh, trimesh.Scene):
                geoms = mesh.dump(concatenate=False)
                mesh = trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()

            verts = np.asarray(mesh.vertices, dtype=np.float32).copy() @ m_zy_inv
            if hasattr(SceneVisualizer, "object_pointcloud") and out.get("rotation") is not None and out.get("translation") is not None and out.get("scale") is not None:
                pc = SceneVisualizer.object_pointcloud(
                    points_local=torch.from_numpy(verts).float().cuda().unsqueeze(0),
                    quat_l2c=out["rotation"],
                    trans_l2c=out["translation"],
                    scale_l2c=out["scale"],
                )
                verts = pc.points_list()[0].detach().cpu().numpy().astype(np.float32)
            else:
                if out.get("scale") is not None:
                    sc = _to_np(out["scale"]).astype(np.float32).reshape(-1)
                    verts *= (sc[0] if len(sc) == 1 else sc[:3])
                if out.get("rotation") is not None:
                    rot = _to_np(out["rotation"]).astype(np.float32)
                    if rot.shape == (3, 3):
                        verts = verts @ rot.T
                    elif rot.size == 4:
                        verts = verts @ trimesh.transformations.quaternion_matrix(rot.reshape(4))[:3, :3].astype(np.float32).T
                if out.get("translation") is not None:
                    verts += _to_np(out["translation"]).astype(np.float32).reshape(3)[None, :]

            verts[:, 0] = -verts[:, 0]
            verts[:, 2] = -verts[:, 2]
            raw_pose = {
                "scale": [round(float(v), 5) for v in _to_np(out["scale"]).reshape(-1)] if out.get("scale") is not None else None,
                "rotation": [round(float(v), 5) for v in _to_np(out["rotation"]).reshape(-1)] if out.get("rotation") is not None else None,
                "translation": [round(float(v), 5) for v in _to_np(out["translation"]).reshape(-1)] if out.get("translation") is not None else None,
            }
            mesh_world = trimesh.Trimesh(vertices=verts, faces=mesh.faces, visual=mesh.visual, process=False)
            clean, rt, dt_tris = _decimate_keep_color(mesh_world, target_tris)
            glb_bytes = clean.export(file_type="glb")
            out_instances.append({
                "id": it["id"],
                "kind": "thing",
                "mask_id": it["mask_id"],
                "file": f"thing_{it['id']}.glb",
                "raw_tris": int(rt),
                "decimated_tris": int(dt_tris),
                "raw_pose": raw_pose,
                "glb_b64": base64.b64encode(glb_bytes).decode("ascii"),
            })
        t_obj = round(time.perf_counter() - t0, 2)
        peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / 1e9, 2))

    total_tris = sum(x["decimated_tris"] for x in out_instances)
    return {
        "scene": sid,
        "model": "facebook/sam-3d-body-dinov3 + facebook/sam-3d-objects",
        "gpu_name": gpu_name,
        "body_sec": t_body,
        "objects_sec": t_obj,
        "inference_sec": round(t_body + t_obj, 2),
        "peak_vram_gb": peak_vram,
        "total_tris": total_tris,
        "instances": out_instances,
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

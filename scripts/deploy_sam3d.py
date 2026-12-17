"""
RunPod Serverless SAM 3D deployment manager (RunPod REST API v2).
Reads RUNPOD_API_KEY and HF_TOKEN from ../../.env.runpod (never printed or committed).
Creates a 25 GB Network Volume (sam3d-models) + Serverless Endpoint (igenai-sam3d-worker)
and writes RUNPOD_SAM3D_ENDPOINT_ID into ../../.env.runpod.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT.parent / ".env.runpod"
STATE_FILE = ROOT / ".runpod_state.json"
API_BASE = "https://api.runpod.io"
IMAGE = "ghcr.io/neonserg/igenai-sam3d-worker:latest"


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip()
    if not env.get("RUNPOD_API_KEY"):
        raise RuntimeError(f"RUNPOD_API_KEY not found in {ENV_FILE}")
    return env


def save_endpoint_to_env(ep_id: str) -> None:
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    new_lines = [l for l in lines if not l.strip().startswith("RUNPOD_SAM3D_ENDPOINT_ID=")]
    new_lines.append(f"RUNPOD_SAM3D_ENDPOINT_ID={ep_id}")
    ENV_FILE.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def api(method: str, path: str, body=None, key: str | None = None):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "igenai-sam3d-deploy/1.0",
    }
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(API_BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def main():
    env = load_env()
    key = env["RUNPOD_API_KEY"]
    hf_token = env.get("HF_TOKEN", "").strip()
    state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}

    # 1. Create or reuse 25 GB Network Volume
    vol_id = state.get("volume_id")
    vol_dc = state.get("volume_dc")
    if vol_id:
        st, _ = api("GET", f"/v2/network-volumes/{vol_id}", key=key)
        if st != 200:
            vol_id = None

    if not vol_id:
        for dc in ["EU-RO-1", "EU-SE-1", "US-TX-3", "US-IL-1", "US-KS-2"]:
            print(f"[deploy] Creating 25GB Network Volume 'sam3d-models' in {dc}...", flush=True)
            st, res = api(
                "POST",
                "/v2/network-volumes",
                {"name": "sam3d-models", "size": 25, "dataCenter": dc},
                key=key,
            )
            if st in (200, 201):
                vol_id = res["id"]
                vol_dc = dc
                state.update({"volume_id": vol_id, "volume_dc": vol_dc, "volume_gb": 25})
                STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
                print(f"[deploy] Created Network Volume: {vol_id} ({dc}, 25 GB)", flush=True)
                break
            print(f"[deploy] DC {dc} failed ({st}): {res}", flush=True)
    if not vol_id:
        raise RuntimeError("Could not create RunPod Network Volume in any DC")

    # 2. Create or update Serverless Endpoint
    ep_env = {}
    if hf_token:
        ep_env = {"HF_TOKEN": hf_token, "HUGGINGFACE_HUB_TOKEN": hf_token}

    gpu_cfg = {
        "pools": ["ADA_48_PRO"],
        "count": 1,
        "minCudaVersion": "12.4",
        "excludedTypes": [
            "NVIDIA L40",
            "NVIDIA RTX 6000 Ada Generation",
            "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb",
        ],
    }
    payload = {
        "name": "igenai-sam3d-worker",
        "image": IMAGE,
        "type": "QUEUE",
        "disk": 30,
        "gpu": gpu_cfg,
        "scaling": {"type": "QUEUE_DELAY", "queueDelay": 4},
        "workers": {"min": 0, "max": 2, "idleTimeout": 20},
        "flashboot": "FLASHBOOT",
        "timeout": 600000,
        "mounts": {"network": [{"volumeId": vol_id}]},
    }
    if ep_env:
        payload["env"] = ep_env

    ep_id = state.get("endpoint_id")
    if ep_id:
        st, _ = api("GET", f"/v2/serverless/{ep_id}", key=key)
        if st != 200:
            ep_id = None

    if ep_id:
        patch_body = {
            "image": IMAGE,
            "gpu": gpu_cfg,
            "workers": payload["workers"],
            "timeout": payload["timeout"],
        }
        if ep_env:
            patch_body["env"] = ep_env
        st, res = api("PATCH", f"/v2/serverless/{ep_id}", patch_body, key=key)
        if st not in (200, 201):
            raise RuntimeError(f"PATCH endpoint {ep_id} failed ({st}): {res}")
        print(f"[deploy] Updated existing endpoint: {ep_id}", flush=True)
    else:
        st, res = api("POST", "/v2/serverless", payload, key=key)
        if st not in (200, 201):
            raise RuntimeError(f"Create serverless endpoint failed ({st}): {res}")
        ep_id = res["id"]
        state["endpoint_id"] = ep_id
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[deploy] Created Serverless Endpoint: {ep_id}", flush=True)

    st_chk, ep_info = api("GET", f"/v2/serverless/{ep_id}", key=key)
    print(f"[deploy] Verified GET /v2/serverless/{ep_id} -> HTTP {st_chk}", flush=True)
    save_endpoint_to_env(ep_id)
    print(f"[deploy] Saved RUNPOD_SAM3D_ENDPOINT_ID={ep_id} to .env.runpod", flush=True)


if __name__ == "__main__":
    main()

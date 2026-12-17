# RunPod Serverless Worker — Meta SAM 3D (Body + Objects)

Builds a ready-to-run CUDA 12.4 Docker image with PyTorch 2.4, `pytorch3d`, `gsplat`, `kaolin`, `detectron2`, `sam-3d-body`, and `sam-3d-objects` baked in.

## Setup (one-time)
1. Push this folder to a new GitHub repo (e.g. `Neonserg/igenai-sam3d-worker` on branch `main`). GitHub Actions automatically builds and pushes `ghcr.io/<owner>/<repo>:latest`.
2. Make the GHCR package visibility **Public** (or pass GHCR pull credentials to RunPod).
3. In RunPod Console → **Storage**, create a **25 GB Network Volume** (e.g. `sam3d-models`). On the first serverless job, gated checkpoints from Hugging Face (~14 GB) download automatically into `/runpod-volume/checkpoints`.
4. In RunPod Console → **Serverless → New Endpoint**:
   - Container Image: `ghcr.io/<owner>/<repo>:latest`
   - GPU: **48 GB Pro (L40S / A40 / A6000)** (keeps both Body + Objects warm in VRAM)
   - Network Volume: attach `sam3d-models` (mount path `/runpod-volume`)
   - Env Vars: `HF_TOKEN=hf_...`
   - Active Workers: `0`, Max Workers: `2`, Idle Timeout: `20s`, Execution Timeout: `600s`
5. Add `RUNPOD_SAM3D_ENDPOINT_ID=<endpoint_id>` to `.env.runpod`, then run from `bench/`:
   ```bash
   python algorithms/bench_sam3d.py --scenes truck,office --serverless
   ```

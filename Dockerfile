FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" \
    CONDA_PREFIX=/usr/local/cuda \
    CUDA_HOME=/usr/local/cuda \
    LIDRA_SKIP_INIT=true \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    libegl1 libgl1 libgles2 libgomp1 libglib2.0-0 libusb-1.0-0 libosmesa6 libsm6 \
    libx11-6 libxext6 libxrender1 libxi6 libxrandr2 libxcursor1 libxinerama1 libxfixes3 \
    git ninja-build && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/facebookresearch/sam-3d-body.git /opt/sam-3d-body && \
    git clone --depth 1 https://github.com/facebookresearch/sam-3d-objects.git /opt/sam-3d-objects

RUN python3 -c "import torch, torchvision, torchaudio; open('/tmp/c.txt','w').write(f'torch=={torch.__version__}\\ntorchvision=={torchvision.__version__}\\ntorchaudio=={torchaudio.__version__}\\nnumpy<2\\n')" && \
    rm -rf /usr/lib/python3/dist-packages/blinker* && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu124 -c /tmp/c.txt \
      runpod>=1.7.0 ninja fast-simplification trimesh huggingface_hub omegaconf einops yacs \
      pytorch-lightning lightning pyrender opencv-python-headless scikit-image timm dill pandas rich \
      hydra-core hydra-colorlog pyrootutils rootutils roma joblib seaborn loguru optree fvcore \
      iopath easydict plyfile point-cloud-utils spconv-cu124 webdataset braceexpand chump appdirs \
      networkx==3.2.1 'filelock>=3.16' open3d pymeshfix xatlas igraph Rtree einops-exts ftfy orjson \
      jsonlines jsonpickle smplx webcolors diffusers transformers==4.49.0 accelerate peft \
      xformers==0.0.28.post1 astor colorama deprecation h5py objsize pycocotools simplejson tomli \
      OpenEXR imath av fastavro fasteners randomname uri-template jsonpointer isoduration fqdn \
      exceptiongroup crcmod pygltflib warp-lang pyvista && \
    pip install --no-cache-dir --no-deps \
      'git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b' \
      'git+https://github.com/EasternJournalist/utils3d.git@3913c65d81e05e47b9f367250cf8c0f7462a0900' && \
    (pip install --no-cache-dir --no-deps kaolin==0.17.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.1_cu124.html || \
     pip install --no-cache-dir --no-deps kaolin==0.17.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu124.html || true) && \
    pip install --no-cache-dir --no-build-isolation --no-deps \
      'git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47' && \
    (pip install --no-cache-dir --no-build-isolation --no-deps \
      'git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7' || true) && \
    cd /opt/sam-3d-objects && pip install --no-cache-dir --no-deps -e . && \
    (pip install --no-cache-dir --no-build-isolation --no-deps 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' || true) && \
    rm -f /tmp/c.txt

RUN python3 -c "import runpod, trimesh, torch; from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap; print('SAM3D_WORKER_BUILD_OK', torch.__version__)"

WORKDIR /app
COPY rp_handler.py /app/rp_handler.py

CMD ["python3", "-u", "/app/rp_handler.py"]

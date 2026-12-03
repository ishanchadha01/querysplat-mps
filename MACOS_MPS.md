# Experimental macOS MPS setup

The upstream QuerySplat release targets Linux/CUDA. This checkout adds an experimental Apple Silicon path using PyTorch MPS and `mpsplat`, a Metal port of the `gsplat` API.

## Environment

```bash
git clone https://github.com/ishanchadha01/querysplat-mps.git
cd querysplat-mps
python3.12 -m venv .venv
.venv/bin/python -m pip install -U pip setuptools wheel
.venv/bin/python -m pip install -r requirements-macos.txt
```

The tested local environment is macOS 27.2.1 on an M3 with 16 GB unified memory, Python 3.12.8, and PyTorch 2.15.0. The Metal rasterizer and differentiable SSIM fallback both pass small forward/backward smoke tests.

## Checkpoints

The public QuerySplat checkpoint can be downloaded without authentication:

```bash
.venv/bin/hf download inspatio/querysplat \
  querysplat_vggto_1B_512_8192.safetensors \
  --local-dir checkpoints
```

VGGT-Omega is gated. Accept its terms in the browser, authenticate locally, and download it:

```bash
.venv/bin/hf auth login
.venv/bin/hf download facebook/VGGT-Omega \
  vggt_omega_1b_512.pt \
  --local-dir checkpoints
```

Do not paste a Hugging Face token into chat or commit it to the repository.

## Inference

Put two or more overlapping images of one scene in a folder, then run feed-forward inference first:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.infer \
  --device mps \
  --precision float16 \
  --config checkpoints/querysplat_vggto_1B_512_8192.yaml \
  --checkpoint checkpoints/querysplat_vggto_1B_512_8192.safetensors \
  --input_folder data/my_scene \
  --output_dir outputs/my_scene
```

The model predicts 524,288 Gaussians at 512×512 resolution and combines two roughly 4 GB checkpoints. The MPS default is mixed precision: QuerySplat uses float16 while the VGGT-Omega geometry backbone remains float32 for stable camera prediction. Start with two views and no TTO. A larger scene or TTO may still require a larger-memory Mac or a CUDA machine.

The MPS path is an experimental local adaptation, so its numerical output is not guaranteed to match the official CUDA implementation exactly.

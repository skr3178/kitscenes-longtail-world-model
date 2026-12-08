"""Sanity-check the venv: CUDA works on the Blackwell GPU, bf16 throughput, and the Wan2.2 diffusers classes import."""
import time

import torch

print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | cuda available: {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
print(f"GPU: {torch.cuda.get_device_name(0)} | capability {torch.cuda.get_device_capability(0)} | "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
print(f"arch list in this build: {torch.cuda.get_arch_list()}")

# bf16 matmul throughput (rough upper bound for diffusion-transformer speed)
n = 8192
a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
for _ in range(3):
    a @ b
torch.cuda.synchronize()
iters = 20
t0 = time.perf_counter()
for _ in range(iters):
    a @ b
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"bf16 matmul {n}x{n}: {2 * n**3 * iters / dt / 1e12:.1f} TFLOPS")

import diffusers
import transformers

print(f"diffusers {diffusers.__version__} | transformers {transformers.__version__}")
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline  # noqa: F401

print("Wan pipeline classes import OK")
print("ENV CHECK PASSED")

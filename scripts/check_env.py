"""
Check a freshly built GPU environment before a job trains, called by make_env.sh
"""

import importlib.metadata as md
import os
import torch
import triton
import fla.ops.kda  # noqa: F401 (fails here if the fla kernels do not import)

gpu = None
if os.environ.get("SLURM_JOB_ID"):
    assert torch.cuda.is_available(), "no CUDA device in this job"
    gpu = torch.cuda.get_device_name(0)
    assert os.environ["EXPECT_GPU"] in gpu, f"GPU {gpu!r}, expected {os.environ['EXPECT_GPU']}"
print(f"env OK: torch {torch.__version__}, triton {triton.__version__}, fla-core {md.version('fla-core')}, cluster {os.environ.get('CC_CLUSTER')}, gpu {gpu}")
"""Run Wonder3D/instant-nsr-pl/launch.py and report torch's peak GPU memory at exit.

CS535 fork, Task 4. Sibling of instantmesh_vram_wrap.py; launch.py itself is untouched.
Run from inside Wonder3D/instant-nsr-pl/; all arguments are passed through to launch.py.

CAVEAT: the counters cover only torch's caching allocator and exclude the CUDA context
(about 595 MiB on this host), so they undercount whole-GPU use. Compare with nvidia-smi
on the same run. Assumes a single-GPU, in-process fit (no DDP worker subprocesses).
"""

import atexit
import os
import runpy
import sys

import torch

# runpy.run_path does not prepend the script's directory to sys.path, so launch.py's
# `datasets`/`models`/`systems` imports would fail. Put the cwd first.
sys.path.insert(0, os.getcwd())


def _report():
    if not torch.cuda.is_available():
        return
    mib = 2 ** 20
    print(f"PEAK_TORCH_ALLOCATED_MIB {torch.cuda.max_memory_allocated() / mib:.0f}")
    print(f"PEAK_TORCH_RESERVED_MIB  {torch.cuda.max_memory_reserved() / mib:.0f}")


atexit.register(_report)
sys.argv = ["launch.py"] + sys.argv[1:]
runpy.run_path("launch.py", run_name="__main__")

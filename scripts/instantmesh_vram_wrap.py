"""Run InstantMesh's run.py and report torch's peak GPU memory at exit.

CS535 fork, milestone 3. 

All arguments after this script's path are passed straight through to run.py.

WHY THIS EXISTS: a bare run.py prints no memory figure at all, so the VRAM numbers in
CS535_README.md would otherwise be unverifiable by anyone reading them.

It was written when nvidia-smi was unusable on this host --

    Failed to initialize NVML: Driver/library version mismatch
    NVML library version: 595.99

(kernel module and NVML userspace library disagreeing after a driver update without a
reboot; every call exited 18 with no output, while CUDA itself kept working). A reboot
fixed that, but this stays useful: running it alongside nvidia-smi gives both the
in-process and whole-GPU figures for the SAME run, which is the only way to compare
them honestly.

CAVEAT for any number this prints: these counters cover only torch's caching allocator.
They EXCLUDE the CUDA context and any allocation nvdiffrast or onnxruntime make outside
torch. Measured on 2026-11-30 the gap was 595 MiB (torch reserved 21,958 vs nvidia-smi
22,553), i.e. this undercounts whole-GPU use by roughly 3%. Treat it as a floor.
"""

import atexit
import os
import runpy
import sys

import torch

# runpy.run_path does NOT prepend the script's directory to sys.path the way
# `python run.py` does, so InstantMesh's `from src.utils... import` fails with
# ModuleNotFoundError: No module named 'src'. Put the cwd (InstantMesh/) first.
sys.path.insert(0, os.getcwd())


def _report():
    if not torch.cuda.is_available():
        return
    mib = 2 ** 20
    print(f"PEAK_TORCH_ALLOCATED_MIB {torch.cuda.max_memory_allocated() / mib:.0f}")
    print(f"PEAK_TORCH_RESERVED_MIB  {torch.cuda.max_memory_reserved() / mib:.0f}")


atexit.register(_report)
sys.argv = ["run.py"] + sys.argv[1:]
runpy.run_path("run.py", run_name="__main__")

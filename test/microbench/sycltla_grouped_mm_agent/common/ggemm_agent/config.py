"""Paths and site settings, all overridable through environment variables.

GGEMM_AGENT_RUNS     shared work dir (jobs, build cache, slot locks)
                     default ~/aimod/ggemm_agent_runs
GGEMM_SYCL_TLA_DIR   sycl-tla checkout (v0.9)      default /mnt/aimod/subratag/sycl-tla
GGEMM_NODEFILE       compute nodes, one per line    default ~/PBS_NODEFILE
GGEMM_NODES          comma list, overrides the node file (short or full names)
GGEMM_TILES_PER_NODE PVC tiles per node (FLAT)      default 12
GGEMM_TILES          tiles this process may use on every node, e.g. "0-1" or
                     "2,3,4,5" (default all); give each harness its own range
GGEMM_NUMA_BIND      1 (default): run each evaluation under numactl on the NUMA
                     node of its tile, and builds on the NUMA node of the first
                     tile in GGEMM_TILES; 0: no binding
GGEMM_BUILDS_PER_NODE concurrent icpx builds/node   default 16
GGEMM_ONEAPI_MODULES "<module use dir>:<module>"    default the dle 2026.1.2.25 LKG
GGEMM_PYTHON         python on the compute nodes    default ~/miniforge3/bin/python3
GGEMM_AOT_DEVICE     ocloc device                   default pvc
GGEMM_KERNEL_SRC     directory holding the kernel sources that are tuned
                     (grouped_mm_kernel_impl.h, grouped_mm_kernels.h,
                     grouped_mm_util.cpp, grouped_mm_{m,k}_{bf16,fp16}.cpp);
                     default: the standalone kit
                     ~/ANL/distributed/kernels/sycltla_grouped_mm/include/ATen/native/xpu/grouped_mm/sycltla
                     if it exists, else this checkout's src/ATen/native/xpu/grouped_mm/sycltla
"""

import os
from pathlib import Path

HOME = Path.home()
COMMON_DIR = Path(__file__).resolve().parent.parent        # .../sycltla_grouped_mm_agent/common
AGENT_DIR = COMMON_DIR.parent                              # .../sycltla_grouped_mm_agent
REPO_DIR = AGENT_DIR.parent.parent.parent                  # torch-xpu-ops checkout
STANDALONE_KIT = HOME / "ANL/distributed/kernels/sycltla_grouped_mm"
_kernel_src = os.environ.get("GGEMM_KERNEL_SRC")
if _kernel_src:
    SRC_DIR = Path(_kernel_src).resolve()
elif (STANDALONE_KIT / "include/ATen/native/xpu/grouped_mm/sycltla/grouped_mm_kernel_impl.h").exists():
    SRC_DIR = STANDALONE_KIT / "include/ATen/native/xpu/grouped_mm/sycltla"
else:
    SRC_DIR = REPO_DIR / "src/ATen/native/xpu/grouped_mm/sycltla"
# include root for `#include <ATen/native/xpu/grouped_mm/sycltla/...>` (the kit's include/ or the repo's src/)
SRC_INCLUDE_ROOT = SRC_DIR.parents[4]
TUNER_DIR = REPO_DIR / "test/microbench/sycltla_grouped_mm_tune"
EVAL_DIR = COMMON_DIR / "eval"
PROD_HEADER = SRC_DIR / "grouped_mm_kernel_impl.h"

RUNS = Path(os.environ.get("GGEMM_AGENT_RUNS", str(HOME / "aimod/ggemm_agent_runs")))
SYCL_TLA = Path(os.environ.get("GGEMM_SYCL_TLA_DIR", "/mnt/aimod/subratag/sycl-tla"))
NODEFILE = Path(os.environ.get("GGEMM_NODEFILE", str(HOME / "PBS_NODEFILE")))
TILES_PER_NODE = int(os.environ.get("GGEMM_TILES_PER_NODE", "12"))
NUMA_BIND = os.environ.get("GGEMM_NUMA_BIND", "1") != "0"
BUILDS_PER_NODE = int(os.environ.get("GGEMM_BUILDS_PER_NODE", "16"))
ONEAPI_MODULES = os.environ.get(
    "GGEMM_ONEAPI_MODULES",
    "/opt/intel/OneAPI-prerelease/deep-learning-lkg/2026.1.2.25/modulefiles:dle/2026.1.2.25")
NODE_PYTHON = os.environ.get("GGEMM_PYTHON", str(HOME / "miniforge3/bin/python3"))
AOT_DEVICE = os.environ.get("GGEMM_AOT_DEVICE", "pvc")
# GGEMM_JIT=1: emit SPIR-V only (-fsycl-targets=spir64) so the runtime IGC compiles the kernels at first launch,
# instead of ocloc at build time. Diagnostic switch (2026-12-10 node image: system ocloc/IGC gives all-NaN AOT images).
JIT = os.environ.get("GGEMM_JIT", "0") == "1"
UNITRACE = os.environ.get("GGEMM_UNITRACE", str(HOME / "datavol/tools/pti-gpu-0.16.0-rc1/bin/unitrace"))

BUILD_TIMEOUT_S = int(os.environ.get("GGEMM_BUILD_TIMEOUT_S", "1200"))
RUN_TIMEOUT_S = int(os.environ.get("GGEMM_RUN_TIMEOUT_S", "900"))


def nodes():
    """Compute nodes to use (full host names)."""
    env = os.environ.get("GGEMM_NODES")
    if env:
        names = [n.strip() for n in env.split(",") if n.strip()]
    else:
        names = [l.strip() for l in NODEFILE.read_text().splitlines() if l.strip()]
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def tiles():
    """GPU tiles (FLAT indices) this process may use on each node."""
    spec = os.environ.get("GGEMM_TILES", "").strip()
    if not spec:
        return list(range(TILES_PER_NODE))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    bad = [t for t in out if not 0 <= t < TILES_PER_NODE]
    if bad:
        raise ValueError(f"GGEMM_TILES={spec}: tiles {bad} outside 0..{TILES_PER_NODE - 1}")
    return sorted(set(out))


def short(node):
    return node.split(".")[0]

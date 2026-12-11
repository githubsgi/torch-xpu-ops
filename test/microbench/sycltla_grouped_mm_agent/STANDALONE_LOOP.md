# Standalone tuning loop (branch `ggemm-agent/standalone`, 2026-12-09)

A single-harness tuning loop for the SYCL-TLA grouped GEMM that takes the kernel from the
standalone kit, scores candidates under training-like (cold operand) conditions on the
shape set of the agent evaluator, keeps every GPU tile busy, and ends in a promotion gate
that writes the winner back into the kit and the torch-xpu-ops sources.

It replaces the three-harness league (`ggemm_agent/league.py`): in 11 league periods only
Kernel Forge produced a new global best, Xe-Forge and KDA were strictly serial (one GPU tile
busy per harness, 5-12 min Claude sessions on the critical path), and a period cost 70-110
min for ~15-30 candidates per harness.

## What changed

| area | before (league, `ggemm-agent/v4-knobs`) | now |
|---|---|---|
| kernel source | `src/ATen/native/xpu/grouped_mm/sycltla` of this checkout | the standalone kit `~/ANL/distributed/kernels/sycltla_grouped_mm/include/...` (`GGEMM_KERNEL_SRC`, `config.SRC_DIR`); same bytes as PR 2358f4c1 today, so the .so cache stays valid |
| timing | warm: back-to-back launches on one operand set (weights stay in L2) | cold by default (`GGEMM_COLD=1`): every (case, op) owns >= 4 x L2 / footprint operand copies, launch i uses copy i % N (`agent_eval --cold`, same rule as the kit's `--cold`); `--warm` / `GGEMM_COLD=0` restores the old numbers |
| suites | search = 5 uniform cases | `screen` (3 cases: tp4ep4, ep8, 671b 8x512) added as the first rung; `search`, `all` unchanged (19 scored cases incl. the 671B 1024-2048 tokens/rank cases) |
| per-candidate rungs | one `search` run, 11 rounds | `screen` x 5 rounds -> below 0.99: done (keeps that score); else `search` x 5 rounds; admitted >= 1.01 -> asynchronous `all` x 11 rounds (`full_eval`), reused by the final report |
| LLM use | one candidate per Claude session; sessions block their worker | `--llm-concurrency` sessions at once (others workers do knob mutations); `--variants K` kernels per session (variants/vN/, one joint repair round for the failing ones), each a child node |
| workers | 4-8, capped at 16 (tiles shared by 3 harnesses) | default 12, up to 48 (all tiles of the allocation) |
| profiles | unitrace per expanded parent | reused from the nearest ancestor when the weakest op and its TFLOPS (within 3%) match |
| compile | host side at -O3 | host side at -O0 (`-Xarch_host -O0`): 107 -> 97 s on the login node, device image byte-identical |
| promotion | league verify + torch compile check, manual copy | `ggemm-promote`: N x `all` runs with fresh seeds, torch m/k x bf16/fp16 compile, staged kit build + `--preset check` (112 cases, fp16 too) on a node, `--install` copies the header into the kit and `src/`, rebuilds the bundle |

Not done, and why: splitting the kernel header so a dW-only edit rebuilds only the K-grouped
unit. Units already build in parallel, so the build phase takes as long as the slowest unit
(median 65 s on a compute node); the split would save build-slot CPU, not wall time.

## Where the time goes in one candidate (compute node, from the ledger of 4426 jobs)

| step | time |
|---|---|
| icpx of one unit (.so) | 65 s median, 35-148 s; host -O0 removes ~10% |
| build phase (units in parallel) | 69 s median when anything is new, 0 s when cached (63% unit reuse) |
| GPU run, `screen` / `search` / `all` | ~3 s / 10 s / 50 s (11 rounds, warm); cold adds the copy setup |
| ssh + module load + slot | ~5 s |
| Claude session (code change) | 1-5 min; no longer on the GPU critical path |

Compile-time breakdown measured on the login node for one m_rowB+m_colB unit (2026-12-09,
`~/.claude/jobs/dbf2b529/tmp/ctime`): full AOT 106.7 s; device-only to bitcode 56.5 s;
host-only 97.7 s (includes the device front-end pass that produces the integration header);
JIT (spir64) 98.7 s, so ocloc is only ~8 s; per-kernel device-code split 98.1 s; host -O0
97.0 s; host -O1 100.5 s. The remaining cost is the clang front-end (cute/cutlass template
instantiation) run once for the device and once for the host. A precompiled header does not
apply to `-fsycl` device compilation in this toolchain; reducing instantiations (one Cfg per
unit, bf16 only) is already done.

## Check the graphics compiler (IGC) of the node image first

The kernel is sensitive to the IGC the system `ocloc` (`/usr/bin/ocloc` -> `ocloc-25.18.1`, compute-runtime 25.18)
loads. Measured 2026-12-10 on Borealis:

| node image | libigc2 | result for this kernel |
|---|---|---|
| aicoe queue (x1002c*) | 2.40.13 | correct |
| workq queue (x1001c2*) and login nodes | 2.11.54 | **all outputs NaN**, AOT and JIT alike, with DLE 2026.1, 2026.2 and 2026.3 |
| aicoe UMD module `/opt/aurora/26.181.0/intel-gpu-umd/2026.06.19` | 2.34.4 | correct |
| user-space intel-graphics-compiler v2.43.9 (debs unpacked, system ocloc) | 2.43.9 | correct |

The IGC version is stamped into the device image (`zeInfo version: 1.53` for 2.11, 1.70 for 2.34, 1.73 for 2.40,
1.74 for 2.43), so `strings` on the `__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen` section tells which one built a `.so`.
Fix: point `GGEMM_ONEAPI_MODULES` at a modulefile that loads the DLE and prepends the newer `libigc.so.2` /
`libigdfcl.so.2` to `LD_LIBRARY_PATH` (examples in the run dir `standalone_loop/modulefiles/ggemm/`), and keep
one toolchain per `.so` cache: move `cache/so` and `cache/driver` aside when switching. `GGEMM_JIT=1` builds
SPIR-V only (runtime IGC compiles at first launch) and is a diagnostic for separating ocloc from runtime problems.
Always run a `--verify-only` smoke of the seed on every new node set before launching the loop.

## Build only on compute nodes

AOT kernels built on the login node (borealis-uan2) load on the GPU but compute nothing:
`--preset check` passed 16/112 cases with `got=-nan`, and the timings showed impossible
650 "TFLOPS". The login node resolves `ocloc` to `/usr/bin/ocloc` (system IGC), not the oneAPI
module's, so `-fsycl-targets=spir64_gen` embeds a device binary from a different IGC than the
nodes' driver 1.6.33578. The harness always compiled on compute nodes (build slots), and
`ggemm-promote` now does the same for the kit build, the check and the bundle. Use the login
node for syntax checks and timing comparisons only.

## Root the tree at the extended seed header

The production header (v4) reads only `kBarrierEvery` / `kSkipIdleSg`; the `cache_a`,
`cache_b`, `cache_pf` and `grf` knobs are silent no-ops with it, and `grf: 128` with 64
sub-groups fails to launch ("work-items in a work-group cannot exceed 512": the launch is
hard-wired to GRF-256). A first run of 2026-12-09 rooted at production spent its cache-hint
mutations measuring noise (one "1.025x" cache_b node was 1.0006x on `all`). Always pass
`--start-from kernel_forge/seeds/v4_knobs` (same kernel, Cfg-driven cache hints and GRF
mode) when `--all-knobs` or any cache/GRF knob is in play.

## Running it

```bash
# nodes: the compute nodes kill sessions of users without a running PBS job there
qsub -q aicoe -N ggemm-hold -l select=4:ncpus=208 -l walltime=12:00:00 \
     /mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/hold_nodes.sh   # writes .../standalone_loop/nodefile
export GGEMM_AGENT_RUNS=/mnt/aimod/subratag/ggemm_agent_runs
export GGEMM_NODEFILE=/mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/nodefile
cd /mnt/aimod/subratag/torch-xpu-ops-githubsgi/.claude/worktrees/ggemm-agent-standalone/test/microbench/sycltla_grouped_mm_agent

# one candidate by hand (production vs itself = noise estimate)
common/bin/ggemm-eval init /tmp/cand && common/bin/ggemm-eval run /tmp/cand --suite screen --rounds 5

# the loop: 4 nodes x 12 tiles -> 48 workers; 4 Claude sessions at once, 3 variants each
~/miniforge3/bin/python3 -m kernel_forge.mcts --workdir $GGEMM_AGENT_RUNS/standalone_loop/kf1 \
    --start-from kernel_forge/seeds/v4_knobs --all-knobs \
    --iterations 400 --workers 48 --llm-concurrency 4 --variants 3 --knob-ratio 0.3 \
    --model opus --max-llm-usd 60 --max-wall-min 480

# promotion gate for the best node (report.md names it), then install
common/bin/ggemm-promote $GGEMM_AGENT_RUNS/standalone_loop/kf1/nodes/<id> --runs 2 --min 1.01
common/bin/ggemm-promote $GGEMM_AGENT_RUNS/standalone_loop/kf1/nodes/<id> --install
```

`--start-from <cand dir>` roots the tree at an earlier winner (e.g. the league's
`league/global/p10_kernel_forge`) instead of production.

Offline test of the loop logic (fake LLM and evaluator, no GPU): `python -m kernel_forge.test_multi /tmp/kf_test`.

## Files

- `common/ggemm_agent/config.py`: `GGEMM_KERNEL_SRC`, `SRC_DIR`, `SRC_INCLUDE_ROOT`, `STANDALONE_KIT`
- `common/eval/agent_eval.cpp`: `--rotate N`, `--cold`, suite `screen`, per-op `rotate`/`copy_mb` in the JSON
- `common/ggemm_agent/evaluate.py`: `evaluate(..., cold=, rotate=)`, `GGEMM_COLD`, `GGEMM_ROTATE`, suite list, ledger fields
- `common/ggemm_agent/node_eval.py`: `--cold`/`--rotate` pass-through, `HOST_OPT_UNITS`
- `common/ggemm_agent/cli.py`: `ggemm-eval run --cold|--warm --rotate N`
- `common/ggemm_agent/promote.py`, `common/bin/ggemm-promote`
- `kernel_forge/mcts.py`, `kernel_forge/prompts.py` (`variants_prompt`, `repair_multi_prompt`, `SYSTEM_MULTI`), `kernel_forge/test_multi.py`

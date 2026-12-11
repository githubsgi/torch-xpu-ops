# standalone-20261210: same-toolchain re-score of the leaders (2026-12-11 06:19, IGC 2.43.9)

Every `full_eval` in this run set was measured with the toolchain of its own run, so the
Dec 9 nodes (IGC 2.40.13, aicoe queue) and the Dec 10/11 nodes (user-space IGC 2.43.9,
workq queue) are not directly comparable. Re-scored on `all`, 11 rounds, cold operands,
one tile each on x1001c2s3/s4/s6:

| node | score vs production | w13_fwd | origin |
|---|---|---|---|
| n12924   | **1.0141x** | 1.040x | knob: `m_rowB` sub-groups 8x4 -> 4x8 |
| n13377v2 | 1.0119x | 1.048x | Claude: `k_grouped` epilogue over two 2D-block store payloads |
| n106     | 1.0116x | 1.038x | knob: `k_grouped` cache_a=2 (published Dec 9 at 1.0142x on IGC 2.40.13) |

All three PASS the 28 hidden verification cases and rate IMPROVED.

`m_rowB` with a 4x8 sub-group layout is the single change behind most of the gain, and it
recurs in n5927, n9693 and n12924. The promotion gate for n12924 (`promotion_gate.md` in
its directory) is PROMOTABLE: full-suite 1.0135x, torch-xpu-ops kernels compile, and the
staged standalone kit passes 112/112 correctness plus both DeepSeek shape sets.

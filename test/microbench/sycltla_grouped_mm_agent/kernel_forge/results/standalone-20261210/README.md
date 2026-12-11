# Published winners of run standalone-20261210

source /mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/kf_run2

scores are vs production; the tree root (seed) measures 1.0002330253248581 on `all`, publish threshold 1.0102

| node | full (`all`, cold, 11 rounds) | search | note |
|---|---|---|---|
| n106 | 1.0142 | 1.0136 | knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2 |
| n13377v2 | 1.0141 | 1.0107 | grad_weight (k_grouped) now spreads its epilogue stores over two separate 2D-block store payloads instead of one shared  |
| n12924 | 1.0135 | 1.0114 | knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si |
| n5927 | 1.0129 | 1.0121 | knob sg on k_grouped: 256x256x32 sg4x8 pf3 wgs0 cb1 -> 256x256x32 sg8x4 pf3 wgs0 cb1 |
| n9693 | 1.0129 | 1.0110 | knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si ca2 |
| n12438v2 | 1.0118 | 1.0142 | The M-grouped kernel now passes `kStoreChains` and `kDeferLastWait` through to `gemm_tile`, and `m_rowB` and `m_colB` tu |
| n13575v2 | 1.0115 | 1.0177 | Added a Cfg switch `kDualStore`, turned on only for k_grouped through configs.json "extra". The grad_weight epilogue now |
| n13994v3 | 1.0115 | 1.0122 | In the M-grouped (fwd and dX) kernel, a group's last M tile with at most 128 rows now runs as a 128x256 tile over all 32 |
| n2909 | 1.0112 | 1.0115 | knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 |
| n1155v1 | 1.0105 | 1.0097 | Added the forward kernels' device-side wave-tail split to the grad_weight kernel, so a small last wave of grad_weight ti |

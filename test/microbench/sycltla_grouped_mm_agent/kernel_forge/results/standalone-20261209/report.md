# Kernel Forge (MCTS) run report

## Run

- workdir: `/mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/kf_run2`
- iterations: 3000 (target 3000); nodes admitted: 3122; failed attempts: 0
- actions: knob 2939, llm 61; outcomes: ok 3000
- LLM revisions: 64 claude sessions (incl. repairs), 3 repair rounds, spend $85.43 (budget $300, model opus)
- search suite `search`, final suite `all`, C=0.1, vloss=0.05, alpha 0.5->0.3 over 1000 root visits, workers 36, knob ratio 0.35
- production vs itself measured on `search`: 1.0008x; on `all`: 1.0002x

## Result

Best node **n106**: 1.0136x on `search`, **1.0142x on `all`** (production re-run: 1.0002x).

Verdict: no significant improvement (< 2% is noise) (+1.4%).

## Lineage of the best node

| step | node | action | change | quick score | vs parent |
|---|---|---|---|---|---|
| 0 | n000 | root | production kernel | 1.0008 |  |
| 1 | n035 | knob | knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si _[m_rowB: sg [8, 4]->[4, 8]; header +0/-0 lines]_ | 0.9886 | -1.2% |
| 2 | n106 | knob | knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2 _[k_grouped: cache_a None->2; header +0/-0 lines]_ | 1.0136 | +2.5% |

## Top candidates (search suite, then full re-evaluation)

| node | action | quick | full | parent | note |
|---|---|---|---|---|---|
| n2208 | knob | 1.0137 | 1.0087 | n2173 | knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be1 |
| n106 | knob | 1.0136 | 1.0142 | n035 | knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2 |
| n2909 | knob | 1.0115 | 1.0112 | n718 | knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 |
| n1013 | knob | 1.0101 | 1.0097 | n815 | knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si ca1 |
| n1155v1 | llm | 1.0097 | 1.0105 | n1100 | Added the forward kernels' device-side wave-tail split to the grad_weight kernel, so a small last wave of grad |
| n815 | knob | 1.0084 | - | n392v3 | knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si |
| n187 | knob | 1.0083 | - | n172 | knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x32 sg8x4 pf2 wgs0 be2 |
| n2799v1 | llm | 1.0080 | - | n2759 | I ported the device-side wave-tail split from the M-grouped kernel into KGroupedKernel (grad_weight). When the |

## Per-op speedup of the best node vs production

| op | quick | full |
|---|---|---|
| w13_dW | 0.999x | 1.0x |
| w13_dX | 0.996x | 1.0x |
| w13_fwd | 1.027x | 1.038x |
| w2_dW | 1.004x | 1.012x |
| w2_dX | 1.001x | 1.0x |
| w2_fwd | 1.005x | 1.005x |

Per case (full):

- tp4ep4_uniform: 0.998x
- tp4ep4_balanced: 1.038x
- tp4ep4_hot: 1.011x
- tp4ep4_sparse: 1.002x
- tp4ep4_rows64 (probe, not scored): 1.008x
- tp4ep4_rows8 (probe, not scored): 1.006x
- tp8ep8_uniform: 0.996x
- tp8ep8_balanced: 1.000x
- tp8ep8_hot: 0.997x
- tp8ep8_sparse: 1.008x
- tp8ep8_rows64 (probe, not scored): 1.002x
- ep8_uniform: 1.006x
- ep8_balanced: 1.010x
- ep8_hot: 1.010x
- ep8_rows1024 (probe, not scored): 1.001x
- 671b_tp8ep32_uniform: 1.029x
- 671b_tp8ep32_balanced: 1.033x
- 671b_tp8ep32_hot: 1.038x
- 671b_tp8ep32_sparse: 1.027x
- 671b_tp8ep32_rows128 (probe, not scored): 0.996x
- 671b_tp8ep32_rows2048 (probe, not scored): 1.020x
- 671b_tp8ep32_t1024_uniform: 1.017x
- 671b_tp8ep32_t1024_hot: 1.016x
- 671b_tp8ep32_t1344_uniform: 1.017x
- 671b_tp8ep32_t2048_uniform: 1.018x

## Configs and diff vs production

```
configs: m_rowB: sg [8, 4]->[4, 8]; k_grouped: cache_a None->2
```

Header diff:

```diff
--- production/grouped_mm_kernel_impl.h
+++ candidate/grouped_mm_kernel_impl.h
@@ -36,6 +36,162 @@
 
 #pragma clang diagnostic ignored "-Wpass-failed"
 #pragma clang diagnostic ignored "-Wdeprecated-declarations"
+
+// ---------------------------------------------------------------------------
+// LSC cache-hint variants of the Xe 2D block loads / prefetches. sycl-tla's
+// atoms carry no cache modifier (loads use the driver default, prefetches
+// .ca.ca). These wrappers keep the auto-selected atom's shape and register
+// layout and only change the vISA cache modifier:
+//   hint 0 = unchanged, 1 = .ca.ca, 2 = .st.ca (L1 streaming), 3 = .uc.ca
+//   (L1 uncached), 4 = .uc.uc; prefetch hint 0 = .ca.ca, 1 = .uc.ca (L3 only).
+// ---------------------------------------------------------------------------
+namespace cute {
+
+namespace gg_cc {
+template <class Base>
+struct op_kind {
+  static constexpr int value = 0; // plain (nn)
+};
+template <int B, int H, int W, int BW>
+struct op_kind<XE_LOAD_2D_VNNI<B, H, W, BW>> {
+  static constexpr int value = 1; // VNNI (nt)
+};
+template <int B, int H, int W>
+struct op_kind<XE_LOAD_2D_TRANSPOSE<B, H, W>> {
+  static constexpr int value = 2; // transposed (tn)
+};
+template <class Traits>
+struct op_of;
+template <class Op, class X, class Y, class V, class S>
+struct op_of<Copy_Traits<Op, X, Y, V, S>> {
+  using type = Op;
+};
+} // namespace gg_cc
+
+#define GG_CC_LOAD_NN(MOD)                                            \
+  asm("lsc_load_block2d.ugm" MOD                                      \
+      " (M1, 1)  %0:d%2.%3x%4x%5nn flat[%1+(0,0)]"                    \
+      : "=rw"(dv)                                                     \
+      : "rw.u"(payload), "P"(Bits), "P"(Width / BlockWidth),          \
+        "P"(BlockWidth), "P"(Height))
+#define GG_CC_LOAD_NT(MOD)                                            \
+  asm("lsc_load_block2d.ugm" MOD                                      \
+      " (M1, 1)  %0:d%2.%3x%4x%5nt flat[%1+(0,0)]"                    \
+      : "=rw"(dv)                                                     \
+      : "rw.u"(payload), "P"(Bits), "P"(Width / BlockWidth),          \
+        "P"(BlockWidth), "P"(Height))
+#define GG_CC_LOAD_TN(MOD)                                            \
+  asm("lsc_load_block2d.ugm" MOD " (M1, 1)  %0:d%2.%3x%4tn flat[%1+(0,0)]" \
+      : "=rw"(dv)                                                     \
+      : "rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height))
+#define GG_CC_LOAD_ALL(KIND)                                          \
+  if constexpr (Hint == 1) {                                          \
+    GG_CC_LOAD_##KIND(".ca.ca");                                      \
+  } else if constexpr (Hint == 2) {                                   \
+    GG_CC_LOAD_##KIND(".st.ca");                                      \
+  } else if constexpr (Hint == 3) {                                   \
+    GG_CC_LOAD_##KIND(".uc.ca");                                      \
+  } else {                                                            \
+    GG_CC_LOAD_##KIND(".uc.uc");                                      \
+  }
+
+template <class Base, int Hint>
+struct XE_LOAD_2D_CC : Base {
+  static_assert(Hint >= 1 && Hint <= 4, "cache hint 1..4");
+  static constexpr int Bits = Base::CopyBits;
+  static constexpr int Width = Base::AtomWidth;
+  static constexpr int Height = Base::AtomHeight;
+  static constexpr int BlockWidth = Width / Base::BlockCount;
+
+  template <typename T>
+  CUTE_HOST_DEVICE static void copy(const int* payload, T* dst) {
+#ifdef CUTE_ARCH_COPY_XE_ENABLED
+    using namespace intel;
+    auto& dv = *reinterpret_cast<
+        storage_vector_t<T, Width * Height * Bits / sg_size>*>(dst);
+    constexpr int K = gg_cc::op_kind<Base>::value;
+    if constexpr (K == 0) {
+      GG_CC_LOAD_ALL(NN)
+    } else if constexpr (K == 1) {
+      GG_CC_LOAD_ALL(NT)
+    } else {
+      GG_CC_LOAD_ALL(TN)
+    }
+#else
+    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
+#endif
+  }
+
+  using PREFETCH = typename Base::PREFETCH;
+};
+
+template <class Base, int Hint>
+struct XE_PREFETCH_2D_CC : Base {
+  static_assert(Hint >= 0 && Hint <= 1, "prefetch hint 0..1");
+  static constexpr int Bits = Base::CopyBits;
+  static constexpr int Width = Base::AtomWidth;
+  static constexpr int Height = Base::AtomHeight;
+
+  CUTE_HOST_DEVICE static void copy(const int* payload) {
+#ifdef CUTE_ARCH_COPY_XE_ENABLED
+    if constexpr (Hint == 1) {
+      asm("lsc_load_block2d.ugm.uc.ca (M1, 1)  %%null:d%1.%2x%3nn flat[%0+(0,0)]"
+          ::"rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height));
+    } else {
+      asm("lsc_load_block2d.ugm.ca.ca (M1, 1)  %%null:d%1.%2x%3nn flat[%0+(0,0)]"
+          ::"rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height));
+    }
+#else
+    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
+#endif
+  }
+
+  using PREFETCH = XE_PREFETCH_2D_CC;
+};
+
+template <class Base, int Hint>
+struct is_xe_block_2d_atom<XE_LOAD_2D_CC<Base, Hint>> : std::true_type {};
+
+// Traits: same register layouts as the wrapped atom, our copy() routine.
+template <class XMode, class YMode, class ValType, class TiledStrides, class Base, int Hint>
+struct Copy_Traits<XE_LOAD_2D_CC<Base, Hint>, XMode, YMode, ValType, TiledStrides>
+    : Xe2DLoadTraitsBase<XE_LOAD_2D_CC<Base, Hint>, XMode, YMode, ValType, TiledStrides> {
+  using Super = Xe2DLoadTraitsBase<XE_LOAD_2D_CC<Base, Hint>, XMode, YMode, ValType, TiledStrides>;
+  using Super::Super;
+  using BaseTraits = Copy_Traits<Base, XMode, YMode, ValType, TiledStrides>;
+  using DstLayout = typename BaseTraits::DstLayout;
+  using RefLayout = typename BaseTraits::RefLayout;
+  using SrcLayout = typename BaseTraits::SrcLayout;
+};
+
+template <class XMode, class YMode, class ValType, class TiledStrides, class Base, int Hint>
+struct Copy_Traits<XE_PREFETCH_2D_CC<Base, Hint>, XMode, YMode, ValType, TiledStrides>
+    : Xe2DTraitsBase<XE_PREFETCH_2D_CC<Base, Hint>, XMode, YMode, ValType, TiledStrides> {
+  using Op = XE_PREFETCH_2D_CC<Base, Hint>;
+  using BaseTraits = Copy_Traits<Base, XMode, YMode, ValType, TiledStrides>;
+  using DstLayout = typename BaseTraits::DstLayout;
+  using RefLayout = typename BaseTraits::RefLayout;
+  using SrcLayout = typename BaseTraits::SrcLayout;
+  using Super = Xe2DTraitsBase<Op, XMode, YMode, ValType, TiledStrides>;
+  using Traits = typename Super::Traits;
+  using ThrID = typename Super::ThrID;
+  using Super::Super;
+
+  template <class SEngine, class SLayout, class DEngine, class DLayout>
+  CUTE_DEVICE friend constexpr void copy_unpack(
+      Traits const& traits,
+      Tensor<SEngine, SLayout> const& src,
+      Tensor<DEngine, DLayout>& dst) {
+    using SrcLayout = typename Traits::SrcLayout;
+    static_assert(is_counting_layout_v<SLayout>, "Source tensor must be a coordinate tensor.");
+    static_assert(size(SLayout{}) * Super::ValBits == size<1>(SrcLayout{}),
+                  "Source tensor size does not match copy atom size.");
+    traits.template update_payload<Super::ValBits>(src.data().coord_);
+    Op::copy(traits.payload);
+  }
+};
+
+} // namespace cute
 
 namespace sycltla {
 namespace grouped_gemm {
@@ -154,6 +310,84 @@
   static constexpr bool value = bool(Cfg::kSkipIdleSg);
 };
 
+// Optional Cfg::kCacheA / kCacheB (default 0): LSC cache hint of the A / B 2D
+// block loads (1 .ca.ca, 2 .st.ca, 3 .uc.ca, 4 .uc.uc; see the cute block
+// above). Optional Cfg::kCachePf (default 0 = .ca.ca): 1 prefetches into L3
+// only (.uc.ca). Optional Cfg::kGrf (default 256): register file of the launch.
+template <class Cfg, class = void>
+struct CacheAOf {
+  static constexpr int value = 0;
+};
+template <class Cfg>
+struct CacheAOf<Cfg, std::void_t<decltype(Cfg::kCacheA)>> {
+  static constexpr int value = Cfg::kCacheA;
+};
+template <class Cfg, class = void>
+struct CacheBOf {
+  static constexpr int value = 0;
+};
+template <class Cfg>
+struct CacheBOf<Cfg, std::void_t<decltype(Cfg::kCacheB)>> {
+  static constexpr int value = Cfg::kCacheB;
+};
+template <class Cfg, class = void>
+struct CachePfOf {
+  static constexpr int value = 0;
+};
+template <class Cfg>
+struct CachePfOf<Cfg, std::void_t<decltype(Cfg::kCachePf)>> {
+  static constexpr int value = Cfg::kCachePf;
+};
+template <class Cfg, class = void>
+struct GrfOf {
+  static constexpr int value = 256;
+};
+template <class Cfg>
+struct GrfOf<Cfg, std::void_t<decltype(Cfg::kGrf)>> {
+  static constexpr int value = Cfg::kGrf;
+};
+
+// Operand copies / prefetches with the Cfg cache hints; hint 0 is exactly the
+// auto-selected sycl-tla atom.
+template <int Hint, class TiledMMA, class ATensor>
+CUTE_DEVICE auto make_copy_a_cc(TiledMMA const& mma, ATensor const& A) {
+  if constexpr (Hint == 0) {
+    return get_block_2d_copy_A<void>(mma, A);
+  } else {
+    using Auto = decltype(make_block_2d_copy_A(mma, A));
+    using Op = typename cute::gg_cc::op_of<typename Auto::Traits>::type;
+    return make_block_2d_copy_A(cute::XE_LOAD_2D_CC<Op, Hint>{}, mma, A);
+  }
+}
+template <int Hint, class TiledMMA, class BTensor>
+CUTE_DEVICE auto make_copy_b_cc(TiledMMA const& mma, BTensor const& B) {
+  if constexpr (Hint == 0) {
+    return get_block_2d_copy_B<void>(mma, B);
+  } else {
+    using Auto = decltype(make_block_2d_copy_B(mma, B));
+    using Op = typename cute::gg_cc::op_of<typename Auto::Traits>::type;
+    return make_block_2d_copy_B(cute::XE_LOAD_2D_CC<Op, Hint>{}, mma, B);
+  }
+}
+template <int Hint, class Copy_Atom, class LayoutCopy_TV, class ShapeTiler_MN>
+CUTE_DEVICE auto make_prefetch_cc(
+    TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN> const& tc) {
+  if constexpr (Hint == 0) {
+    return make_block_2d_prefetch(tc);
+  } else {
+    using TCopy = TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN>;
+    constexpr auto sg_count =
+        typename TCopy::TiledNumThr{} / typename TCopy::AtomNumThr{};
+    auto& traits = cute::detail::as_block_2d_traits(tc);
+    using AutoPf = decltype(make_block_2d_prefetch(tc));
+    using PfOp = typename cute::gg_cc::op_of<typename AutoPf::Traits>::type;
+    return make_block_2d_prefetch<typename Copy_Atom::ValType, sg_count()>(
+               cute::XE_PREFETCH_2D_CC<PfOp, Hint>{}, ShapeTiler_MN{},
+               traits.tiled_strides, traits.get_x_mode(), traits.get_y_mode())
+        .with(traits);
+  }
+}
+
 template <class T, class Cfg>
 using TiledMmaFor = typename TiledMMAHelper<
     MMA_Atom<XE_DPAS_TT<8, float, T, T>>,
@@ -184,6 +418,9 @@
     int PrefetchDist,
     int BarrierEvery = 1,
     bool SkipIdle = false,
+    int CacheA = 0,
+    int CacheB = 0,
+    int CachePf = 0,
     class ATensor,
     class BTensor,
     class DTensor,
@@ -217,8 +454,8 @@
 
   auto thr_mma = mma.get_slice(local_id);
 
-  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
-  auto tiled_copy_b = get_block_2d_copy_B<void>(mma, B);
+  auto tiled_copy_a = make_copy_a_cc<CacheA>(mma, A);
+  auto tiled_copy_b = make_copy_b_cc<CacheB>(mma, B);
   // Epilogue store: the auto selector picks block width = one DPAS N atom
   // (16 elements), i.e. 8x16 messages. A 2D store may be 64 bytes wide, so
   // use 8 x (512 / bits) blocks when each sub-group's N slab allows it:
@@ -254,8 +491,8 @@
   Tensor tBgB = thr_copy_b.partition_S(gB);
   auto tCgD = thr_copy_d.partition_D(gD);
 
-  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
-  auto prefetch_b = make_block_2d_prefetch(tiled_copy_b);
+  auto prefetch_a = make_prefetch_cc<CachePf>(tiled_copy_a);
+  auto prefetch_b = make_prefetch_cc<CachePf>(tiled_copy_b);
 
   auto thr_prefetch_A = prefetch_a.get_slice(local_id);
   auto thr_prefetch_B = prefetch_b.get_slice(local_id);
@@ -270,8 +507,8 @@
   Tensor cBn = make_identity_tensor(Bn.shape());
   Tensor gAn = local_tile(cAn, select<0, 2>(wg_tile), make_coord(mn_idx, _));
   Tensor gBn = local_tile(cBn, select<1,
```

The best candidate directory is copied to `/mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/kf_run2/best` (header + configs.json).

## Tree summary

(N = visits, score = own search-suite score, best-subtree = best score in the subtree; the selection value is L = 1/score)

```
n000 [root] N=3123 score=1.0008 best-subtree=1.0137 seed kernel /mnt/aimod/subratag/torch-xpu-ops-githubsgi/.claude/worktrees/ggemm-agent-stan
  n034 [knob] N=123 score=0.9729 best-subtree=0.9960 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs168
    n040 [knob] N=2 score=0.7255 best-subtree=0.7255 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n083 [knob] N=1 score=0.5781 best-subtree=0.5781 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
    n037 [knob] N=36 score=0.9695 best-subtree=0.9896 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
      n116 [knob] N=2 score=0.8842 best-subtree=0.8842 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg16x4 pf3 wgs168 g128
        n2076 [knob] N=1 score=0.7397 best-subtree=0.7397 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x64 sg8x4 pf2 wgs0 be1 s
      n147 [knob] N=28 score=0.9602 best-subtree=0.9896 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x32 sg8x4 pf3 wgs168
        n159 [knob] N=1 score=0.5619 best-subtree=0.5619 knob tile_k on k_grouped: 256x256x32 sg8x4 pf3 wgs168 -> 256x256x64 sg8x4 pf2 wgs168
        n215 [knob] N=22 score=0.9564 best-subtree=0.9896 knob cache_a on k_grouped: 256x256x32 sg8x4 pf3 wgs168 -> 256x256x32 sg8x4 pf3 wgs168 ca2
          n516 [knob] N=15 score=0.9699 best-subtree=0.9896 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs168 ca2 -> 256x256x32 sg8x4 pf2 wgs168
            n792 [knob] N=9 score=0.9481 best-subtree=0.9896 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf1 wgs0 be1
              n1173 [knob] N=2 score=0.9399 best-subtree=0.9399 knob cache_b on m_colB: 256x256x32 sg8x4 pf1 wgs0 be1 si -> 256x256x32 sg8x4 pf1 wgs0 be1 
                n2431 [knob] N=1 score=0.6652 best-subtree=0.6652 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
              n1290 [knob] N=6 score=0.9384 best-subtree=0.9896 knob cache_b on k_grouped: 256x256x32 sg8x4 pf2 wgs168 ca2 -> 256x256x32 sg8x4 pf2 wgs168 
                n2629 [knob] N=4 score=0.9760 best-subtree=0.9896 knob wgs on k_grouped: 256x256x32 sg8x4 pf2 wgs168 ca2 cb2 -> 256x256x32 sg8x4 pf2 wgs0 ca
                  n2692 [knob] N=2 score=0.9896 best-subtree=0.9896 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
                    n2866 [knob] N=1 score=0.9663 best-subtree=0.9663 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs168 be2 si
                  n2832 [knob] N=1 score=0.9774 best-subtree=0.9774 knob tile_k on k_grouped: 256x256x32 sg8x4 pf2 wgs0 ca2 cb2 -> 256x256x16 sg8x4 pf2 wgs0 c
                n2653 [knob] N=1 score=0.7817 best-subtree=0.7817 knob tile on k_grouped: 256x256x32 sg8x4 pf2 wgs168 ca2 cb2 -> 256x64x32 sg8x2 pf2 wgs168 
            n949 [knob] N=1 score=0.7020 best-subtree=0.7020 knob grf on k_grouped: 256x256x32 sg8x4 pf2 wgs168 ca2 -> 256x256x32 sg16x4 pf2 wgs168 ca2
            n2870 [knob] N=4 score=0.9605 best-subtree=0.9632 knob cache_b on k_grouped: 256x256x32 sg8x4 pf2 wgs168 ca2 -> 256x256x32 sg8x4 pf2 wgs168 
              n2881 [knob] N=2 score=0.9632 best-subtree=0.9632 knob prefetch on k_grouped: 256x256x32 sg8x4 pf2 wgs168 ca2 cb2 -> 256x256x32 sg8x4 pf3 wg
                n2976 [knob] N=1 score=0.9265 best-subtree=0.9265 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
              n2920 [knob] N=1 score=0.9574 best-subtree=0.9574 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1 si
          n692 [knob] N=1 score=0.5738 best-subtree=0.5738 knob tile_k on k_grouped: 256x256x32 sg8x4 pf3 wgs168 ca2 -> 256x256x64 sg8x4 pf2 wgs168 c
          n2704 [knob] N=5 score=0.9547 best-subtree=0.9547 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n2712 [knob] N=1 score=0.7075 best-subtree=0.7075 knob grf on k_grouped: 256x256x32 sg8x4 pf3 wgs168 ca2 -> 256x256x32 sg8x8 pf3 wgs168 ca2 
            n2747 [knob] N=3 score=0.9541 best-subtree=0.9541 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs168 ca2 -> 256x256x32 sg8x4 pf1 wgs168
              n2786 [knob] N=1 score=0.8683 best-subtree=0.8683 knob tile on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x128x32 sg8x2 pf4 wgs0 be2 si
              n2915 [knob] N=1 score=0.6681 best-subtree=0.6681 knob tile_k on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n2634 [knob] N=4 score=0.9310 best-subtree=0.9310 knob sg on k_grouped: 256x256x32 sg8x4 pf3 wgs168 -> 256x256x32 sg4x8 pf3 wgs168
          n2644 [knob] N=2 score=0.9299 best-subtree=0.9299 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf2 wgs0 be1
            n2926 [knob] N=1 score=0.9251 best-subtree=0.9251 knob cache_a on m_colB: 256x256x32 sg8x4 pf2 wgs0 be1 si -> 256x256x32 sg8x4 pf2 wgs0 be1 
          n2649 [knob] N=1 score=0.6685 best-subtree=0.6685 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x64 sg8x4 pf2 wgs0 be1 s
      n1538 [knob] N=5 score=0.9356 best-subtree=0.9449 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
        n1657 [knob] N=3 score=0.9247 best-subtree=0.9449 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 ca1
          n2235 [knob] N=1 score=0.8400 best-subtree=0.8400 knob tile on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 64x256x32 sg2x4 pf1 wgs0 be2 si
          n2984 [knob] N=1 score=0.9449 best-subtree=0.9449 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
        n1871 [knob] N=1 score=0.7219 best-subtree=0.7219 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x64 sg8x4 pf2 wgs0 be1 s
    n131 [knob] N=10 score=0.9521 best-subtree=0.9521 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n143 [knob] N=2 score=0.8954 best-subtree=0.8954 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg4x8 pf3 wgs168
        n1380 [knob] N=1 score=0.7157 best-subtree=0.7157 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x64 sg8x4 pf2 wgs0 be3 s
      n211 [knob] N=7 score=0.9480 best-subtree=0.9480 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n288 [knob] N=3 score=0.9277 best-subtree=0.9277 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 be3
          n1028 [knob] N=1 score=0.8364 best-subtree=0.8364 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 512x128x32 sg16x2 pf3 wgs0 be3 s
          n1679 [knob] N=1 score=0.8635 best-subtree=0.8635 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 256x256x32 sg8x4 pf3 wgs0 be
        n720 [knob] N=3 score=0.8900 best-subtree=0.9243 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg16x4 pf3 wgs168 g128
          n2135 [knob] N=1 score=0.9243 best-subtree=0.9243 knob wgs on k_grouped: 256x256x16 sg16x4 pf3 wgs168 g128 -> 256x256x16 sg16x4 pf3 wgs112 g
          n2624 [knob] N=1 score=0.8853 best-subtree=0.8853 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n290 [knob] N=73 score=0.9656 best-subtree=0.9960 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n342 [knob] N=1 score=0.8350 best-subtree=0.8350 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 64x256x16 sg2x4 pf3 wgs168
      n347 [knob] N=35 score=0.9619 best-subtree=0.9960 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n352 [knob] N=5 score=0.9258 best-subtree=0.9479 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 512x128x32 sg16x2 pf3 wgs0 be
          n717 [knob] N=3 score=0.9479 best-subtree=0.9479 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs0
            n1235 [knob] N=1 score=0.7302 best-subtree=0.7302 knob tile_k on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si ca1 -> 512x128x64 sg16x2 pf2 wgs0
            n2341 [knob] N=1 score=0.9329 best-subtree=0.9329 knob barrier on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si ca1 -> 512x128x32 sg16x2 pf3 wgs
          n830 [knob] N=1 score=0.9093 best-subtree=0.9093 knob barrier on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si ca1 -> 512x128x32 sg16x2 pf3 wgs
        n388 [knob] N=22 score=0.9462 best-subtree=0.9960 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 ca1
          n549 [knob] N=13 score=0.9960 best-subtree=0.9960 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs168 ca1 -> 256x256x16 sg8x4 pf3 wgs0 ca1
            n588 [knob] N=1 score=0.8639 best-subtree=0.8639 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x64x16 sg16x1 pf3 wgs0 ca1
            n629 [knob] N=10 score=0.9929 best-subtree=0.9929 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf4 wgs0
              n723 [knob] N=8 score=0.9742 best-subtree=0.9888 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf4 wgs0 
                n943 [knob] N=6 score=0.9888 best-subtree=0.9888 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
                  n1080 [knob] N=2 score=0.9448 best-subtree=0.9532 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 512x128x32 sg16x2 pf3 wgs0 be
                    n2570 [knob] N=1 score=0.9532 best-subtree=0.9532 knob sg on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be1 si cb2 -> 512x128x32 sg8x4 pf3 wgs0 be1 
                  n1138 [knob] N=3 score=0.9836 best-subtree=0.9836 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si ca1 -> 256x256x32 sg8x4 pf4 wgs0 
                    n1494 [knob] N=1 score=0.7837 best-subtree=0.7837 knob grf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 256x256x32 sg8x8 pf4 wgs56 be2
                    n2288 [knob] N=1 score=0.9479 best-subtree=0.9479 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf3 wgs168 ca1
                n982 [knob] N=1 score=0.6520 best-subtree=0.6520 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si ca1 -> 64x128x32 sg2x2 pf4 wgs0 be4 
              n765 [knob] N=1 score=0.7561 best-subtree=0.7561 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 128x128x32 sg4x2 pf4 wgs0 be2
            n2527 [knob] N=1 score=0.7954 best-subtree=0.7954 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 64x128x32 sg4x4 pf3 wgs0 be2 
          n568 [knob] N=2 score=0.8952 best-subtree=0.8952 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs168 ca1 -> 256x256x16 sg16x4 pf3 wgs168 ca1
            n1548 [knob] N=1 score=0.5762 best-subtree=0.5762 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 64x128x32 sg2x2 pf3 wgs0 be2 
          n1219 [knob] N=6 score=0.9722 best-subtree=0.9722 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
            n1230 [knob] N=1 score=0.6729 best-subtree=0.6729 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg16x4 pf3 wgs56 be
            n1333 [knob] N=4 score=0.9573 best-subtree=0.9573 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf4 wgs0
              n1385 [knob] N=2 score=0.9420 best-subtree=0.9420 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
                n2295 [knob] N=1 score=0.9310 best-subtree=0.9310 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 ca1 -> 256x256x16 sg8x4 pf3 wgs168 
              n1442 [knob] N=1 score=0.9310 best-subtree=0.9310 knob prefetch on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf1 wgs0
        n639 [knob] N=7 score=0.9649 best-subtree=0.9656 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf4 wgs168
          n644 [knob] N=2 score=0.9454 best-subtree=0.9454 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs224 be
            n1150 [knob] N=1 score=0.8174 best-subtree=0.8174 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs168 -> 256x64x16 sg8x1 pf4 wgs168
          n652 [knob] N=4 score=0.9656 best-subtree=0.9656 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs
            n889 [knob] N=2 score=0.9527 best-subtree=0.9527 knob prefetch on k_grouped: 256x256x16 sg8x4 pf4 wgs168 -> 256x256x16 sg8x4 pf3 wgs168
              n1555 [knob] N=1 score=0.9496 best-subtree=0.9496 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 cb2 -> 256x256x32 sg8x4 pf3 wgs0
            n1372 [knob] N=1 score=0.9212 best-subtree=0.9212 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 cb2 -> 256x256x32 sg8x4 pf3 wgs112 b
      n557 [knob] N=8 score=0.9571 best-subtree=0.9571 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 be4
        n563 [knob] N=3 score=0.9225 best-subtree=0.9225 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be4 -> 256x256x16 sg4x8 pf3 wgs168 be4
          n894 [knob] N=1 score=0.7673 best-subtree=0.7673 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 128x128x32 sg4x2 pf3 wgs0 be2
          n1544 [knob] N=1 score=0.7067 best-subtree=0.7067 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x64 sg8x4 pf2 wgs0 b
        n621 [knob] N=4 score=0.9287 best-subtree=0.9287 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n698 [knob] N=2 score=0.9004 best-subtree=0.9114 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be4 -> 256x256x16 sg8x4 pf1 wgs168
            n2336 [knob] N=1 score=0.9114 best-subtree=0.9114 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be1 
          n1225 [knob] N=1 score=0.8854 best-subtree=0.8854 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
      n1598 [knob] N=28 score=0.9516 best-subtree=0.9924 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n1603 [knob] N=18 score=0.9405 best-subtree=0.9924 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 be3
          n1673 [knob] N=15 score=0.9849 best-subtree=0.9924 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3
            n1772 [knob] N=9 score=0.9881 best-subtree=0.9924 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x32 sg8x4 pf3 wgs0 be3
              n1926 [knob] N=7 score=0.9829 best-subtree=0.9924 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
                n2039 [knob] N=1 score=0.6983 best-subtree=0.6983 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be3 -> 64x128x32 sg2x2 pf3 wgs0 be3
                n2114 [knob] N=5 score=0.9845 best-subtree=0.9924 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 b
                  n2129 [knob] N=3 score=0.9861 best-subtree=0.9924 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                    n2388 [knob] N=1 score=0.9924 best-subtree=0.9924 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be3 -> 256x256x32 sg8x4 pf3 wgs0 be2
                    n2459 [knob] N=1 score=0.9868 best-subtree=0.9868 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca1 -> 256x256x32 sg8x4 pf4 wgs0
                  n2193 [knob] N=1 score=0.7203 best-subtree=0.7203 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca1 -> 256x256x64 sg8x4 pf2 wgs0 b
              n1931 [knob] N=1 score=0.8894 best-subtree=0.8894 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x128x32 sg16x2 pf3 wgs0 be2 s
            n1823 [knob] N=2 score=0.9251 best-subtree=0.9251 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x128x32 sg8x2 pf3 wgs0 be2
              n2122 [knob] N=1 score=0.9204 best-subtree=0.9204 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs0 be
            n2437 [knob] N=3 score=0.9351 best-subtree=0.9521 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf1 wgs0 be3
              n2444 [knob] N=1 score=0.9521 best-subtree=0.9521 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
              n2453 [knob] N=1 score=0.9277 best-subtree=0.9277 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs112 be2 s
          n1726 [knob] N=1 score=0.7820 best-subtree=0.7820 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be2
          n2143 [knob] N=1 score=0.8740 best-subtree=0.8740 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 128x256x32 sg4x4 pf3 wgs0 be2 si
        n1605 [knob] N=6 score=0.9569 best-subtree=0.9569 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
          n1664 [knob] N=3 score=0.9190 best-subtree=0.9389 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 be3
            n2083 [knob] N=1 score=0.6580 best-subtree=0.6580 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be3 -> 256x256x16 sg8x4 pf3 wgs168 
            n2467 [knob] N=1 score=0.9389 best-subtree=0.9389 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
          n1918 [knob] N=2 score=0.9149 best-subtree=0.9166 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs112 be2 s
            n2140 [knob] N=1 score=0.9166 best-subtree=0.9166 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 cb2
        n1979 [knob] N=3 score=0.9214 best-subtree=0.9214 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg4x8 pf3 wgs168
          n1985 [knob] N=1 score=0.9163 best-subtree=0.9163 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs0 be
          n2330 [knob] N=1 score=0.7068 best-subtree=0.7068 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x64 sg8x4 pf2 wgs0 b
    n2614 [knob] N=1 score=0.6696 best-subtree=0.6696 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
  n012 [knob] N=133 score=0.9410 best-subtree=0.9843 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x8 pf3 wgs56 g128
    n038 [knob] N=1 score=0.6615 best-subtree=0.6615 knob tile on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 64x256x16 sg4x4 pf3 wgs56 g128
    n071 [knob] N=121 score=0.9182 best-subtree=0.9843 knob tile on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 512x128x16 sg32x2 pf3 wgs56 g12
      n103 [knob] N=2 score=0.8342 best-subtree=0.8342 knob tile on k_grouped: 512x128x16 sg32x2 pf3 wgs56 g128 -> 256x128x16 sg16x2 pf3 wgs0 g12
        n1995 [knob] N=1 score=0.8182 best-subtree=0.8182 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
      n152 [knob] N=100 score=0.9843 best-subtree=0.9843 knob grf on k_grouped: 512x128x16 sg32x2 pf3 wgs56 g128 -> 512x128x16 sg16x2 pf3 wgs0
        n165 [knob] N=72 score=0.9715 best-subtree=0.9770 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n192 [knob] N=1 score=0.5202 best-subtree=0.5202 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n314 [knob] N=5 score=0.6601 best-subtree=0.6877 knob cache_a on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 ca3
            n407 [knob] N=1 score=0.6343 best-subtree=0.6343 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
            n460 [knob] N=3 score=0.6877 best-subtree=0.6877 knob tile_k on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca3 -> 512x128x32 sg16x2 pf3 wgs0 ca3
              n540 [knob] N=1 score=0.4615 best-subtree=0.4615 knob tile on k_grouped: 512x128x32 sg16x2 pf3 wgs0 ca3 -> 64x128x32 sg4x4 pf3 wgs0 ca3
              n623 [knob] N=1 score=0.6283 best-subtree=0.6283 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
          n635 [knob] N=39 score=0.9714 best-subtree=0.9770 knob cache_a on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 ca2
            n679 [knob] N=1 score=0.7037 best-subtree=0.7037 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg16x4 pf3 wgs56 be3 si
            n725 [knob] N=16 score=0.9716 best-subtree=0.9716 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
              n739 [knob] N=9 score=0.9686 best-subtree=0.9686 knob prefetch on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca2 -> 512x128x16 sg16x2 pf4 wgs0 c
                n800 [knob] N=1 score=0.3576 best-subtree=0.3576 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
                n834 [knob] N=7 score=0.8784 best-subtree=0.8784 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 128x128x32 sg4x4 pf3 wgs0 be3 si
                  n905 [knob] N=5 score=0.8316 best-subtree=0.8490 knob grf on k_grouped: 512x128x16 sg16x2 pf4 wgs0 ca2 -> 512x128x16 sg32x2 pf4 wgs56 ca2 g
                    n1031 [knob] N=1 score=0.6905 best-subtree=0.6905 knob cache_pf on m_colB: 128x128x32 sg4x4 pf3 wgs0 be3 si -> 128x128x32 sg4x4 pf3 wgs0 be3
                    n1070 [knob] N=3 score=0.8135 best-subtree=0.8490 knob wgs on k_grouped: 512x128x16 sg32x2 pf4 wgs56 ca2 g128 -> 512x128x16 sg32x2 pf4 wgs22
                      n1551 [knob] N=1 score=0.8490 best-subtree=0.8490 knob prefetch on k_grouped: 512x128x16 sg32x2 pf4 wgs224 ca2 g128 -> 512x128x16 sg32x2 pf2
                      n1585 [knob] N=1 score=0.5865 best-subtree=0.5865 knob cache_a on m_colB: 128x128x32 sg4x4 pf3 wgs0 be3 si -> 128x128x32 sg4x4 pf3 wgs0 be3 
                  n987 [knob] N=1 score=0.6951 best-subtree=0.6951 knob tile on m_colB: 128x128x32 sg4x4 pf3 wgs0 be3 si -> 64x128x32 sg2x2 pf3 wgs0 be3 si
              n767 [knob] N=1 score=0.6741 best-subtree=0.6741 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 64x128x32 sg4x2 pf3 wgs0 be3 si
              n1710 [knob] N=5 score=0.9671 best-subtree=0.9671 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca2 -> 512x128x16 sg16x2 pf3 wgs0 be
                n1852 [knob] N=1 score=0.8215 best-subtree=0.8215 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
                n2689 [knob] N=3 score=0.9581 best-subtree=0.9581 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
                  n2748 [knob] N=1 score=0.9469 best-subtree=0.9469 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be4 ca2 -> 256x128x16 sg8x2 pf3 wgs0 be
                  n2943 [knob] N=1 score=0.3766 best-subtree=0.3766 knob cache_b on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be4 ca2 -> 512x128x16 sg16x2 pf3 wgs
            n1087 [knob] N=21 score=0.9725 best-subtree=0.9770 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
              n1096 [knob] N=7 score=0.9717 best-subtree=0.9725 knob prefetch on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca2 -> 512x128x16 sg16x2 pf2 wgs0 c
                n1168 [knob] N=3 score=0.9698 best-subtree=0.9725 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf4 wgs0
                  n1277 [knob] N=1 score=0.9725 best-subtree=0.9725 knob cache_a on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf4 wgs0 
                  n1801 [knob] N=1 score=0.5418 best-subtree=0.5418 knob cache_a on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf4 wgs0 
                n1218 [knob] N=3 score=0.9685 best-subtree=0.9685 knob tile on k_grouped: 512x128x16 sg16x2 pf2 wgs0 ca2 -> 256x128x16 sg8x2 pf2 wgs0 ca2
                  n1506 [knob] N=1 score=0.9032 best-subtree=0.9032 knob wgs on k_grouped: 256x128x16 sg8x2 pf2 wgs0 ca2 -> 256x128x16 sg8x2 pf2 wgs56 ca2
                  n2700 [knob] N=1 score=0.8367 best-subtree=0.8367 knob tile on k_grouped: 256x128x16 sg8x2 pf2 wgs0 ca2 -> 64x128x16 sg4x2 pf2 wgs0 ca2
              n1132 [knob] N=9 score=0.9770 best-subtree=0.9770 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
                n1163 [knob] N=6 score=0.9687 best-subtree=0.9687 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca2 -> 256x128x16 sg8x2 pf3 wgs0 ca2
                  n1224 [knob] N=1 score=0.6992 best-subtree=0.6992 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si ca2 -> 256x256x32 sg16x4 pf3 wgs56 be
                  n1472 [knob] N=4 score=0.9625 best-subtree=0.9625 knob barrier on k_grouped: 256x128x16 sg8x2 pf3 wgs0 ca2 -> 256x128x16 sg8x2 pf3 wgs0 be4 
                    n1746 [knob] N=2 score=0.9624 best-subtree=0.9624 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf4 wgs0 be3
                      n2985 [knob] N=1 score=0.9465 best-subtree=0.9465 knob prefetch on k_grouped: 256x128x16 sg8x2 pf3 wgs0 be4 ca2 -> 256x128x16 sg8x2 pf1 wgs0
                    n2789 [knob] N=1 score=0.5988 best-subtree=0.5988 knob tile_k on k_grouped: 256x128x16 sg8x2 pf3 wgs0 be4 ca2 -> 256x128x64 sg8x2 pf2 wgs0 b
                n1214 [knob] N=2 score=0.9113 best-subtree=0.9132 knob wgs on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca2 -> 512x128x16 sg16x2 pf3 wgs112 ca2
                  n1855 [knob] N=1 score=0.9132 best-subtree=0.9132 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
              n1513 [knob] N=4 score=0.9445 best-subtree=0.9445 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca2 -> 512x128x16 sg8x4 pf3 wgs0 ca2
                n1579 [knob] N=2 score=0.9209 best-subtree=0.9209 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf3 wgs168 be
                  n2876 [knob] N=1 score=0.8478 best-subtree=0.8478 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3
                n1624 [knob] N=1 score=0.7320 best-subtree=0.7320 knob cache_pf on k_grouped: 512x128x16 sg8x4 pf3 wgs0 ca2 -> 512x128x16 sg8x4 pf3 wgs0 ca2
          n1863 [knob] N=26 score=0.9604 best-subtree=0.9704 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
            n1877 [knob] N=1 score=0.8547 best-subtree=0.8547 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
            n1884 [knob] N=14 score=0.9615 best-subtree=0.9704 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
              n1893 [knob] N=8 score=0.9704 best-subtree=0.9704 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
                n1930 [knob] N=3 score=0.9494 best-subtree=0.9494 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 be4
                  n2021 [knob] N=1 score=0.9264 best-subtree=0.9264 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
                  n2067 [knob] N=1 score=0.6679 best-subtree=0.6679 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 
                n2009 [knob] N=4 score=0.9625 best-subtree=0.9625 knob wgs on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs224
                  n2015 [knob] N=1 score=0.9188 best-subtree=0.9188 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si cb1 -> 256x256x32 sg4x8 pf3 wgs112 be
                  n2026 [knob] N=2 score=0.9470 best-subtree=0.9470 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs224 -> 512x128x16 sg16x2 pf3 wgs224 be
                    n2302 [knob] N=1 score=0.4634 best-subtree=0.4634 knob tile_k on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si cb1 -> 256x256x64 sg4x8 pf2 wgs0 b
              n1922 [knob] N=2 score=0.8892 best-subtree=0.9092 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 256x128x16 sg16x2 pf3 wgs0
                n2482 [knob] N=1 score=0.9092 best-subtree=0.9092 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
              n2524 [knob] N=3 score=0.9202 best-subtree=0.9202 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
                n2734 [knob] N=1 score=0.7797 best-subtree=0.7797 knob cache_pf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs0 be4
                n2936 [knob] N=1 score=0.8388 best-subtree=0.8388 knob tile on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be2 si
            n2118 [knob] N=10 score=0.9622 best-subtree=0.9622 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 be2
              n2121 [knob] N=8 score=0.9037 best-subtree=0.9359 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs168 be3 si
                n2175 [knob] N=3 score=0.9139 best-subtree=0.9274 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs168 be3 si -> 256x256x32 sg4x8 pf3 wgs168 
                  n2294 [knob] N=1 score=0.9274 best-subtree=0.9274 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                  n2486 [knob] N=1 score=0.8929 best-subtree=0.8929 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be2 -> 512x128x16 sg8x4 pf3 wgs0 be2
                n2218 [knob] N=4 score=0.9322 best-subtree=0.9359 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs168 be3 si -> 256x256x32 sg4x8 pf3 wgs168 
                  n2252 [knob] N=1 score=0.9179 best-subtree=0.9179 knob prefetch on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be2 -> 512x128x16 sg16x2 pf1 wgs0 b
                  n2349 [knob] N=2 score=0.9359 best-subtree=0.9359 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
                    n2756 [knob] N=1 score=0.9175 best-subtree=0.9175 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be2 -> 128x256x16 sg4x4 pf3 wgs0 be2
              n2128 [knob] N=1 score=0.6953 best-subtree=0.6953 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x64x32 sg8x1 pf3 wgs0 be3 si
        n167 [knob] N=1 score=0.7619 best-subtree=0.7619 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n348 [knob] N=18 score=0.9520 best-subtree=0.9528 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2 si
          n401 [knob] N=3 score=0.9079 best-subtree=0.9079 knob wgs on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs168
            n732 [knob] N=1 score=0.6950 best-subtree=0.6950 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
            n2931 [knob] N=1 score=0.8756 best-subtree=0.8756 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs168 -> 128x128x16 sg4x2 pf3 wgs168
          n456 [knob] N=8 score=0.9528 best-subtree=0.9528 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n617 [knob] N=3 score=0.9171 best-subtree=0.9171 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
              n944 [knob] N=1 score=0.6444 best-subtree=0.6444 knob grf on m_rowB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg32x2 pf3 wgs56 be2 si
              n1229 [knob] N=1 score=0.7976 best-subtree=0.7976 knob cache_pf on m_rowB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2
            n675 [knob] N=4 score=0.9207 best-subtree=0.9255 knob wgs on m_rowB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs168 be2 si
              n798 [knob] N=2 score=0.9255 best-subtree=0.9255 knob sg on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
                n1547 [knob] N=1 score=0.8961 best-subtree=0.8961 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
              n1083 [knob] N=1 score=0.8965 best-subtree=0.8965 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs168 be2 si
          n1740 [knob] N=6 score=0.9495 best-subtree=0.9495 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n1866 [knob] N=3 score=0.9473 best-subtree=0.9473 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
              n2110 [knob] N=1 score=0.9402 best-subtree=0.9402 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 be4 s
              n2287 [knob] N=1 score=0.9034 best-subtree=0.9034 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
            n2001 [knob] N=2 score=0.9076 best-subtree=0.9076 knob grf on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg32x2 pf3 wgs56 g128
              n2529 [knob] N=1 score=0.8908 best-subtree=0.8908 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
        n1330 [knob] N=8 score=0.9180 best-subtree=0.9276 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg4x4 pf3 wgs0 be2 si
          n1339 [knob] N=4 score=0.9276 best-subtree=0.9276 knob prefetch on m_colB: 256x128x32 sg4x4 pf3 wgs0 be2 si -> 256x128x32 sg4x4 pf2 wgs0 be2
            n1410 [knob] N=1 score=0.8936 best-subtree=0.8936 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
            n1654 [knob] N=2 score=0.9250 best-subtree=0.9250 knob barrier on m_colB: 256x128x32 sg4x4 pf2 wgs0 be2 si -> 256x128x32 sg4x4 pf2 wgs0 be3 
              n2825 [knob] N=1 score=0.9250 best-subtree=0.9250 knob sg on m_colB: 256x128x32 sg4x4 pf2 wgs0 be3 si -> 256x128x32 sg8x2 pf2 wgs0 be3 si
          n1373 [knob] N=3 score=0.9158 best-subtree=0.9158 knob tile_k on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x32 sg16x2 pf3 wgs0
            n1416 [knob] N=1 score=0.5855 best-subtree=0.5855 knob grf on m_colB: 256x128x32 sg4x4 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs112 be2 s
            n2033 [knob] N=1 score=0.8221 best-subtree=0.8221 knob cache_pf on k_grouped: 512x128x32 sg16x2 pf3 wgs0 -> 512x128x32 sg16x2 pf3 wgs0 cp1
      n171 [knob] N=6 score=0.9207 best-subtree=0.9231 knob sg on k_grouped: 512x128x16 sg32x2 pf3 wgs56 g128 -> 512x128x16 sg16x4 pf3 wgs56 g128
        n209 [knob] N=1 score=0.6915 best-subtree=0.6915 knob tile on k_grouped: 512x128x16 sg16x4 pf3 wgs56 g128 -> 128x128x16 sg4x4 pf3 wgs56 g12
        n249 [knob] N=4 score=0.9231 best-subtree=0.9231 knob cache_a on k_grouped: 512x128x16 sg16x4 pf3 wgs56 g128 -> 512x128x16 sg16x4 pf3 wgs56
          n868 [knob] N=2 score=0.9160 best-subtree=0.9160 knob barrier on k_grouped: 512x128x16 sg16x4 pf3 wgs56 ca2 g128 -> 512x128x16 sg16x4 pf3 w
            n1960 [knob] N=1 score=0.9137 best-subtree=0.9137 knob prefetch on k_grouped: 512x128x16 sg16x4 pf3 wgs56 be2 ca2 g128 -> 512x128x16 sg16x4 
          n1337 [knob] N=1 score=0.7513 best-subtree=0.7513 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
      n488 [knob] N=6 score=0.9178 best-subtree=0.9178 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n535 [knob] N=4 score=0.8754 best-subtree=0.8859 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs112 be
          n1076 [knob] N=2 score=0.8859 best-subtree=0.8859 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n2635 [knob] N=1 score=0.6667 best-subtree=0.6667 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si cb1 -> 128x128x32 sg4x2 pf3 wgs112
          n1703 [knob] N=1 score=0.8492 best-subtree=0.8492 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
        n631 [knob] N=1 score=0.6983 best-subtree=0.6983 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n2538 [knob] N=6 score=0.9129 best-subtree=0.9180 knob barrier on k_grouped: 512x128x16 sg32x2 pf3 wgs56 g128 -> 512x128x16 sg32x2 pf3 wgs56
        n2542 [knob] N=2 score=0.9155 best-subtree=0.9155 knob prefetch on k_grouped: 512x128x16 sg32x2 pf3 wgs56 be3 g128 -> 512x128x16 sg32x2 pf4 
          n2598 [knob] N=1 score=0.5098 best-subtree=0.5098 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2591 [knob] N=3 score=0.9180 best-subtree=0.9180 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2596 [knob] N=1 score=0.9172 best-subtree=0.9172 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be1 
          n2604 [knob] N=1 score=0.8836 best-subtree=0.8836 knob prefetch on k_grouped: 512x128x16 sg32x2 pf3 wgs56 be3 g128 -> 512x128x16 sg32x2 pf1 
    n163 [knob] N=1 score=0.7635 best-subtree=0.7635 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n282 [knob] N=1 score=0.3395 best-subtree=0.3395 knob tile_k on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 256x256x64 sg8x8 pf2 wgs56 g1
    n2355 [knob] N=8 score=0.9252 best-subtree=0.9286 knob barrier on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 256x256x16 sg8x8 pf3 wgs56 b
      n2379 [knob] N=1 score=0.3337 best-subtree=0.3337 knob tile_k on k_grouped: 256x256x16 sg8x8 pf3 wgs56 be3 g128 -> 256x256x64 sg8x8 pf2 wgs5
      n2415 [knob] N=6 score=0.9286 best-subtree=0.9286 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n2421 [knob] N=4 score=0.9085 best-subtree=0.9085 knob tile on k_grouped: 256x256x16 sg8x8 pf3 wgs56 be3 g128 -> 512x128x16 sg32x2 pf3 wgs56
          n2468 [knob] N=1 score=0.6395 best-subtree=0.6395 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
          n2476 [knob] N=2 score=0.8232 best-subtree=0.8232 knob wgs on k_grouped: 512x128x16 sg32x2 pf3 wgs56 be3 g128 -> 512x128x16 sg32x2 pf3 wgs0 
            n2581 [knob] N=1 score=0.6782 best-subtree=0.6782 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2460 [knob] N=1 score=0.6790 best-subtree=0.6790 knob grf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg16x4 pf4 wgs56 be2 si
  n015 [knob] N=60 score=0.9624 best-subtree=1.0022 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
    n039 [knob] N=2 score=0.7861 best-subtree=0.7861 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x8 pf3 wgs224 be2 
      n096 [knob] N=1 score=0.7423 best-subtree=0.7423 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
    n058 [knob] N=18 score=0.9317 best-subtree=0.9370 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 512x128x32 sg16x2 pf3 wgs224 be
      n133 [knob] N=7 score=0.9314 best-subtree=0.9370 knob sg on m_colB: 512x128x32 sg16x2 pf3 wgs224 be2 si -> 512x128x32 sg8x4 pf3 wgs224 be2 
        n232 [knob] N=1 score=0.8000 best-subtree=0.8000 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
        n603 [knob] N=5 score=0.9370 best-subtree=0.9370 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
          n920 [knob] N=3 score=0.9204 best-subtree=0.9204 knob prefetch on m_colB: 512x128x32 sg8x4 pf3 wgs224 be2 si -> 512x128x32 sg8x4 pf1 wgs224
            n1113 [knob] N=1 score=0.8861 best-subtree=0.8861 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg4x8 pf3 wgs0 ca1
            n1239 [knob] N=1 score=0.4773 best-subtree=0.4773 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n1059 [knob] N=1 score=0.3646 best-subtree=0.3646 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf3 wgs0 ca1 
      n164 [knob] N=5 score=0.9271 best-subtree=0.9271 knob barrier on m_colB: 512x128x32 sg16x2 pf3 wgs224 be2 si -> 512x128x32 sg16x2 pf3 wgs22
        n247 [knob] N=3 score=0.9215 best-subtree=0.9215 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1041 [knob] N=1 score=0.8785 best-subtree=0.8785 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs112
          n1151 [knob] N=1 score=0.9017 best-subtree=0.9017 knob prefetch on m_colB: 512x128x32 sg16x2 pf3 wgs224 be4 si -> 512x128x32 sg16x2 pf1 wgs2
        n624 [knob] N=1 score=0.8725 best-subtree=0.8725 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
      n686 [knob] N=5 score=0.9285 best-subtree=0.9301 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
        n761 [knob] N=3 score=0.9245 best-subtree=0.9301 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n994 [knob] N=1 score=0.9301 best-subtree=0.9301 knob cache_a on m_colB: 512x128x32 sg16x2 pf3 wgs224 be2 si -> 512x128x32 sg16x2 pf3 wgs22
          n1101 [knob] N=1 score=0.8955 best-subtree=0.8955 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n862 [knob] N=1 score=0.6379 best-subtree=0.6379 knob cache_b on m_colB: 512x128x32 sg16x2 pf3 wgs224 be2 si -> 512x128x32 sg16x2 pf3 wgs22
    n145 [knob] N=33 score=0.9304 best-subtree=1.0022 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
      n158 [knob] N=30 score=0.9049 best-subtree=1.0022 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n240 [knob] N=4 score=0.8883 best-subtree=0.8883 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg4x8 pf3 wgs112 be2 s
          n697 [knob] N=1 score=0.5892 best-subtree=0.5892 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs112 be2 si -> 64x256x32 sg2x4 pf3 wgs112 be2 
          n957 [knob] N=2 score=0.8579 best-subtree=0.8579 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x128x32 sg4x4 pf3 wgs224 be2
            n1094 [knob] N=1 score=0.6607 best-subtree=0.6607 knob cache_pf on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0 cp1
        n591 [knob] N=8 score=0.8968 best-subtree=0.9560 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
          n646 [knob] N=2 score=0.8889 best-subtree=0.8889 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs224 be3 si -> 256x256x32 sg4x8 pf3 wgs224 be3 s
            n1188 [knob] N=1 score=0.8772 best-subtree=0.8772 knob prefetch on m_colB: 256x256x32 sg4x8 pf3 wgs224 be3 si -> 256x256x32 sg4x8 pf1 wgs224
          n810 [knob] N=5 score=0.8966 best-subtree=0.9560 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs224 be3 si -> 256x256x32 sg8x4 pf3 wgs224 
            n997 [knob] N=1 score=0.8790 best-subtree=0.8790 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs224 be3 si ca1 -> 256x256x32 sg8x4 pf1 wg
            n1272v1 [llm] N=1 score=0.9560 best-subtree=0.9560 `launch()` now caps the persistent grid at what can be resident at once: Xe cores (max_com
            n1272v2 [llm] N=1 score=0.8931 best-subtree=0.8931 The K-grouped (grad_weight) kernel now splits its last partial wave into smaller sub-tiles
            n1272v3 [llm] N=1 score=0.8887 best-subtree=0.8887 The `gemm_tile` K loop now runs in blocks of exactly barrier_every K steps (2 for m_rowB, 
        n1459v1 [llm] N=7 score=0.9703 best-subtree=1.0022 Each grad_weight work-group now runs one contiguous block of the linearized tile list, til
          n2433v1 [llm] N=2 score=0.9857 best-subtree=0.9857 In the M-grouped kernels (the ones with skip_idle, 8x4 sub-group layout), I added a fixed 
            n2860 [knob] N=1 score=0.8870 best-subtree=0.8870 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x128x16 sg8x2 pf3 wgs0
          n2433v2 [llm] N=2 score=1.0022 best-subtree=1.0022 The grad_weight kernel now gets the same last-wave split the M-grouped kernels already hav
            n2766 [knob] N=1 score=0.7975 best-subtree=0.7975 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x4 pf3 wgs0 be2 si
          n2433v3 [llm] N=2 score=0.9837 best-subtree=0.9837 grad_weight goes back from contiguous per-work-group tile ranges to production's round-rob
            n2946 [knob] N=1 score=0.7608 best-subtree=0.7608 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n1459v2 [llm] N=4 score=0.9828 best-subtree=0.9828 For the skip-idle (M-grouped) kinds with the 8x4 sub-group grid, `gemm_tile` now renumbers
          n2087v1 [llm] N=1 score=0.9815 best-subtree=0.9815 In the grad_weight (K-grouped) mainloop, the transposed A operand is now loaded one K tile
          n2087v2 [llm] N=1 score=0.9723 best-subtree=0.9723 The last-partial-wave split is now a shared helper (`TailSplit` / `run_tail_split`) used b
          n2087v3 [llm] N=1 score=0.9793 best-subtree=0.9793 For the M-grouped kinds (fwd and dX), the row-major A load, which was one message returnin
        n1459v3 [llm] N=6 score=0.9904 best-subtree=0.9960 A new optional Cfg member `kDualStoreHdr`, switched on only for k_grouped through configs.
          n1750v1 [llm] N=2 score=0.9893 best-subtree=0.9893 The K-grouped (grad_weight) kernel now uses the device-side wave-tail split that the M-gro
            n2891 [knob] N=1 score=0.9824 best-subtree=0.9824 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
          n1750v2 [llm] N=2 score=0.9960 best-subtree=0.9960 In the M-grouped kernel (forward/dX), each work-group now looks up its wave-tail sub-tile 
            n2804 [knob] N=1 score=0.9883 best-subtree=0.9883 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n1750v3 [llm] N=1 score=0.9824 best-subtree=0.9824 A new optional Cfg flag `kPipeA`, switched on only for k_grouped through configs.json `ext
      n225 [knob] N=1 score=0.7241 best-subtree=0.7241 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
      n1106 [knob] N=1 score=0.6780 best-subtree=0.6780 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg16x4 pf3 wgs112 be2
    n259 [knob] N=6 score=0.9042 best-subtree=0.9042 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg2x8 pf3 wgs0
      n345 [knob] N=4 score=0.8996 best-subtree=0.8996 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
        n711 [knob] N=1 score=0.7308 best-subtree=0.7308 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si ca2 -> 256x256x64 sg8x4 pf2 wgs2
        n1052 [knob] N=2 score=0.8810 best-subtree=0.8810 knob wgs on k_grouped: 128x256x16 sg2x8 pf3 wgs0 -> 128x256x16 sg2x8 pf3 wgs168
          n1231 [knob] N=1 score=0.4520 best-subtree=0.4520 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si ca2 -> 256x256x32 sg8x4 pf3 wgs
      n552 [knob] N=1 score=0.2340 best-subtree=0.2340 knob cache_a on k_grouped: 128x256x16 sg2x8 pf3 wgs0 -> 128x256x16 sg2x8 pf3 wgs0 ca4
  n005 [knob] N=4 score=0.8598 best-subtree=0.8598 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
    n075 [knob] N=2 score=0.8478 best-subtree=0.8478 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n1848 [knob] N=1 score=0.6857 best-subtree=0.6857 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cp1 -> 128x128x16 sg4x2 pf3 wgs0 cp1
    n228 [knob] N=1 score=0.7108 best-subtree=0.7108 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cp1 -> 256x256x64 sg8x4 pf2 wgs0 cp1
  n013 [knob] N=85 score=0.9643 best-subtree=1.0080 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
    n053 [knob] N=22 score=0.9523 best-subtree=0.9576 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
      n110 [knob] N=1 score=0.7353 best-subtree=0.7353 knob cache_pf on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0 cp1
      n227 [knob] N=11 score=0.9158 best-subtree=0.9268 knob wgs on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs224
        n333 [knob] N=8 score=0.8339 best-subtree=0.9268 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 128x128x32 sg8x4 pf3 wgs0 be4 si
          n551 [knob] N=6 score=0.8326 best-subtree=0.9268 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n952 [knob] N=4 score=0.9063 best-subtree=0.9268 knob tile on m_colB: 128x128x32 sg8x4 pf3 wgs0 be4 si -> 512x128x32 sg16x2 pf3 wgs0 be4 si
              n1066v1 [llm] N=1 score=0.8813 best-subtree=0.8813 In the grad_weight (K-grouped) kernel, the A load for the next K tile now starts right aft
              n1066v2 [llm] N=1 score=0.9197 best-subtree=0.9197 In the grad_weight kernel, each work-group now gets one contiguous block of tiles (sizes d
              n1066v3 [llm] N=1 score=0.9268 best-subtree=0.9268 In the forward/dX (M-grouped) kernel, a group's last row tile with at most half a tile of 
            n1005 [knob] N=1 score=0.8096 best-subtree=0.8096 knob prefetch on k_grouped: 256x256x16 sg4x8 pf3 wgs224 -> 256x256x16 sg4x8 pf1 wgs224
          n917 [knob] N=1 score=0.3532 best-subtree=0.3532 knob cache_a on m_colB: 128x128x32 sg8x4 pf3 wgs0 be4 si -> 128x128x32 sg8x4 pf3 wgs0 be4 
        n411 [knob] N=2 score=0.8142 best-subtree=0.8142 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs224 -> 64x256x16 sg4x4 pf3 wgs224
          n915 [knob] N=1 score=0.8132 best-subtree=0.8132 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n1428 [knob] N=9 score=0.9576 best-subtree=0.9576 knob prefetch on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf2 wgs0
        n1435 [knob] N=7 score=0.9431 best-subtree=0.9436 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n1522 [knob] N=1 score=0.6785 best-subtree=0.6785 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x64 sg8x4 pf2 wgs0 be4 s
          n1694 [knob] N=5 score=0.9352 best-subtree=0.9436 knob cache_a on k_grouped: 256x256x16 sg4x8 pf2 wgs0 -> 256x256x16 sg4x8 pf2 wgs0 ca2
            n1806 [knob] N=1 score=0.7118 best-subtree=0.7118 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x64 sg8x4 pf2 wgs0 be4 s
            n1862 [knob] N=3 score=0.9436 best-subtree=0.9436 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
              n1913 [knob] N=1 score=0.9410 best-subtree=0.9410 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca2 -> 256x256x32 sg8x4 pf2 wgs0
              n1978 [knob] N=1 score=0.9169 best-subtree=0.9169 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca2 -> 256x256x32 sg8x4 pf3 wgs168 be
        n1512 [knob] N=1 score=0.7382 best-subtree=0.7382 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n041 [knob] N=60 score=0.9588 best-subtree=1.0080 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n088 [knob] N=6 score=0.9515 best-subtree=0.9515 knob tile_k on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x32 sg4x8 pf3 wgs0
        n235 [knob] N=1 score=0.6824 best-subtree=0.6824 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg16x4 pf3 wgs56 be
        n383 [knob] N=4 score=0.8252 best-subtree=0.8252 knob cache_b on k_grouped: 256x256x32 sg4x8 pf3 wgs0 -> 256x256x32 sg4x8 pf3 wgs0 cb3
          n494 [knob] N=2 score=0.7824 best-subtree=0.7824 knob wgs on k_grouped: 256x256x32 sg4x8 pf3 wgs0 cb3 -> 256x256x32 sg4x8 pf3 wgs168 cb3
            n2726 [knob] N=1 score=0.7702 best-subtree=0.7702 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n1002 [knob] N=1 score=0.7047 best-subtree=0.7047 knob sg on k_grouped: 256x256x32 sg4x8 pf3 wgs0 cb3 -> 256x256x32 sg8x4 pf3 wgs0 cb3
      n162 [knob] N=1 score=0.7502 best-subtree=0.7502 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x64 sg8x4 pf2 wgs0 b
      n524 [knob] N=51 score=0.9484 best-subtree=1.0080 knob barrier on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0 be4
        n571v1 [llm] N=17 score=1.0054 best-subtree=1.0054 I added the device-side wave-tail split to `KGroupedKernel`. It counts all tiles from `off
          n954 [knob] N=10 score=0.9913 best-subtree=0.9913 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
            n1240 [knob] N=1 score=0.6568 best-subtree=0.6568 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
            n1543 [knob] N=8 score=0.9298 best-subtree=0.9298 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 128x128x16 sg4x2 pf2 wgs0
              n1592 [knob] N=3 score=0.9177 best-subtree=0.9177 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
                n2161 [knob] N=1 score=0.8798 best-subtree=0.8798 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf1 wgs0
                n2723 [knob] N=1 score=0.8944 best-subtree=0.8944 knob wgs on k_grouped: 128x128x16 sg4x2 pf2 wgs0 -> 128x128x16 sg4x2 pf2 wgs168
              n1731 [knob] N=4 score=0.9246 best-subtree=0.9296 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
                n2060 [knob] N=2 score=0.9296 best-subtree=0.9296 knob prefetch on k_grouped: 128x128x16 sg4x2 pf2 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
                  n2830 [knob] N=1 score=0.8780 best-subtree=0.8780 knob grf on k_grouped: 128x128x16 sg4x2 pf3 wgs0 -> 128x128x16 sg8x2 pf3 wgs224 g128
                n2605 [knob] N=1 score=0.9116 best-subtree=0.9116 knob cache_b on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 
          n1154 [knob] N=5 score=0.9622 best-subtree=0.9622 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n1379 [knob] N=1 score=0.5121 best-subtree=0.5121 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n1895 [knob] N=3 score=0.8877 best-subtree=0.8877 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0
              n2495 [knob] N=1 score=0.8774 best-subtree=0.8774 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
              n2918 [knob] N=1 score=0.8849 best-subtree=0.8849 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n2360 [knob] N=1 score=0.7713 best-subtree=0.7713 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x64 sg8x4 pf2 wgs0 b
        n571v2 [llm] N=19 score=1.0080 best-subtree=1.0080 Reverted the dual-K mainloop for forward and grad_input (back to 256x256x32 tiles, prefetc
          n910v1 [llm] N=7 score=0.9987 best-subtree=0.9987 The grad_weight kernel now finds each tile's group and (m, n) position with a direct divis
            n1292 [knob] N=5 score=0.9635 best-subtree=0.9635 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
              n2117 [knob] N=3 score=0.9272 best-subtree=0.9428 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf1 wgs0
                n2688 [knob] N=1 score=0.8860 best-subtree=0.8860 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 128x128x16 sg4x2 pf1 wgs0
                n2978 [knob] N=1 score=0.9428 best-subtree=0.9428 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
              n2445 [knob] N=1 score=0.8678 best-subtree=0.8678 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x8 pf3 wgs56 be2
            n1681 [knob] N=1 score=0.7704 best-subtree=0.7704 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x64 sg8x4 pf2 wgs0 b
          n910v2 [llm] N=5 score=0.9876 best-subtree=0.9876 The grad_weight kernel now gets the wave-tail split that forward and grad_input already ha
            n1590 [knob] N=3 score=0.9502 best-subtree=0.9502 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
              n2304 [knob] N=1 score=0.9314 best-subtree=0.9314 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf3 wgs0 
              n2735 [knob] N=1 score=0.9118 best-subtree=0.9118 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
            n1950 [knob] N=1 score=0.7107 best-subtree=0.7107 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n910v3 [llm] N=6 score=0.9958 best-subtree=0.9958 In forward and grad_input, the first tile is located and its first 3 K tiles are prefetche
            n1438 [knob] N=4 score=0.9868 best-subtree=0.9868 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
              n2215 [knob] N=1 score=0.6889 best-subtree=0.6889 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 64x128x32 sg2x2 pf3 wgs0 be2 
              n2543 [knob] N=2 score=0.7374 best-subtree=0.7374 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
                n2878 [knob] N=1 score=0.5380 best-subtree=0.5380 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x64 sg8x4 pf2 wgs0 be3
            n1776 [knob] N=1 score=0.6984 best-subtree=0.6984 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
        n571v3 [llm] N=13 score=0.9949 best-subtree=0.9978 I added a compile-time `kCarryBarrier` option and turned it on for grad_weight only. Each 
          n1030 [knob] N=5 score=0.9941 best-subtree=0.9978 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
            n1332 [knob] N=3 score=0.9978 best-subtree=0.9978 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf4 wgs0
              n2008 [knob] N=1 score=0.9895 best-subtree=0.9895 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
              n2401 [knob] N=1 score=0.9933 best-subtree=0.9933 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf3 wgs0 ca1
            n1643 [knob] N=1 score=0.6244 best-subtree=0.6244 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x64 sg8x4 pf2 wgs0 ca2
          n1185 [knob] N=5 score=0.9899 best-subtree=0.9899 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf3 wgs0 
            n1490 [knob] N=1 score=0.6915 best-subtree=0.6915 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si ca2 -> 256x256x32 sg16x4 pf3 wgs56 be
            n1817 [knob] N=3 score=0.7454 best-subtree=0.7454 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si ca2 -> 256x256x64 sg8x4 pf2 wgs0 b
              n2269 [knob] N=1 score=0.7217 best-subtree=0.7217 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x8 pf3 wgs56 g128
              n2654 [knob] N=1 score=0.7267 best-subtree=0.7267 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
          n2797 [knob] N=2 score=0.9474 best-subtree=0.9474 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
            n2913 [knob] N=1 score=0.7980 best-subtree=0.7980 knob wgs on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs0 g128
        n2600 [knob] N=1 score=0.6953 best-subtree=0.6953 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg16x4 pf3 wgs56 be
      n2262 [knob] N=1 score=0.6735 best-subtree=0.6735 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n151 [knob] N=1 score=0.7827 best-subtree=0.7827 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n1436 [knob] N=1 score=0.7939 best-subtree=0.7939 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
  n014 [knob] N=64 score=0.9416 best-subtree=0.9996 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
    n090 [knob] N=54 score=0.9443 best-subtree=0.9996 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n105 [knob] N=1 score=0.2164 best-subtree=0.2164 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
      n114 [knob] N=44 score=0.9356 best-subtree=0.9996 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n176 [knob] N=1 score=0.3361 best-subtree=0.3361 knob tile_k on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x64 sg16x4 pf2 wgs56 
        n217 [knob] N=9 score=0.8886 best-subtree=0.9408 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 512x128x32 sg16x2 pf4 wgs0 be2 si
          n296 [knob] N=6 score=0.9086 best-subtree=0.9408 knob grf on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg4x8 pf3 wgs0
            n689 [knob] N=1 score=0.5711 best-subtree=0.5711 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 64x128x32 sg2x2 pf3 wgs0 be2 
            n838 [knob] N=4 score=0.9119 best-subtree=0.9408 knob prefetch on m_colB: 512x128x32 sg16x2 pf4 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 b
              n908v1 [llm] N=1 score=0.9146 best-subtree=0.9146 The epilogue now spreads its 2D stores over 4 separate store payloads in rotation, instead
              n908v2 [llm] N=1 score=0.9199 best-subtree=0.9199 When there are at most 16 groups (every case in the suite), the scheduler builds a group t
              n908v3 [llm] N=1 score=0.9408 best-subtree=0.9408 The M-grouped kernel now picks a tile shape per group on the device, from offs: a group wi
          n380 [knob] N=2 score=0.8868 best-subtree=0.8868 knob wgs on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs224 g1
            n752 [knob] N=1 score=0.8575 best-subtree=0.8575 knob skip_idle on m_colB: 512x128x32 sg16x2 pf4 wgs0 be2 si -> 512x128x32 sg16x2 pf4 wgs0 
        n1205v1 [llm] N=1 score=0.6523 best-subtree=0.6523 Added an optional `Cfg::kRegPipe` register double-buffered mainloop for the M-grouped kind
        n1205v2 [llm] N=20 score=0.9910 best-subtree=0.9996 The scheduler now reads `offs` and computes the per-group tile counts and inclusive scan o
          n1542v1 [llm] N=6 score=0.9942 best-subtree=0.9942 grad_weight now gets the same wave-tail balancing as the M-grouped kernel: when the last p
            n2094 [knob] N=3 score=0.9600 best-subtree=0.9607 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
              n2417 [knob] N=1 score=0.9607 best-subtree=0.9607 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be1 
              n2831 [knob] N=1 score=0.9538 best-subtree=0.9538 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be4 
            n2232 [knob] N=2 score=0.9365 best-subtree=0.9453 knob wgs on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs112 be2 si
              n2633 [knob] N=1 score=0.9453 best-subtree=0.9453 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf4 wgs0
          n1542v2 [llm] N=1 score=0.6706 best-subtree=0.6706 The M-grouped kinds (m_rowB, m_colB) get a new register ping-pong mainloop (Cfg kDoubleBuf
          n1542v3 [llm] N=8 score=0.9996 best-subtree=0.9996 The grad_weight epilogue (kStoreChains = 4, k_grouped only) now splits the slab's 8x32 bf1
            n2090 [knob] N=6 score=0.9684 best-subtree=0.9684 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs168 be
              n2334 [knob] N=1 score=0.8642 best-subtree=0.8642 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0
              n2584 [knob] N=4 score=0.9188 best-subtree=0.9188 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs168 be2 si cb2 -> 512x128x32 sg16x2 pf3 wgs16
                n2683 [knob] N=1 score=0.6411 best-subtree=0.6411 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
                n2928 [knob] N=2 score=0.6603 best-subtree=0.6603 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
                  n2962 [knob] N=1 score=0.6552 best-subtree=0.6552 knob prefetch on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
            n2188 [knob] N=1 score=0.2286 best-subtree=0.2286 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
          n2031 [knob] N=4 score=0.9778 best-subtree=0.9778 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
            n2136 [knob] N=2 score=0.6532 best-subtree=0.6532 knob tile_k on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 256x256x64 sg8x4 pf2 wgs0 b
              n2785 [knob] N=1 score=0.5330 best-subtree=0.5330 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x64x32 sg8x1 pf4 wgs0 be2 si
            n2367 [knob] N=1 score=0.6315 best-subtree=0.6315 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n1205v3 [llm] N=12 score=0.9876 best-subtree=0.9876 The grad_weight epilogue now rotates its 8x32 output stores over 4 independent 2D-block pa
          n1552 [knob] N=1 score=0.8573 best-subtree=0.8573 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
          n1625 [knob] N=9 score=0.9841 best-subtree=0.9876 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
            n1717 [knob] N=1 score=0.6778 best-subtree=0.6778 knob tile on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 64x128x32 sg2x2 pf2 wgs0 be2 
            n1820 [knob] N=7 score=0.8440 best-subtree=0.9876 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
              n1906 [knob] N=1 score=0.8536 best-subtree=0.8536 knob barrier on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0 
              n2037v1 [llm] N=1 score=0.9651 best-subtree=0.9651 The last-wave split now picks 1, 2 or 4 sub-tiles by whichever finishes the tail soonest, 
              n2037v2 [llm] N=2 score=0.9876 best-subtree=0.9876 At startup the forward/grad_input kernel used to scan `offs` three times in a row: to coun
                n2222 [knob] N=1 score=0.7370 best-subtree=0.7370 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
              n2037v3 [llm] N=2 score=0.9821 best-subtree=0.9821 The forward/grad_input kernel now reads the per-kind `kStorePayloads` setting, and m_rowB 
                n2749 [knob] N=1 score=0.6380 best-subtree=0.6380 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
          n2880 [knob] N=1 score=0.5024 best-subtree=0.5024 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
      n292 [knob] N=2 score=0.8422 best-subtree=0.8422 knob wgs on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs0 g128
        n1577 [knob] N=1 score=0.5875 best-subtree=0.5875 knob cache_pf on k_grouped: 256x256x16 sg16x4 pf3 wgs0 g128 -> 256x256x16 sg16x4 pf3 wgs0 
      n2480 [knob] N=6 score=0.9352 best-subtree=0.9487 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
        n2485 [knob] N=1 score=0.7308 best-subtree=0.7308 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
        n2493 [knob] N=4 score=0.9350 best-subtree=0.9487 knob barrier on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs56
          n2501 [knob] N=2 score=0.9487 best-subtree=0.9487 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x32 sg4x8 pf3 wgs0 be1 s
            n2541 [knob] N=1 score=0.6496 best-subtree=0.6496 knob cache_a on k_grouped: 256x256x16 sg16x4 pf3 wgs56 be2 g128 -> 256x256x16 sg16x4 pf3 w
          n2509 [knob] N=1 score=0.9177 best-subtree=0.9177 knob sg on k_grouped: 256x256x16 sg16x4 pf3 wgs56 be2 g128 -> 256x256x16 sg8x8 pf3 wgs56 b
    n042 [knob] N=1 score=0.7745 best-subtree=0.7745 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n122 [knob] N=1 score=0.6933 best-subtree=0.6933 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
    n2240 [knob] N=7 score=0.9506 best-subtree=0.9506 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n2267 [knob] N=5 score=0.9503 best-subtree=0.9503 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2274 [knob] N=1 score=0.8188 best-subtree=0.8188 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be2 si
        n2321 [knob] N=3 score=0.9459 best-subtree=0.9459 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be
          n2326 [knob] N=1 score=0.6769 best-subtree=0.6769 knob tile on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 128x128x16 sg8x2 pf3 wgs56 g12
          n2574 [knob] N=1 score=0.9387 best-subtree=0.9387 knob barrier on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs56
      n2266 [knob] N=1 score=0.6799 best-subtree=0.6799 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
  n027 [knob] N=134 score=0.9944 best-subtree=1.0083 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
    n046 [knob] N=18 score=0.9845 best-subtree=0.9845 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be3
      n080 [knob] N=6 score=0.9836 best-subtree=0.9836 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
        n154 [knob] N=1 score=0.4042 best-subtree=0.4042 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
        n769 [knob] N=4 score=0.7556 best-subtree=0.7556 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n992 [knob] N=1 score=0.3469 best-subtree=0.3469 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
          n1412 [knob] N=2 score=0.7449 best-subtree=0.7449 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
            n2592 [knob] N=1 score=0.7313 best-subtree=0.7313 knob barrier on m_rowB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be4 
      n089 [knob] N=7 score=0.9653 best-subtree=0.9840 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n181 [knob] N=5 score=0.9840 best-subtree=0.9840 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
          n892 [knob] N=1 score=0.4016 best-subtree=0.4016 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
          n1206 [knob] N=3 score=0.9723 best-subtree=0.9723 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
            n2465 [knob] N=1 score=0.3763 best-subtree=0.3763 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
            n2836 [knob] N=1 score=0.9626 best-subtree=0.9626 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n509 [knob] N=1 score=0.9177 best-subtree=0.9177 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 128x128x16 sg4x2 pf3 wgs0 be3
      n1685 [knob] N=4 score=0.9667 best-subtree=0.9667 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 512x128x16 sg16x2 pf3 wgs0 be3
        n1851 [knob] N=1 score=0.6417 best-subtree=0.6417 knob cache_b on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be3 -> 512x128x16 sg16x2 pf3 wgs0 be
        n2012 [knob] N=2 score=0.7092 best-subtree=0.7598 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
          n2190 [knob] N=1 score=0.7598 best-subtree=0.7598 knob cache_pf on m_rowB: 64x256x32 sg2x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 s
    n043 [knob] N=62 score=0.9894 best-subtree=1.0083 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf2 wgs0 be2
      n134 [knob] N=13 score=0.9850 best-subtree=0.9858 knob barrier on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x16 sg8x4 pf2 wgs0 be3
        n242 [knob] N=5 score=0.9809 best-subtree=0.9831 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
          n913 [knob] N=3 score=0.9831 best-subtree=0.9831 knob barrier on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be3 -> 256x256x16 sg8x4 pf2 wgs0 be1
            n1993 [knob] N=1 score=0.7286 best-subtree=0.7286 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 64x256x32 sg2x4 pf3 wgs0 be2 si0
            n2520 [knob] N=1 score=0.9557 best-subtree=0.9557 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be1 -> 256x256x16 sg8x4 pf1 wgs0 be1
          n1418 [knob] N=1 score=0.7378 best-subtree=0.7378 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x64 sg8x4 pf2 wgs0 be2 
        n283 [knob] N=5 score=0.9858 best-subtree=0.9858 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n773 [knob] N=1 score=0.7530 best-subtree=0.7530 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n1140 [knob] N=3 score=0.9229 best-subtree=0.9229 knob grf on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be3 -> 256x256x16 sg16x4 pf2 wgs56 be3 g1
            n1730 [knob] N=1 score=0.8117 best-subtree=0.8117 knob tile on k_grouped: 256x256x16 sg16x4 pf2 wgs56 be3 g128 -> 128x256x16 sg8x8 pf2 wgs56
            n2325 [knob] N=1 score=0.9166 best-subtree=0.9166 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n2733 [knob] N=2 score=0.9648 best-subtree=0.9710 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be3 -> 256x256x16 sg8x4 pf1 wgs0 be3
          n2989 [knob] N=1 score=0.9710 best-subtree=0.9710 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be3 -> 256x256x16 sg8x4 pf1 wgs0 be2
      n172 [knob] N=33 score=0.9922 best-subtree=1.0083 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n187 [knob] N=30 score=1.0083 best-subtree=1.0083 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x32 sg8x4 pf2 wgs0 be2
          n272 [knob] N=1 score=0.7078 best-subtree=0.7078 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n593 [knob] N=15 score=1.0018 best-subtree=1.0018 knob barrier on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be2 -> 256x256x32 sg8x4 pf2 wgs0 be1
            n685 [knob] N=1 score=0.5606 best-subtree=0.5606 knob tile_k on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be1 -> 256x256x64 sg8x4 pf2 wgs0 be1
            n888 [knob] N=9 score=0.9466 best-subtree=0.9585 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
              n900 [knob] N=2 score=0.8953 best-subtree=0.8953 knob wgs on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be1 -> 256x256x32 sg8x4 pf2 wgs112 be1
                n2458 [knob] N=1 score=0.8935 best-subtree=0.8935 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
              n996 [knob] N=6 score=0.9500 best-subtree=0.9585 knob barrier on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be
                n1084 [knob] N=2 score=0.9506 best-subtree=0.9506 knob cache_b on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be1 si -> 512x128x32 sg16x2 pf3 wgs0 be
                  n1599 [knob] N=1 score=0.9170 best-subtree=0.9170 knob sg on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be1 -> 256x256x32 sg4x8 pf2 wgs0 be1
                n1329 [knob] N=3 score=0.9585 best-subtree=0.9585 knob sg on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be1 si -> 512x128x32 sg8x4 pf3 wgs0 be1 si
                  n1406 [knob] N=1 score=0.9541 best-subtree=0.9541 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                  n2473 [knob] N=1 score=0.9242 best-subtree=0.9242 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
            n2586 [knob] N=4 score=0.9626 best-subtree=0.9702 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2 si
              n2696 [knob] N=1 score=0.9490 best-subtree=0.9490 knob tile on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be1 -> 512x128x32 sg16x2 pf2 wgs0 be1
              n2921 [knob] N=2 score=0.9702 best-subtree=0.9702 knob prefetch on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be1 -> 256x256x32 sg8x4 pf3 wgs0 be1
                n2994 [knob] N=1 score=0.9679 best-subtree=0.9679 knob barrier on m_rowB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be1 
          n1676 [knob] N=13 score=0.9986 best-subtree=0.9986 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n1691 [knob] N=6 score=0.9944 best-subtree=0.9944 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
              n1912 [knob] N=3 score=0.9922 best-subtree=0.9922 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
                n2272 [knob] N=1 score=0.9817 best-subtree=0.9817 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb2 -> 256x256x32 sg4x8 pf2 wgs0
                n2645 [knob] N=1 score=0.9841 best-subtree=0.9841 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 be2 s
              n2042 [knob] N=2 score=0.9744 best-subtree=0.9744 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb2 -> 256x256x32 sg4x8 pf3 wgs112 be
                n2366 [knob] N=1 score=0.9016 best-subtree=0.9016 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs0 be2 si
            n1845 [knob] N=4 score=0.9811 best-subtree=0.9818 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
              n1919 [knob] N=1 score=0.7074 best-subtree=0.7074 knob grf on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be2 -> 256x256x32 sg16x4 pf2 wgs56 be2 g1
              n2147 [knob] N=2 score=0.9818 best-subtree=0.9818 knob barrier on m_rowB: 256x256x32 sg4x8 pf1 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be3 
                n2532 [knob] N=1 score=0.9718 best-subtree=0.9718 knob prefetch on k_grouped: 256x256x32 sg8x4 pf2 wgs0 be2 -> 256x256x32 sg8x4 pf1 wgs0 be2
            n2828 [knob] N=2 score=0.9629 best-subtree=0.9629 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 si
              n2930 [knob] N=1 score=0.5802 best-subtree=0.5802 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
        n266 [knob] N=1 score=0.6800 best-subtree=0.6800 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n1370 [knob] N=1 score=0.8571 best-subtree=0.8571 knob cache_pf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2
      n248 [knob] N=14 score=0.9857 best-subtree=0.9882 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n262 [knob] N=11 score=0.9852 best-subtree=0.9882 knob sg on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 si
          n807 [knob] N=9 score=0.9827 best-subtree=0.9882 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be
            n1280 [knob] N=7 score=0.9851 best-subtree=0.9882 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
              n1800 [knob] N=3 score=0.9809 best-subtree=0.9809 knob cache_b on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si0 -> 256x256x32 sg4x8 pf4 wgs0 be2
                n2411 [knob] N=1 score=0.9578 best-subtree=0.9578 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x128x16 sg8x2 pf2 wgs0 be2
                n2947 [knob] N=1 score=0.8311 best-subtree=0.8311 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x64x16 sg8x2 pf2 wgs0 be2
              n2005 [knob] N=3 score=0.9882 best-subtree=0.9882 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2
                n2099 [knob] N=1 score=0.5408 best-subtree=0.5408 knob tile_k on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
                n2779 [knob] N=1 score=0.8996 best-subtree=0.8996 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 128x128x16 sg2x4 pf3 wgs0 be2
            n1531 [knob] N=1 score=0.5774 best-subtree=0.5774 knob tile_k on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si0 -> 256x256x64 sg4x8 pf2 wgs0 be2 
          n984 [knob] N=1 score=0.9008 best-subtree=0.9008 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n276 [knob] N=1 score=0.3791 best-subtree=0.3791 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2565 [knob] N=1 score=0.6163 best-subtree=0.6163 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x64 sg8x4 pf2 wgs0 be2
      n2047 [knob] N=1 score=0.7449 best-subtree=0.7449 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n098 [knob] N=1 score=0.7088 best-subtree=0.7088 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2 
    n191 [knob] N=49 score=1.0041 best-subtree=1.0046 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n208 [knob] N=37 score=1.0046 best-subtree=1.0046 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2
        n265 [knob] N=1 score=0.5817 best-subtree=0.5817 knob tile_k on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x256x64 sg8x4 pf2 wgs0 be2
        n318 [knob] N=5 score=0.8275 best-subtree=0.8275 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg4x8 pf3 wgs0 be2 si
          n371 [knob] N=1 score=0.6258 best-subtree=0.6258 knob grf on m_colB: 64x256x32 sg4x8 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs224 be2 si g
          n438 [knob] N=3 score=0.7293 best-subtree=0.7293 knob cache_pf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2
            n547 [knob] N=1 score=0.4601 best-subtree=0.4601 knob grf on m_colB: 64x256x32 sg4x8 pf3 wgs0 be2 si -> 64x256x32 sg4x4 pf3 wgs224 be2 si g
            n642 [knob] N=1 score=0.7181 best-subtree=0.7181 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cp1 -> 256x256x32 sg4x8 pf3 wgs0 
        n715 [knob] N=30 score=0.9338 best-subtree=0.9535 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
          n778 [knob] N=1 score=0.3537 best-subtree=0.3537 knob cache_b on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 
          n836 [knob] N=27 score=0.7645 best-subtree=0.9535 knob cache_a on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 
            n906 [knob] N=1 score=0.4826 best-subtree=0.4826 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
            n950 [knob] N=24 score=0.7616 best-subtree=0.9535 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be1 
              n1048 [knob] N=1 score=0.5863 best-subtree=0.5863 knob cache_b on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2 
              n1162 [knob] N=21 score=0.9535 best-subtree=0.9535 knob cache_a on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si ca3 -> 128x256x32 sg4x4 pf3 wgs0 
                n1286 [knob] N=2 score=0.8414 best-subtree=0.8414 knob tile on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si ca2 -> 256x64x32 sg8x2 pf3 wgs0 be2 
                  n2053 [knob] N=1 score=0.7434 best-subtree=0.7434 knob cache_pf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1
                n1368 [knob] N=8 score=0.9128 best-subtree=0.9167 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 512x128x32 sg8x4 pf3 wgs0 be1 si
                  n1374 [knob] N=6 score=0.9167 best-subtree=0.9167 knob barrier on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be1
                    n1628 [knob] N=3 score=0.8832 best-subtree=0.8832 knob prefetch on m_rowB: 512x128x32 sg8x4 pf3 wgs0 be1 si -> 512x128x32 sg8x4 pf1 wgs0 be1
                      n1840 [knob] N=1 score=0.7811 best-subtree=0.7811 knob cache_pf on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si ca2 -> 128x256x32 sg4x4 pf3 wgs0
                      n2017 [knob] N=1 score=0.8688 best-subtree=0.8688 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be1 -> 128x256x16 sg4x4 pf4 wgs0 be1
                    n1700 [knob] N=2 score=0.8780 best-subtree=0.8815 knob sg on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be1 -> 256x256x16 sg4x8 pf4 wgs0 be1
                      n1889 [knob] N=1 score=0.8815 best-subtree=0.8815 knob tile_k on k_grouped: 256x256x16 sg4x8 pf4 wgs0 be1 -> 256x256x32 sg4x8 pf4 wgs0 be1
                  n1475 [knob] N=1 score=0.8074 best-subtree=0.8074 knob cache_pf on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si ca2 -> 128x256x32 sg4x4 pf3 wgs0
                n2106 [knob] N=10 score=0.9237 best-subtree=0.9319 knob sg on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si ca2 -> 128x256x32 sg2x8 pf3 wgs0 be2 s
                  n2229 [knob] N=1 score=0.7183 best-subtree=0.7183 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 64x256x32 sg2x4 pf3 wgs0 be1 si
                  n2333 [knob] N=8 score=0.9317 best-subtree=0.9319 knob cache_b on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2 
                    n2373 [knob] N=3 score=0.9213 best-subtree=0.9255 knob skip_idle on m_colB: 128x256x32 sg2x8 pf3 wgs0 be2 si ca2 -> 128x256x32 sg2x8 pf3 wgs
                      n2886 [knob] N=1 score=0.9193 best-subtree=0.9193 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be
                      n2981 [knob] N=1 score=0.9255 best-subtree=0.9255 knob prefetch on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 cb2 -> 256x256x16 sg8x4 pf3 wgs0
                    n2452 [knob] N=4 score=0.9319 best-subtree=0.9319 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
                      n2479 [knob] N=2 score=0.5963 best-subtree=0.5963 knob tile_k on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 cb2 -> 256x256x64 sg8x4 pf2 wgs0 b
                        n2999 [knob] N=1 score=0.5439 best-subtree=0.5439 knob tile on m_colB: 128x256x32 sg2x8 pf3 wgs0 be2 si ca2 -> 256x64x32 sg16x2 pf3 wgs0 be2
                      n2937 [knob] N=1 score=0.5622 best-subtree=0.5622 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
              n1958 [knob] N=1 score=0.6807 best-subtree=0.6807 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x64x16 sg8x1 pf4 wgs0 be2
            n1764 [knob] N=1 score=0.3486 best-subtree=0.3486 knob cache_b on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2 
          n1572 [knob] N=1 score=0.7076 best-subtree=0.7076 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 64x128x16 sg2x2 pf4 wgs0 be2
      n261 [knob] N=4 score=0.9394 best-subtree=0.9394 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
        n412 [knob] N=2 score=0.9103 best-subtree=0.9103 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be2
          n1997 [knob] N=1 score=0.9009 best-subtree=0.9009 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
        n989 [knob] N=1 score=0.5454 best-subtree=0.5454 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
      n366 [knob] N=1 score=0.6701 best-subtree=0.6701 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
      n2526 [knob] N=6 score=0.9584 best-subtree=0.9584 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be2
        n2575 [knob] N=4 score=0.5763 best-subtree=0.5781 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
          n2658 [knob] N=1 score=0.5328 best-subtree=0.5328 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 be2 -> 64x256x16 sg2x4 pf3 wgs0 be2
          n2744 [knob] N=2 score=0.5781 best-subtree=0.5781 knob barrier on k_grouped: 256x256x16 sg4x8 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be1
            n2817 [knob] N=1 score=0.3634 best-subtree=0.3634 knob grf on m_rowB: 256x256x64 sg4x8 pf2 wgs0 be2 si -> 256x256x64 sg8x8 pf2 wgs56 be2 si 
        n2640 [knob] N=1 score=0.5160 best-subtree=0.5160 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n287 [knob] N=3 score=0.9051 best-subtree=0.9051 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 128x256x16 sg8x4 pf3 wgs0 be2
      n409 [knob] N=1 score=0.9006 best-subtree=0.9006 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n1951 [knob] N=1 score=0.9004 best-subtree=0.9004 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
  n017 [knob] N=15 score=0.9232 best-subtree=0.9232 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
    n044 [knob] N=9 score=0.9035 best-subtree=0.9035 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
      n085 [knob] N=1 score=0.6567 best-subtree=0.6567 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
      n200 [knob] N=7 score=0.8237 best-subtree=0.8526 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n213 [knob] N=1 score=0.5908 best-subtree=0.5908 knob cache_a on k_grouped: 128x128x16 sg4x2 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0 ca3
        n1147 [knob] N=5 score=0.8266 best-subtree=0.8526 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 
          n1400 [knob] N=1 score=0.6408 best-subtree=0.6408 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x64 sg8x4 pf2 wgs112 b
          n1805 [knob] N=3 score=0.8162 best-subtree=0.8526 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg8x4 pf3 wgs0 
            n2152 [knob] N=1 score=0.8161 best-subtree=0.8161 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs112 
            n2758 [knob] N=1 score=0.8526 best-subtree=0.8526 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
    n048 [knob] N=4 score=0.8839 best-subtree=0.8839 knob grf on k_grouped: 128x128x16 sg4x2 pf3 wgs0 -> 128x128x16 sg8x2 pf3 wgs224 g128
      n126 [knob] N=1 score=0.6914 best-subtree=0.6914 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n245 [knob] N=2 score=0.8777 best-subtree=0.8777 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
        n1588 [knob] N=1 score=0.8702 best-subtree=0.8702 knob prefetch on k_grouped: 128x128x16 sg8x2 pf3 wgs224 g128 -> 128x128x16 sg8x2 pf4 wgs22
    n140 [knob] N=1 score=0.6583 best-subtree=0.6583 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
  n033 [knob] N=142 score=0.9459 best-subtree=1.0029 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
    n045 [knob] N=6 score=0.9238 best-subtree=0.9375 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 128x256x16 sg4x4 pf1 wgs0
      n108 [knob] N=4 score=0.9375 best-subtree=0.9375 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n278 [knob] N=2 score=0.9368 best-subtree=0.9368 knob cache_a on k_grouped: 128x256x16 sg4x4 pf1 wgs0 -> 128x256x16 sg4x4 pf1 wgs0 ca1
          n1743 [knob] N=1 score=0.8262 best-subtree=0.8262 knob sg on k_grouped: 128x256x16 sg4x4 pf1 wgs0 ca1 -> 128x256x16 sg8x4 pf1 wgs0 ca1
        n884 [knob] N=1 score=0.9256 best-subtree=0.9256 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
      n124 [knob] N=1 score=0.7247 best-subtree=0.7247 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n082 [knob] N=2 score=0.8537 best-subtree=0.8537 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 64x128x16 sg1x4 pf1 wgs0
      n1081 [knob] N=1 score=0.8277 best-subtree=0.8277 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
    n129 [knob] N=102 score=0.9572 best-subtree=1.0029 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n144 [knob] N=1 score=0.7821 best-subtree=0.7821 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
      n148 [knob] N=98 score=0.9428 best-subtree=1.0029 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n212 [knob] N=1 score=0.7989 best-subtree=0.7989 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
        n269 [knob] N=34 score=0.9942 best-subtree=0.9945 knob prefetch on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf3 wgs0
          n326 [knob] N=12 score=0.9827 best-subtree=0.9827 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
            n376 [knob] N=9 score=0.9746 best-subtree=0.9746 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 512x128x16 sg16x2 pf3 wgs0 be3
              n430 [knob] N=4 score=0.9677 best-subtree=0.9677 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
                n759 [knob] N=1 score=0.7951 best-subtree=0.7951 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
                n844 [knob] N=2 score=0.9563 best-subtree=0.9563 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 si
                  n939 [knob] N=1 score=0.5057 best-subtree=0.5057 knob tile_k on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
              n683 [knob] N=4 score=0.9673 best-subtree=0.9673 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be
                n794 [knob] N=2 score=0.9183 best-subtree=0.9183 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2 si
                  n1037 [knob] N=1 score=0.7142 best-subtree=0.7142 knob cache_b on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2 
                n890 [knob] N=1 score=0.9083 best-subtree=0.9083 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
            n400 [knob] N=1 score=0.3567 best-subtree=0.3567 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
            n973 [knob] N=1 score=0.3855 best-subtree=0.3855 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
          n336 [knob] N=1 score=0.3525 best-subtree=0.3525 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
          n528 [knob] N=20 score=0.9857 best-subtree=0.9945 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
            n537 [knob] N=5 score=0.9727 best-subtree=0.9727 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
              n590 [knob] N=2 score=0.9579 best-subtree=0.9625 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf1 wgs0 be2
                n895 [knob] N=1 score=0.9625 best-subtree=0.9625 knob sg on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
              n756 [knob] N=2 score=0.9511 best-subtree=0.9511 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be2
                n1003 [knob] N=1 score=0.9501 best-subtree=0.9501 knob prefetch on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
            n550 [knob] N=10 score=0.9912 best-subtree=0.9945 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
              n585 [knob] N=1 score=0.7195 best-subtree=0.7195 knob grf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
              n622 [knob] N=8 score=0.9945 best-subtree=0.9945 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 
                n705 [knob] N=5 score=0.9777 best-subtree=0.9777 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2 
                  n846 [knob] N=1 score=0.5506 best-subtree=0.5506 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
                  n942 [knob] N=3 score=0.9770 best-subtree=0.9770 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si cb1 -> 256x256x32 sg4x8 pf1 wgs0
                    n1007 [knob] N=1 score=0.9510 best-subtree=0.9510 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 cb1 -> 512x128x16 sg16x2 pf3 wgs0 be
                    n1086 [knob] N=1 score=0.9653 best-subtree=0.9653 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 cb1 -> 256x256x16 sg8x4 pf3 wgs0 
                n837 [knob] N=2 score=0.9497 best-subtree=0.9497 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be2
                  n901 [knob] N=1 score=0.9414 best-subtree=0.9414 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si cb1 -> 256x256x32 sg4x8 pf2 wgs0
            n789 [knob] N=4 score=0.9541 best-subtree=0.9541 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be2
              n831 [knob] N=2 score=0.9454 best-subtree=0.9454 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
                n1092 [knob] N=1 score=0.9337 best-subtree=0.9337 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
              n887 [knob] N=1 score=0.6749 best-subtree=0.6749 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n397 [knob] N=4 score=0.9168 best-subtree=0.9168 knob grf on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg16x4 pf1 wgs56 g128
          n475 [knob] N=1 score=0.8567 best-subtree=0.8567 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs0 be2 si
          n841 [knob] N=2 score=0.8869 best-subtree=0.8869 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
            n2451 [knob] N=1 score=0.6138 best-subtree=0.6138 knob tile on k_grouped: 256x256x16 sg16x4 pf1 wgs56 g128 -> 64x256x16 sg4x4 pf1 wgs56 g128
        n1099 [knob] N=58 score=0.9745 best-subtree=1.0029 knob cache_b on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 cb2
          n1124 [knob] N=10 score=0.9582 best-subtree=0.9681 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
            n1177 [knob] N=1 score=0.3837 best-subtree=0.3837 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 cb2 -> 256x256x16 sg8x4 pf1 wgs0 ca4 
            n1296 [knob] N=8 score=0.9619 best-subtree=0.9681 knob prefetch on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
              n1376 [knob] N=6 score=0.9675 best-subtree=0.9681 knob prefetch on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
                n1564 [knob] N=3 score=0.9561 best-subtree=0.9681 knob cache_b on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 
                  n1892 [knob] N=1 score=0.9672 best-subtree=0.9672 knob prefetch on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si cb2 -> 256x256x32 sg4x8 pf2 wgs0
                  n2552 [knob] N=1 score=0.9681 best-subtree=0.9681 knob sg on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf4 wgs0 be2 s
                n1785 [knob] N=2 score=0.9508 best-subtree=0.9508 knob prefetch on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
                  n2166 [knob] N=1 score=0.8711 best-subtree=0.8711 knob tile on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x128x32 sg4x4 pf4 wgs0 be2 si
              n1500 [knob] N=1 score=0.7863 best-subtree=0.7863 knob grf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
          n1131 [knob] N=45 score=0.9962 best-subtree=1.0029 knob prefetch on k_grouped: 256x256x16 sg8x4 pf1 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 cb2
            n1145 [knob] N=5 score=0.9530 best-subtree=0.9530 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x128x16 sg4x4 pf3 wgs0 cb2
              n1252 [knob] N=3 score=0.9371 best-subtree=0.9371 knob skip_idle on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be
                n1861 [knob] N=1 score=0.9284 best-subtree=0.9284 knob sg on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be2 si0
                n2609 [knob] N=1 score=0.9302 best-subtree=0.9302 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
              n1558 [knob] N=1 score=0.5085 best-subtree=0.5085 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
            n1167 [knob] N=20 score=0.9927 best-subtree=1.0029 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 cb1
              n1203 [knob] N=16 score=1.0029 best-subtree=1.0029 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
                n1258 [knob] N=1 score=0.6837 best-subtree=0.6837 knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
                n1306 [knob] N=9 score=0.9571 best-subtree=0.9628 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf1 wgs0 cb1
                  n1342 [knob] N=3 score=0.9401 best-subtree=0.9401 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 si
                    n1630 [knob] N=1 score=0.6768 best-subtree=0.6768 knob tile_k on k_grouped: 256x256x16 sg8x4 pf1 wgs0 cb1 -> 256x256x64 sg8x4 pf1 wgs0 cb1
                    n1830 [knob] N=1 score=0.9387 best-subtree=0.9387 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 cb1 -> 256x256x16 sg8x4 pf1 wgs0 be4 
                  n1348 [knob] N=5 score=0.9594 best-subtree=0.9628 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 cb1 -> 256x256x16 sg8x4 pf1 wgs0 be2 
                    n1381 [knob] N=1 score=0.7953 best-subtree=0.7953 knob cache_pf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs0 be4
                    n1701 [knob] N=3 score=0.9628 best-subtree=0.9628 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
                      n1708 [knob] N=1 score=0.9490 best-subtree=0.9490 knob wgs on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be2 cb1 -> 256x256x16 sg8x4 pf1 wgs224 be
                      n1864 [knob] N=1 score=0.5853 best-subtree=0.5853 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
                n1933 [knob] N=5 score=0.9762 best-subtree=0.9862 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf2 wgs0 cb1
                  n2006 [knob] N=3 score=0.9862 best-subtree=0.9862 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs0 be1 
                    n2096 [knob] N=1 score=0.6821 best-subtree=0.6821 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1 
                    n2394 [knob] N=1 score=0.9583 best-subtree=0.9583 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cb1 -> 256x256x16 sg8x4 pf1 wgs0 cb1
                  n2054 [knob] N=1 score=0.3735 best-subtree=0.3735 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cb1 -> 256x256x16 sg8x4 pf2 wgs0 ca4 
              n1215 [knob] N=2 score=0.8908 best-subtree=0.8908 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 64x256x16 sg2x4 pf3 wgs0 cb1
                n2209 [knob] N=1 score=0.7933 best-subtree=0.7933 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
              n1790 [knob] N=1 score=0.3900 best-subtree=0.3900 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf3 wgs0 cb4
            n1423 [knob] N=14 score=0.9857 best-subtree=0.9938 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf2 wgs0 cb2
              n1466 [knob] N=6 score=0.9878 best-subtree=0.9878 knob barrier on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cb2 -> 256x256x16 sg8x4 pf2 wgs0 be4 
                n1556 [knob] N=4 score=0.9457 best-subtree=0.9457 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be4 cb2 -> 256x256x16 sg8x4 pf2 wgs168 be
                  n1828 [knob] N=1 score=0.6979 best-subtree=0.6979 knob grf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
                  n1971 [knob] N=2 score=0.7785 best-subtree=0.7785 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf2 wgs168 be4 cb2 -> 256x256x16 sg8x4 pf2 wg
                    n2391 [knob] N=1 score=0.7515 best-subtree=0.7515 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
                n1663 [knob] N=1 score=0.5766 best-subtree=0.5766 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be4 cb2 -> 256x256x64 sg8x4 pf2 wgs0 b
              n1504 [knob] N=6 score=0.9919 best-subtree=0.9938 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cb2 -> 256x256x16 sg8x4 pf4 wgs0 cb2
                n1545 [knob] N=3 score=0.9888 best-subtree=0.9938 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
                  n1713 [knob] N=1 score=0.7644 best-subtree=0.7644 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 cb2 -> 64x128x16 sg4x4 pf4 wgs0 cb2
                  n1876 [knob] N=1 score=0.9938 best-subtree=0.9938 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb2 -> 256x256x32 sg4x8 pf3 wgs0 
                n1602 [knob] N=2 score=0.9558 best-subtree=0.9597 knob sg on k_grouped: 256x256x16 sg8x4 pf4 wgs0 cb2 -> 256x256x16 sg4x8 pf4 wgs0 cb2
                  n2138 [knob] N=1 score=0.9597 best-subtree=0.9597 knob cache_b on k_grouped: 256x256x16 sg4x8 pf4 wgs0 cb2 -> 256x256x16 sg4x8 pf4 wgs0
              n2046 [knob] N=1 score=0.6520 best-subtree=0.6520 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
            n2399 [knob] N=5 score=0.9592 best-subtree=0.9592 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
              n2408 [knob] N=1 score=0.7842 best-subtree=0.7842 knob tile on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 64x128x32 sg2x4 pf3 wgs0 be2 si
              n2413 [knob] N=3 score=0.9099 best-subtree=0.9099 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg4x8 pf3 wgs0 cb2
                n2487 [knob] N=1 score=0.6702 best-subtree=0.6702 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
                n2497 [knob] N=1 score=0.8337 best-subtree=0.8337 knob cache_pf on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 b
          n1299 [knob] N=1 score=0.6409 best-subtree=0.6409 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
          n1921 [knob] N=1 score=0.3517 best-subtree=0.3517 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
      n277 [knob] N=1 score=0.7442 best-subtree=0.7442 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
      n797 [knob] N=1 score=0.7531 best-subtree=0.7531 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 64x128x32 sg4x2 pf3 wgs0 be2 si
    n284 [knob] N=1 score=0.6944 best-subtree=0.6944 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 ca3
    n2217 [knob] N=30 score=0.9344 best-subtree=0.9998 knob sg on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg4x8 pf1 wgs0
      n2225 [knob] N=15 score=0.9490 best-subtree=0.9998 knob tile on k_grouped: 256x256x16 sg4x8 pf1 wgs0 -> 512x128x16 sg16x2 pf1 wgs0
        n2253 [knob] N=8 score=0.9635 best-subtree=0.9862 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2273 [knob] N=2 score=0.9494 best-subtree=0.9494 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n2661 [knob] N=1 score=0.9487 best-subtree=0.9487 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
          n2619 [knob] N=5 score=0.9862 best-subtree=0.9862 knob prefetch on k_grouped: 512x128x16 sg16x2 pf1 wgs0 -> 512x128x16 sg16x2 pf2 wgs0
            n2651 [knob] N=1 score=0.7611 best-subtree=0.7611 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
            n2656 [knob] N=3 score=0.9604 best-subtree=0.9604 knob sg on k_grouped: 512x128x16 sg16x2 pf2 wgs0 -> 512x128x16 sg8x4 pf2 wgs0
              n2665 [knob] N=1 score=0.5836 best-subtree=0.5836 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
              n2675 [knob] N=1 score=0.9476 best-subtree=0.9476 knob tile_k on k_grouped: 512x128x16 sg8x4 pf2 wgs0 -> 512x128x32 sg8x4 pf2 wgs0
        n2268 [knob] N=5 score=0.9373 best-subtree=0.9998 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n2377 [knob] N=1 score=0.9225 best-subtree=0.9225 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs112 be3 si
          n2767v1 [llm] N=1 score=0.9889 best-subtree=0.9889 M-grouped kernel (forward and dX): a row tile whose group has at most 192 valid rows is no
          n2767v2 [llm] N=1 score=0.9998 best-subtree=0.9998 Scheduler, both kernels: when there are at most 16 groups, each work-group reads offs once
          n2767v3 [llm] N=1 score=0.9981 best-subtree=0.9981 K-grouped kernel (dW): it now has the same device-side wave-tail split as the M-grouped ke
        n2722 [knob] N=1 score=0.7598 best-subtree=0.7598 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg4x4 pf3 wgs0 be2 si
      n2246 [knob] N=8 score=0.9339 best-subtree=0.9735 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2260 [knob] N=3 score=0.9471 best-subtree=0.9653 knob prefetch on k_grouped: 256x256x16 sg4x8 pf1 wgs0 -> 256x256x16 sg4x8 pf4 wgs0
          n2285 [knob] N=1 score=0.9596 best-subtree=0.9596 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2384 [knob] N=1 score=0.9653 best-subtree=0.9653 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
        n2279 [knob] N=4 score=0.9735 best-subtree=0.9735 knob sg on k_grouped: 256x256x16 sg4x8 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
          n2283 [knob] N=2 score=0.9611 best-subtree=0.9666 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 be2
            n2719 [knob] N=1 score=0.9666 best-subtree=0.9666 knob cache_b on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be2 -> 256x256x16 sg8x4 pf1 wgs0 be2 
          n2291 [knob] N=1 score=0.9178 best-subtree=0.9178 knob wgs on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs168
      n2298 [knob] N=6 score=0.9336 best-subtree=0.9619 knob cache_a on k_grouped: 256x256x16 sg4x8 pf1 wgs0 -> 256x256x16 sg4x8 pf1 wgs0 ca1
        n2331 [knob] N=3 score=0.9619 best-subtree=0.9619 knob prefetch on k_grouped: 256x256x16 sg4x8 pf1 wgs0 ca1 -> 256x256x16 sg4x8 pf3 wgs0 ca1
          n2372 [knob] N=1 score=0.9588 best-subtree=0.9588 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2715 [knob] N=1 score=0.6852 best-subtree=0.6852 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
        n2337 [knob] N=2 score=0.9430 best-subtree=0.9430 knob tile on k_grouped: 256x256x16 sg4x8 pf1 wgs0 ca1 -> 512x128x16 sg16x2 pf1 wgs0 ca1
          n2381 [knob] N=1 score=0.6651 best-subtree=0.6651 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
  n022 [knob] N=130 score=0.8934 best-subtree=0.9968 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0
    n047 [knob] N=122 score=0.9739 best-subtree=0.9968 knob tile on k_grouped: 64x256x16 sg2x4 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0
      n095 [knob] N=5 score=0.8967 best-subtree=0.9202 knob sg on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 256x128x16 sg16x2 pf3 wgs0
        n182 [knob] N=3 score=0.9202 best-subtree=0.9202 knob cache_b on k_grouped: 256x128x16 sg16x2 pf3 wgs0 -> 256x128x16 sg16x2 pf3 wgs0 cb2
          n1061 [knob] N=1 score=0.7934 best-subtree=0.7934 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x2 pf3 wgs0 be2 si
          n2097 [knob] N=1 score=0.7425 best-subtree=0.7425 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n244 [knob] N=1 score=0.7157 best-subtree=0.7157 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
      n104 [knob] N=2 score=0.8431 best-subtree=0.8431 knob tile on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 64x128x16 sg2x2 pf3 wgs0
        n202 [knob] N=1 score=0.7516 best-subtree=0.7516 knob barrier on k_grouped: 64x128x16 sg2x2 pf3 wgs0 -> 64x128x16 sg2x2 pf3 wgs0 be2
      n219 [knob] N=93 score=0.9597 best-subtree=0.9937 knob barrier on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0 be4
        n317 [knob] N=83 score=0.8910 best-subtree=0.9937 knob sg on k_grouped: 256x128x16 sg8x2 pf3 wgs0 be4 -> 256x128x16 sg8x4 pf3 wgs0 be4
          n445 [knob] N=78 score=0.9879 best-subtree=0.9937 knob tile on k_grouped: 256x128x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf3 wgs0 be4
            n544 [knob] N=1 score=0.7066 best-subtree=0.7066 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf3 wgs0 be4 
            n577 [knob] N=5 score=0.7569 best-subtree=0.7569 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
              n581 [knob] N=3 score=0.7354 best-subtree=0.7354 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf3 wgs168 be4
                n668 [knob] N=1 score=0.7332 best-subtree=0.7332 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
                n671 [knob] N=1 score=0.7091 best-subtree=0.7091 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be4 -> 256x256x16 sg4x8 pf3 wgs168 be4
              n627 [knob] N=1 score=0.7080 best-subtree=0.7080 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg16x4 pf3 wgs56 be4 g1
            n677 [knob] N=70 score=0.9668 best-subtree=0.9937 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf1 wgs0 be4
              n719 [knob] N=60 score=0.9682 best-subtree=0.9937 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
                n724 [knob] N=41 score=0.9610 best-subtree=0.9937 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
                  n801 [knob] N=1 score=0.5700 best-subtree=0.5700 knob tile_k on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x64 sg8x4 pf1 wgs0 be4
                  n866 [knob] N=28 score=0.9656 best-subtree=0.9937 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x16 sg8x4 pf1 wgs0 be3
                    n972 [knob] N=18 score=0.9904 best-subtree=0.9937 knob prefetch on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be3 -> 256x256x16 sg8x4 pf4 wgs0 be3
                      n1012 [knob] N=1 score=0.8435 best-subtree=0.8435 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x64x32 sg8x1 pf2 wgs0 be2 si
                      n1108 [knob] N=15 score=0.9814 best-subtree=0.9937 knob cache_a on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be3 -> 256x256x16 sg8x4 pf4 wgs0 be3 
                        n1217 [knob] N=3 score=0.9293 best-subtree=0.9479 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 512x128x32 sg16x2 pf2 wgs0 be2 si
                          n1977 [knob] N=1 score=0.9479 best-subtree=0.9479 knob barrier on m_rowB: 512x128x32 sg16x2 pf2 wgs0 be2 si -> 512x128x32 sg16x2 pf2 wgs0 be
                          n2308 [knob] N=1 score=0.3785 best-subtree=0.3785 knob cache_b on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be3 ca1 -> 256x256x16 sg8x4 pf4 wgs0 
                        n1321 [knob] N=10 score=0.9937 best-subtree=0.9937 knob barrier on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be4 
                          n1367 [knob] N=4 score=0.9787 best-subtree=0.9852 knob sg on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be4 si -> 256x256x32 sg8x4 pf2 wgs0 be4 si
                            n1872 [knob] N=2 score=0.9852 best-subtree=0.9852 knob barrier on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be4 si -> 256x256x32 sg8x4 pf2 wgs0 be1 
                              n2488 [knob] N=1 score=0.9607 best-subtree=0.9607 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
                            n2236 [knob] N=1 score=0.9395 best-subtree=0.9395 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be3 ca1 -> 128x256x16 sg4x4 pf4 wgs0 be3
                          n1652 [knob] N=5 score=0.9889 best-subtree=0.9889 knob prefetch on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be4 si -> 256x256x32 sg4x8 pf4 wgs0 be4
                            n1786 [knob] N=3 score=0.9722 best-subtree=0.9722 knob prefetch on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be3 ca1 -> 256x256x16 sg8x4 pf1 wgs0
                              n2434 [knob] N=1 score=0.3920 best-subtree=0.3920 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be3 ca1 -> 256x256x16 sg8x4 pf1 wgs0 
                              n2496 [knob] N=1 score=0.9625 best-subtree=0.9625 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
                            n2145 [knob] N=1 score=0.5735 best-subtree=0.5735 knob tile_k on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be4 si -> 256x256x64 sg4x8 pf2 wgs0 be4 s
                        n2352 [knob] N=1 score=0.3964 best-subtree=0.3964 knob cache_a on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be3 ca1 -> 256x256x16 sg8x4 pf4 wgs0 
                      n2192 [knob] N=1 score=0.6898 best-subtree=0.6898 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
                    n1010 [knob] N=5 score=0.9539 best-subtree=0.9539 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be
                      n1183 [knob] N=3 score=0.9538 best-subtree=0.9538 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be3 -> 256x256x16 sg8x4 pf1 wgs0 be3 
                        n2032 [knob] N=1 score=0.9420 best-subtree=0.9420 knob cache_b on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be3 ca1 -> 256x256x16 sg8x4 pf1 wgs0 
                        n2419 [knob] N=1 score=0.9259 best-subtree=0.9259 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
                      n1559 [knob] N=1 score=0.6529 best-subtree=0.6529 knob cache_b on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si0 -> 256x256x32 sg4x8 pf2 wgs0 be2
                    n1660 [knob] N=4 score=0.9429 best-subtree=0.9429 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
                      n1699 [knob] N=2 score=0.8906 best-subtree=0.8946 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be3 -> 256x64x16 sg8x1 pf1 wgs0 be3
                        n2344 [knob] N=1 score=0.8946 best-subtree=0.8946 knob sg on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
                      n1836 [knob] N=1 score=0.7019 best-subtree=0.7019 knob cache_b on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be3 -> 256x256x16 sg8x4 pf1 wgs0 be3 
                  n1414 [knob] N=10 score=0.9671 best-subtree=0.9671 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
                    n1424 [knob] N=8 score=0.6970 best-subtree=0.7182 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x16 sg8x4 pf1 wgs0 be4 
                      n1527 [knob] N=6 score=0.6929 best-subtree=0.7182 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 ca3 -> 256x256x16 sg8x4 pf1 wgs0 
                        n1732 [knob] N=4 score=0.7033 best-subtree=0.7182 knob barrier on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be1 
                          n2199 [knob] N=1 score=0.6517 best-subtree=0.6517 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be1 si -> 128x128x32 sg4x2 pf2 wgs0 be1 si
                          n2386 [knob] N=2 score=0.7182 best-subtree=0.7182 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be1 ca3 -> 256x256x16 sg8x4 pf1 wgs0
                            n2512 [knob] N=1 score=0.6031 best-subtree=0.6031 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be1 si -> 64x256x32 sg2x4 pf2 wgs0 be1 si
                        n1915 [knob] N=1 score=0.6340 best-subtree=0.6340 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be1 ca3 -> 64x256x16 sg2x4 pf1 wgs0 be1 
                      n1648 [knob] N=1 score=0.5614 best-subtree=0.5614 knob grf on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg16x4 pf2 wgs56 be2 si
                    n1464 [knob] N=1 score=0.5736 best-subtree=0.5736 knob tile_k on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
                  n2505 [knob] N=1 score=0.5220 best-subtree=0.5220 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
                n731 [knob] N=16 score=0.9694 best-subtree=0.9757 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x16 sg8x4 pf1 wgs0 be1
                  n768 [knob] N=9 score=0.9757 best-subtree=0.9757 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
                    n945 [knob] N=5 score=0.9467 best-subtree=0.9467 knob sg on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be1 -> 256x256x16 sg4x8 pf1 wgs0 be1
                      n1210 [knob] N=1 score=0.5761 best-subtree=0.5761 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
                      n1420 [knob] N=3 score=0.6432 best-subtree=0.6432 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
                        n1476 [knob] N=1 score=0.4835 best-subtree=0.4835 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb3 -> 128x256x32 sg4x4 pf3 wgs0 be2
                        n1667 [knob] N=1 score=0.5344 best-subtree=0.5344 knob cache_pf on k_grouped: 256x256x16 sg4x8 pf1 wgs0 be1 -> 256x256x16 sg4x8 pf1 wgs0 be1
                    n1143 [knob] N=3 score=0.8975 best-subtree=0.9195 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x128x32 sg16x2 pf2 wgs0 be2 si
                      n1593 [knob] N=1 score=0.9195 best-subtree=0.9195 knob sg on m_colB: 256x128x32 sg16x2 pf2 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be2 si
                      n1832 [knob] N=1 score=0.8424 best-subtree=0.8424 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
                  n825 [knob] N=1 score=0.6927 best-subtree=0.6927 knob tile_k on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be1 -> 256x256x64 sg8x4 pf1 wgs0 be1
                  n1962 [knob] N=5 score=0.9606 best-subtree=0.9730 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
                    n2103 [knob] N=3 score=0.9730 best-subtree=0.9730 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
                      n2383 [knob] N=1 score=0.9356 best-subtree=0.9356 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 
                      n2481 [knob] N=1 score=0.5740 best-subtree=0.5740 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
                    n2281 [knob] N=1 score=0.9181 best-subtree=0.9181 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be1 -> 128x128x16 sg4x2 pf1 wgs0 be1
                n1050 [knob] N=1 score=0.6349 best-subtree=0.6349 knob tile_k on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x64 sg8x4 pf1 wgs0 be4
                n1969 [knob] N=1 score=0.6965 best-subtree=0.6965 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
              n722 [knob] N=4 score=0.9174 best-subtree=0.9174 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
                n799 [knob] N=2 score=0.8923 best-subtree=0.9104 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs168 be2 si
                  n2062 [knob] N=1 score=0.9104 best-subtree=0.9104 knob tile_k on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x32 sg8x4 pf1 wgs0 be4
                n1278 [knob] N=1 score=0.8141 best-subtree=0.8141 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x16 sg8x4 pf1 wgs0 be4
              n823 [knob] N=1 score=0.6357 best-subtree=0.6357 knob tile_k on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x64 sg8x4 pf1 wgs0 be4
              n1792 [knob] N=4 score=0.9196 best-subtree=0.9196 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
                n1796 [knob] N=2 score=0.9152 best-subtree=0.9152 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 256x256x16 sg8x4 pf1 wgs0 be2
                  n1952 [knob] N=1 score=0.3372 best-subtree=0.3372 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
                n1799 [knob] N=1 score=0.8340 best-subtree=0.8340 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be4 -> 64x128x16 sg2x2 pf1 wgs0 be4
            n1644 [knob] N=1 score=0.7046 best-subtree=0.7046 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n450 [knob] N=1 score=0.6957 best-subtree=0.6957 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n584 [knob] N=2 score=0.8621 best-subtree=0.8621 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
            n1314 [knob] N=1 score=0.6718 best-subtree=0.6718 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n1469 [knob] N=1 score=0.6849 best-subtree=0.6849 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
        n349 [knob] N=4 score=0.9109 best-subtree=0.9109 knob grf on k_grouped: 256x128x16 sg8x2 pf3 wgs0 be4 -> 256x128x16 sg16x2 pf3 wgs112 be4 g
          n440 [knob] N=1 score=0.8736 best-subtree=0.8736 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
          n855 [knob] N=2 score=0.8951 best-subtree=0.8951 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
            n1947 [knob] N=1 score=0.7012 best-subtree=0.7012 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
        n502 [knob] N=4 score=0.9056 best-subtree=0.9056 knob sg on k_grouped: 256x128x16 sg8x2 pf3 wgs0 be4 -> 256x128x16 sg4x4 pf3 wgs0 be4
          n587 [knob] N=1 score=0.7107 best-subtree=0.7107 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
          n1057 [knob] N=2 score=0.8645 best-subtree=0.8645 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
            n2475 [knob] N=1 score=0.8406 best-subtree=0.8406 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
        n1304 [knob] N=1 score=0.7778 best-subtree=0.7778 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
      n595 [knob] N=1 score=0.6789 best-subtree=0.6789 knob cache_b on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0 cb3
      n2564 [knob] N=20 score=0.9631 best-subtree=0.9968 knob tile on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
        n2573 [knob] N=8 score=0.9635 best-subtree=0.9635 knob cache_b on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0 cb1
          n2615 [knob] N=1 score=0.7379 best-subtree=0.7379 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n2652 [knob] N=6 score=0.8903 best-subtree=0.9053 knob sg on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb1 -> 128x256x16 sg4x8 pf3 wgs0 cb1
            n2684 [knob] N=4 score=0.8863 best-subtree=0.9053 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
              n2739 [knob] N=2 score=0.9053 best-subtree=0.9053 knob tile_k on k_grouped: 128x256x16 sg4x8 pf3 wgs0 cb1 -> 128x256x64 sg4x8 pf2 wgs0 cb1
                n2901 [knob] N=1 score=0.4225 best-subtree=0.4225 knob sg on k_grouped: 128x256x64 sg4x8 pf2 wgs0 cb1 -> 128x256x64 sg2x8 pf2 wgs0 cb1
              n2863 [knob] N=1 score=0.8833 best-subtree=0.8833 knob prefetch on k_grouped: 128x256x16 sg4x8 pf3 wgs0 cb1 -> 128x256x16 sg4x8 pf4 wgs0 cb1
            n2728 [knob] N=1 score=0.6982 best-subtree=0.6982 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
        n2585 [knob] N=9 score=0.9367 best-subtree=0.9968 knob tile on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 256x128x16 sg4x4 pf3 wgs0
          n2625 [knob] N=7 score=0.9428 best-subtree=0.9968 knob prefetch on k_grouped: 256x128x16 sg4x4 pf3 wgs0 -> 256x128x16 sg4x4 pf2 wgs0
            n2778 [knob] N=2 score=0.9348 best-subtree=0.9348 knob barrier on k_grouped: 256x128x16 sg4x4 pf2 wgs0 -> 256x128x16 sg4x4 pf2 wgs0 be4
              n2997 [knob] N=1 score=0.8959 best-subtree=0.8959 knob tile on k_grouped: 256x128x16 sg4x4 pf2 wgs0 be4 -> 256x64x16 sg8x1 pf2 wgs0 be4
            n2940 [knob] N=4 score=0.9968 best-subtree=0.9968 knob tile on k_grouped: 256x128x16 sg4x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
              n2952 [knob] N=2 score=0.9711 best-subtree=0.9711 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x128x16 sg8x2 pf2 wgs0
                n2992 [knob] N=1 score=0.9613 best-subtree=0.9613 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
              n2987 [knob] N=1 score=0.7665 best-subtree=0.7665 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n2693 [knob] N=1 score=0.2265 best-subtree=0.2265 knob cache_a on k_grouped: 256x128x16 sg4x4 pf3 wgs0 -> 256x128x16 sg4x4 pf3 wgs0 ca4
        n2821 [knob] N=2 score=0.8933 best-subtree=0.8933 knob sg on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 128x256x16 sg4x8 pf3 wgs0
          n2856 [knob] N=1 score=0.8835 best-subtree=0.8835 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
    n093 [knob] N=2 score=0.8541 best-subtree=0.8541 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
      n911 [knob] N=1 score=0.8299 best-subtree=0.8299 knob tile on k_grouped: 64x256x16 sg2x4 pf3 wgs0 -> 256x64x16 sg16x1 pf3 wgs0
    n135 [knob] N=1 score=0.6740 best-subtree=0.6740 knob tile_k on k_grouped: 64x256x16 sg2x4 pf3 wgs0 -> 64x256x32 sg2x4 pf3 wgs0
    n454 [knob] N=3 score=0.8978 best-subtree=0.8978 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n458 [knob] N=1 score=0.8774 best-subtree=0.8774 knob cache_b on k_grouped: 64x256x16 sg2x4 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0 cb2
      n859 [knob] N=1 score=0.7006 best-subtree=0.7006 knob tile_k on k_grouped: 64x256x16 sg2x4 pf3 wgs0 -> 64x256x32 sg2x4 pf3 wgs0
    n2426 [knob] N=1 score=0.6595 best-subtree=0.6595 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
  n023 [knob] N=1 score=0.3614 best-subtree=0.3614 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca4
  n020 [knob] N=92 score=0.9962 best-subtree=1.0080 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
    n051 [knob] N=3 score=0.2276 best-subtree=0.2276 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n070 [knob] N=1 score=0.2249 best-subtree=0.2249 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
      n081 [knob] N=1 score=0.2205 best-subtree=0.2205 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 64x128x32 sg2x2 pf3 wgs0
    n049 [knob] N=86 score=0.9922 best-subtree=1.0080 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf4 wgs0
      n112 [knob] N=19 score=0.9772 best-subtree=0.9879 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n132 [knob] N=9 score=0.6891 best-subtree=0.9424 knob cache_a on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf4 wgs0 ca3
          n433 [knob] N=6 score=0.6883 best-subtree=0.9424 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 ca3 -> 256x128x32 sg8x2 pf4 wgs0 ca3
            n654 [knob] N=1 score=0.5479 best-subtree=0.5479 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x64x32 sg8x1 pf3 wgs0 be4 si
            n1072 [knob] N=4 score=0.9384 best-subtree=0.9424 knob cache_a on k_grouped: 256x128x32 sg8x2 pf4 wgs0 ca3 -> 256x128x32 sg8x2 pf4 wgs0
              n1233 [knob] N=1 score=0.5849 best-subtree=0.5849 knob tile_k on k_grouped: 256x128x32 sg8x2 pf4 wgs0 -> 256x128x64 sg8x2 pf2 wgs0
              n1354 [knob] N=2 score=0.9424 best-subtree=0.9424 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
                n1816 [knob] N=1 score=0.9162 best-subtree=0.9162 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf1 wgs0 be4
          n570 [knob] N=2 score=0.6840 best-subtree=0.6840 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs168 be4 si
            n902 [knob] N=1 score=0.3122 best-subtree=0.3122 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs168 be4 si -> 256x256x32 sg8x4 pf3 wgs168 
        n315 [knob] N=1 score=0.4241 best-subtree=0.4241 knob cache_a on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf4 wgs0 ca4
        n2061 [knob] N=8 score=0.9879 best-subtree=0.9879 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n2072 [knob] N=1 score=0.9204 best-subtree=0.9204 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 128x256x32 sg4x4 pf4 wgs0
          n2081v1 [llm] N=1 score=0.9724 best-subtree=0.9724 In the mainloop (`gemm_tile`, all kinds), each K tile's A/B loads and prefetch are now iss
          n2081v2 [llm] N=4 score=0.9777 best-subtree=0.9793 The scheduler now loads each lane's group start/end from `offs` into registers once per ke
            n2315v1 [llm] N=1 score=0.9602 best-subtree=0.9602 The grad_weight kernel now gives each work-group one contiguous run of tiles instead of ev
            n2315v2 [llm] N=1 score=0.7236 best-subtree=0.7236 The forward/dX mainloop now keeps two sets of A/B load registers (new compile-time flag kR
            n2315v3 [llm] N=1 score=0.9793 best-subtree=0.9793 The epilogue store gets a per-kind option kStorePayloads (default 1 for the forward/dX kin
          n2081v3 [llm] N=1 score=0.9751 best-subtree=0.9751 I added a new Cfg knob, `kSteadyLoop`, switched on only for m_rowB and m_colB. It splits t
      n119 [knob] N=27 score=0.9971 best-subtree=0.9971 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n137 [knob] N=21 score=0.9771 best-subtree=0.9960 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be4 
          n295 [knob] N=4 score=0.9573 best-subtree=0.9573 knob wgs on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 256x256x32 sg8x4 pf4 wgs224 be4 si
            n614 [knob] N=2 score=0.8842 best-subtree=0.8996 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 512x128x32 sg8x4 pf4 wgs0
              n1360 [knob] N=1 score=0.8996 best-subtree=0.8996 knob wgs on k_grouped: 512x128x32 sg8x4 pf4 wgs0 -> 512x128x32 sg8x4 pf4 wgs224
            n959 [knob] N=1 score=0.8616 best-subtree=0.8616 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 128x256x32 sg4x4 pf4 wgs0
          n356 [knob] N=15 score=0.9752 best-subtree=0.9960 knob cache_b on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf4 wgs0 cb2
            n477 [knob] N=12 score=0.9892 best-subtree=0.9960 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
              n782 [knob] N=7 score=0.9857 best-subtree=0.9960 knob barrier on k_grouped: 256x256x32 sg8x4 pf4 wgs0 cb2 -> 256x256x32 sg8x4 pf4 wgs0 be2 
                n1027 [knob] N=3 score=0.9942 best-subtree=0.9942 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
                  n1346 [knob] N=1 score=0.9841 best-subtree=0.9841 knob barrier on k_grouped: 256x256x32 sg8x4 pf4 wgs0 be2 cb2 -> 256x256x32 sg8x4 pf4 wgs0 
                  n2025 [knob] N=1 score=0.6546 best-subtree=0.6546 knob grf on k_grouped: 256x256x32 sg8x4 pf4 wgs0 be2 cb2 -> 256x256x32 sg16x4 pf4 wgs56 be
                n1274 [knob] N=3 score=0.9852 best-subtree=0.9960 knob barrier on k_grouped: 256x256x32 sg8x4 pf4 wgs0 be2 cb2 -> 256x256x32 sg8x4 pf4 wgs0 
                  n1392 [knob] N=1 score=0.9960 best-subtree=0.9960 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 256x256x32 sg8x4 pf4 wgs0 be4 
                  n1936 [knob] N=1 score=0.9889 best-subtree=0.9889 knob sg on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 256x256x32 sg4x8 pf4 wgs0 be4 si
              n828 [knob] N=3 score=0.9632 best-subtree=0.9632 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 cb2 -> 512x128x32 sg16x2 pf4 wgs0 cb2
                n1112 [knob] N=1 score=0.7777 best-subtree=0.7777 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 64x256x32 sg2x8 pf4 wgs0 be4 si
                n1779 [knob] N=1 score=0.9520 best-subtree=0.9520 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 si
              n2765 [knob] N=1 score=0.6864 best-subtree=0.6864 knob grf on k_grouped: 256x256x32 sg8x4 pf4 wgs0 cb2 -> 256x256x32 sg16x4 pf4 wgs56 cb2 g1
            n696 [knob] N=1 score=0.7205 best-subtree=0.7205 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 256x256x64 sg8x4 pf2 wgs0 be4 s
            n1874 [knob] N=1 score=0.8098 best-subtree=0.8098 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 cb2 -> 128x128x32 sg4x2 pf4 wgs0 cb2
          n1189 [knob] N=1 score=0.7001 best-subtree=0.7001 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x64x32 sg8x1 pf4 wgs0
        n238 [knob] N=1 score=0.6887 best-subtree=0.6887 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n520 [knob] N=4 score=0.9320 best-subtree=0.9370 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 512x128x32 sg16x2 pf4 wgs0 be2 si
          n573 [knob] N=1 score=0.9292 best-subtree=0.9292 knob cache_b on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf4 wgs0 cb1
          n1228 [knob] N=2 score=0.9370 best-subtree=0.9370 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n2755 [knob] N=1 score=0.8932 best-subtree=0.8932 knob sg on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg4x8 pf4 wgs0
      n179 [knob] N=33 score=0.9929 best-subtree=1.0080 knob prefetch on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf1 wgs0
        n223 [knob] N=30 score=0.9943 best-subtree=1.0080 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n351 [knob] N=1 score=0.7545 best-subtree=0.7545 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
          n398 [knob] N=27 score=0.9714 best-subtree=1.0080 knob sg on k_grouped: 256x256x32 sg8x4 pf1 wgs0 -> 256x256x32 sg4x8 pf1 wgs0
            n478 [knob] N=1 score=0.8432 best-subtree=0.8432 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be2 si
            n609 [knob] N=24 score=0.9721 best-subtree=1.0080 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
              n649 [knob] N=5 score=0.9687 best-subtree=0.9687 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
                n991 [knob] N=3 score=0.7671 best-subtree=0.7860 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x64x32 sg8x1 pf3 wgs0 be3 si
                  n1350 [knob] N=1 score=0.4615 best-subtree=0.4615 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
                  n2051 [knob] N=1 score=0.7860 best-subtree=0.7860 knob sg on k_grouped: 256x256x32 sg4x8 pf1 wgs0 -> 256x256x32 sg8x4 pf1 wgs0
                n1149 [knob] N=1 score=0.7438 best-subtree=0.7438 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x64 sg8x4 pf2 wgs0 b
              n744 [knob] N=15 score=0.9699 best-subtree=1.0080 knob prefetch on k_grouped: 256x256x32 sg4x8 pf1 wgs0 -> 256x256x32 sg4x8 pf2 wgs0
                n856 [knob] N=9 score=0.8403 best-subtree=0.9999 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 64x256x32 sg2x8 pf3 wgs0 be3 si
                  n1241 [knob] N=1 score=0.8346 best-subtree=0.8346 knob barrier on k_grouped: 256x256x32 sg4x8 pf2 wgs0 -> 256x256x32 sg4x8 pf2 wgs0 be4
                  n1461v1 [llm] N=3 score=0.9999 best-subtree=0.9999 The grad_weight (K-grouped) kernel now splits its last partial wave the same way the forwa
                    n1714 [knob] N=1 score=0.9849 best-subtree=0.9849 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
                    n1980 [knob] N=1 score=0.8730 best-subtree=0.8730 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
                  n1461v2 [llm] N=2 score=0.9736 best-subtree=0.9789 The forward/dX tail balancing now picks the cheapest of three options: no split, splitting
                    n1825 [knob] N=1 score=0.9789 best-subtree=0.9789 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
                  n1461v3 [llm] N=2 score=0.9883 best-subtree=0.9883 In the forward/dX and grad_weight kernels, each work-group finds its first tile and immedi
                    n1783 [knob] N=1 score=0.6955 best-subtree=0.6955 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
                n1040 [knob] N=1 score=0.6974 best-subtree=0.6974 knob grf on k_grouped: 256x256x32 sg4x8 pf2 wgs0 -> 256x256x32 sg16x4 pf2 wgs56 g128
                n2759 [knob] N=4 score=0.9685 best-subtree=1.0080 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
                  n2799v1 [llm] N=1 score=1.0080 best-subtree=1.0080 I ported the device-side wave-tail split from the M-grouped kernel into KGroupedKernel (gr
                  n2799v2 [llm] N=1 score=0.9899 best-subtree=0.9899 A new Scheduler::locate_two() makes one pass over offs that counts all tiles and finds thi
                  n2799v3 [llm] N=1 score=0.9925 best-subtree=0.9925 A per-kind Cfg knob, kGroupTable, set through "extra" for all three kinds. When there are 
              n1650 [knob] N=3 score=0.9395 best-subtree=0.9395 knob tile_k on k_grouped: 256x256x32 sg4x8 pf1 wgs0 -> 256x256x16 sg4x8 pf1 wgs0
                n1656 [knob] N=1 score=0.8944 best-subtree=0.8944 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 512x128x32 sg16x2 pf3 wgs0 be3 si
                n1905 [knob] N=1 score=0.9379 best-subtree=0.9379 knob barrier on k_grouped: 256x256x16 sg4x8 pf1 wgs0 -> 256x256x16 sg4x8 pf1 wgs0 be2
            n1366 [knob] N=1 score=0.7508 best-subtree=0.7508 knob grf on k_grouped: 256x256x32 sg4x8 pf1 wgs0 -> 256x256x32 sg16x4 pf1 wgs56 g128
          n1222 [knob] N=1 score=0.6064 best-subtree=0.6064 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
        n246 [knob] N=1 score=0.6680 best-subtree=0.6680 knob grf on k_grouped: 256x256x32 sg8x4 pf1 wgs0 -> 256x256x32 sg8x8 pf1 wgs56 g128
        n569 [knob] N=1 score=0.5334 best-subtree=0.5334 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n386 [knob] N=6 score=0.9293 best-subtree=0.9484 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
        n389 [knob] N=4 score=0.9484 best-subtree=0.9484 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n896 [knob] N=2 score=0.9374 best-subtree=0.9374 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
            n2746 [knob] N=1 score=0.9324 best-subtree=0.9324 knob sg on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 si
          n1312 [knob] N=1 score=0.9128 best-subtree=0.9128 knob sg on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg4x8 pf4 wgs0
        n527 [knob] N=1 score=0.8967 best-subtree=0.8967 knob prefetch on m_colB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf4 wgs0 be2
    n099 [knob] N=1 score=0.7235 best-subtree=0.7235 knob grf on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg16x4 pf3 wgs56 g128
    n199 [knob] N=1 score=0.3693 best-subtree=0.3693 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
  n025 [knob] N=71 score=0.9141 best-subtree=1.0076 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x4 pf3 wgs0 be2 si
    n050 [knob] N=3 score=0.8694 best-subtree=0.8715 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs168
      n1411 [knob] N=1 score=0.8163 best-subtree=0.8163 knob sg on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
      n2678 [knob] N=1 score=0.8715 best-subtree=0.8715 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
    n065 [knob] N=57 score=0.8998 best-subtree=1.0076 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
      n107 [knob] N=41 score=0.9108 best-subtree=1.0076 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0 be4
        n1688v1 [llm] N=12 score=0.9847 best-subtree=1.0038 The last wave of tiles is split into narrower sub-tiles, and these used to start cold. Now
          n1988 [knob] N=7 score=0.9871 best-subtree=0.9956 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n2183 [knob] N=3 score=0.9956 best-subtree=0.9956 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
              n2414 [knob] N=1 score=0.7199 best-subtree=0.7199 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 64x128x32 sg2x2 pf3 wgs0 be1 si
              n2637 [knob] N=1 score=0.3721 best-subtree=0.3721 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n2244 [knob] N=3 score=0.9912 best-subtree=0.9912 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n2545 [knob] N=1 score=0.9750 best-subtree=0.9750 knob skip_idle on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be
              n2903 [knob] N=1 score=0.5290 best-subtree=0.5290 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
          n2071 [knob] N=3 score=0.9551 best-subtree=0.9551 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
            n2348 [knob] N=1 score=0.9370 best-subtree=0.9370 knob prefetch on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf2 wgs0 b
            n2809 [knob] N=1 score=0.7968 best-subtree=0.7968 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x64x32 sg16x1 pf3 wgs0 be4
          n2996 [knob] N=1 score=1.0038 best-subtree=1.0038 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n1688v2 [llm] N=9 score=0.9893 best-subtree=0.9893 I added a new Cfg knob, `kLoadBeforeWait`, turned on for m_rowB and m_colB through configs
          n1987 [knob] N=3 score=0.9561 best-subtree=0.9561 knob sg on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg4x8 pf3 wgs0 be4
            n2303 [knob] N=1 score=0.9117 best-subtree=0.9117 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
            n2838 [knob] N=1 score=0.9524 best-subtree=0.9524 knob tile on k_grouped: 256x256x32 sg4x8 pf3 wgs0 be4 -> 512x128x32 sg16x2 pf3 wgs0 be4
          n2058 [knob] N=5 score=0.9799 best-subtree=0.9845 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg8x4 pf3 wgs224 be4
            n2148 [knob] N=1 score=0.8835 best-subtree=0.8835 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs224 be4 -> 256x128x32 sg8x2 pf3 wgs224 be4
            n2392 [knob] N=3 score=0.9845 best-subtree=0.9845 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
              n2582 [knob] N=1 score=0.9609 best-subtree=0.9609 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
              n2732 [knob] N=1 score=0.9783 best-subtree=0.9783 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs224 be4 -> 256x256x32 sg8x4 pf3 wgs224 
        n1688v3 [llm] N=18 score=1.0076 best-subtree=1.0076 I added a new Cfg knob, `kStorePayloads` (set to 4 for k_grouped only). The grad_weight ep
          n1939 [knob] N=1 score=0.7609 best-subtree=0.7609 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
          n2023 [knob] N=15 score=0.9914 best-subtree=0.9914 knob cache_b on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg8x4 pf3 wgs0 be4 
            n2070 [knob] N=6 score=0.9748 best-subtree=0.9863 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
              n2198 [knob] N=3 score=0.9853 best-subtree=0.9863 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf2 wgs0 be
                n2474 [knob] N=1 score=0.9802 best-subtree=0.9802 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                n2772 [knob] N=1 score=0.9863 best-subtree=0.9863 knob cache_a on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 cb2 -> 256x256x32 sg8x4 pf3 wgs0 
              n2305 [knob] N=2 score=0.9806 best-subtree=0.9850 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
                n2534 [knob] N=1 score=0.9850 best-subtree=0.9850 knob skip_idle on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be
            n2134 [knob] N=4 score=0.9693 best-subtree=0.9693 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
              n2234 [knob] N=1 score=0.6968 best-subtree=0.6968 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
              n2359 [knob] N=2 score=0.7438 best-subtree=0.7438 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
                n2698 [knob] N=1 score=0.6951 best-subtree=0.6951 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 cb2 -> 256x128x32 sg8x4 pf3 wgs0 be4
            n2829 [knob] N=4 score=0.9899 best-subtree=0.9899 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 cb2 -> 256x256x32 sg8x4 pf3 wgs224 be
              n2873 [knob] N=1 score=0.7458 best-subtree=0.7458 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
              n2927 [knob] N=2 score=0.7463 best-subtree=0.7463 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
                n2934 [knob] N=1 score=0.7448 best-subtree=0.7448 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2631 [knob] N=1 score=0.8068 best-subtree=0.8068 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg16x2 pf3 wgs0 be2 si
        n2959 [knob] N=1 score=0.8537 best-subtree=0.8537 knob grf on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be2 si -> 128x128x32 sg8x4 pf3 wgs112 be2 si
      n153 [knob] N=5 score=0.9011 best-subtree=0.9055 knob barrier on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be2 si -> 128x128x32 sg4x4 pf3 wgs0 be3 
        n1942 [knob] N=1 score=0.7119 best-subtree=0.7119 knob tile on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be3 si -> 64x128x32 sg2x2 pf3 wgs0 be3 si
        n2120 [knob] N=3 score=0.9015 best-subtree=0.9055 knob cache_b on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0 cb2
          n2407 [knob] N=1 score=0.9055 best-subtree=0.9055 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 cb2 -> 256x256x32 sg8x4 pf4 wgs0 cb2
          n2784 [knob] N=1 score=0.7729 best-subtree=0.7729 knob tile on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be3 si -> 64x256x32 sg2x4 pf3 wgs0 be3 si
      n2043 [knob] N=5 score=0.9077 best-subtree=0.9077 knob cache_a on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0 ca2
        n2049 [knob] N=1 score=0.6465 best-subtree=0.6465 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2059 [knob] N=3 score=0.8627 best-subtree=0.8627 knob wgs on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be2 si -> 128x128x32 sg4x4 pf3 wgs168 be2 si
          n2293 [knob] N=1 score=0.7565 best-subtree=0.7565 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be2 si
          n2672 [knob] N=1 score=0.6407 best-subtree=0.6407 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
      n2685 [knob] N=5 score=0.8872 best-subtree=0.9026 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf1 wgs0
        n2694 [knob] N=2 score=0.8974 best-subtree=0.9026 knob tile_k on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be2 si -> 128x128x64 sg4x4 pf2 wgs0 be2 s
          n2751 [knob] N=1 score=0.9026 best-subtree=0.9026 knob cache_a on k_grouped: 256x256x32 sg8x4 pf1 wgs0 -> 256x256x32 sg8x4 pf1 wgs0 ca1
        n2737 [knob] N=2 score=0.8887 best-subtree=0.8887 knob tile_k on k_grouped: 256x256x32 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
          n2844 [knob] N=1 score=0.8640 best-subtree=0.8640 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n205 [knob] N=6 score=0.9031 best-subtree=0.9031 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
      n239 [knob] N=4 score=0.9022 best-subtree=0.9022 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
        n2191 [knob] N=1 score=0.8585 best-subtree=0.8585 knob grf on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg16x4 pf2 wgs56 g128
        n2599 [knob] N=2 score=0.8665 best-subtree=0.8665 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 512x128x32 sg8x4 pf3 wgs0 be4 si
          n3000 [knob] N=1 score=0.8161 best-subtree=0.8161 knob grf on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg16x4 pf2 wgs56 g128
      n1075 [knob] N=1 score=0.6603 best-subtree=0.6603 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg16x4 pf3 wgs56 be4 si
    n2449 [knob] N=4 score=0.8732 best-subtree=0.8841 knob prefetch on m_rowB: 128x128x32 sg4x4 pf3 wgs0 be2 si -> 128x128x32 sg4x4 pf1 wgs0 be2
      n2494 [knob] N=1 score=0.8648 best-subtree=0.8648 knob cache_a on m_rowB: 128x128x32 sg4x4 pf1 wgs0 be2 si -> 128x128x32 sg4x4 pf1 wgs0 be2 
      n2539 [knob] N=2 score=0.8841 best-subtree=0.8841 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
        n2852 [knob] N=1 score=0.8225 best-subtree=0.8225 knob grf on m_rowB: 128x128x32 sg4x4 pf1 wgs0 be2 si -> 128x128x32 sg4x4 pf1 wgs224 be2 si
  n029 [knob] N=2 score=0.8247 best-subtree=0.8247 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg16x2 pf3 wgs0 be2 si
    n189 [knob] N=1 score=0.7292 best-subtree=0.7292 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
  n016 [knob] N=70 score=0.9499 best-subtree=0.9590 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2 si
    n052 [knob] N=24 score=0.9473 best-subtree=0.9574 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
      n097 [knob] N=19 score=0.9574 best-subtree=0.9574 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n268 [knob] N=7 score=0.9567 best-subtree=0.9567 knob prefetch on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf2 wgs0 be2
          n618 [knob] N=1 score=0.6841 best-subtree=0.6841 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n821 [knob] N=5 score=0.9506 best-subtree=0.9506 knob barrier on m_colB: 512x128x32 sg8x4 pf2 wgs0 be2 si -> 512x128x32 sg8x4 pf2 wgs0 be3 
            n1047 [knob] N=2 score=0.9193 best-subtree=0.9193 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
              n2754 [knob] N=1 score=0.8896 best-subtree=0.8896 knob grf on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg16x4 pf2 wgs56 g128
            n1128 [knob] N=2 score=0.9397 best-subtree=0.9397 knob cache_b on m_colB: 512x128x32 sg8x4 pf2 wgs0 be3 si -> 512x128x32 sg8x4 pf2 wgs0 be3 
              n1204 [knob] N=1 score=0.9241 best-subtree=0.9241 knob sg on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg4x8 pf2 wgs0
        n334 [knob] N=4 score=0.9375 best-subtree=0.9375 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
          n640 [knob] N=2 score=0.9288 best-subtree=0.9288 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs224
            n1295 [knob] N=1 score=0.8006 best-subtree=0.8006 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf2 wgs224 -> 256x256x16 sg8x4 pf2 wgs224 cp1
          n1073 [knob] N=1 score=0.9220 best-subtree=0.9220 knob barrier on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0 be2
        n1405 [knob] N=7 score=0.9529 best-subtree=0.9529 knob sg on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
          n1455 [knob] N=2 score=0.9210 best-subtree=0.9210 knob skip_idle on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 
            n2189 [knob] N=1 score=0.8926 best-subtree=0.8926 knob sg on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg4x8 pf2 wgs0
          n1519 [knob] N=4 score=0.9479 best-subtree=0.9479 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
            n1888 [knob] N=2 score=0.9173 best-subtree=0.9173 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
              n2867 [knob] N=1 score=0.8005 best-subtree=0.8005 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 64x128x16 sg2x2 pf2 wgs0
            n2416 [knob] N=1 score=0.5929 best-subtree=0.5929 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
      n157 [knob] N=1 score=0.7634 best-subtree=0.7634 knob tile on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
      n726 [knob] N=3 score=0.8834 best-subtree=0.8953 knob grf on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x8 pf2 wgs56 g128
        n883 [knob] N=1 score=0.8953 best-subtree=0.8953 knob cache_a on k_grouped: 256x256x16 sg8x8 pf2 wgs56 g128 -> 256x256x16 sg8x8 pf2 wgs56 c
        n1770 [knob] N=1 score=0.8134 best-subtree=0.8134 knob tile on k_grouped: 256x256x16 sg8x8 pf2 wgs56 g128 -> 128x256x16 sg8x8 pf2 wgs56 g128
    n067 [knob] N=26 score=0.9418 best-subtree=0.9590 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be4
      n102 [knob] N=4 score=0.9167 best-subtree=0.9167 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
        n673 [knob] N=2 score=0.9069 best-subtree=0.9069 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf4 wgs0 be4
          n2276 [knob] N=1 score=0.9002 best-subtree=0.9002 knob wgs on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs224 be2 si
        n1246 [knob] N=1 score=0.6871 best-subtree=0.6871 knob tile_k on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x64 sg8x4 pf1 wgs0 be2 s
      n233 [knob] N=8 score=0.9436 best-subtree=0.9436 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf4 wgs0 be4
        n370 [knob] N=6 score=0.7983 best-subtree=0.8497 knob cache_pf on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2
          n947 [knob] N=4 score=0.8497 best-subtree=0.8497 knob tile on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x128x32 sg8x2 pf3 wgs0 be2
            n1417 [knob] N=1 score=0.3668 best-subtree=0.3668 knob cache_b on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be4 -> 256x256x16 sg8x4 pf4 wgs0 be4 
            n1736 [knob] N=2 score=0.8309 best-subtree=0.8309 knob wgs on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be4 -> 256x256x16 sg8x4 pf4 wgs168 be4
              n2812 [knob] N=1 score=0.7841 best-subtree=0.7841 knob sg on k_grouped: 256x256x16 sg8x4 pf4 wgs168 be4 -> 256x256x16 sg4x8 pf4 wgs168 be4
          n1077 [knob] N=1 score=0.7602 best-subtree=0.7602 knob prefetch on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si cp1 -> 512x128x32 sg8x4 pf1 wgs0
        n766 [knob] N=1 score=0.6596 best-subtree=0.6596 knob grf on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg32x2 pf3 wgs56 be2 si
      n1908 [knob] N=13 score=0.9532 best-subtree=0.9590 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg8x4 pf3 wgs0 be4
        n1938 [knob] N=5 score=0.9408 best-subtree=0.9524 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
          n1994 [knob] N=3 score=0.9521 best-subtree=0.9524 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg4x8 pf3 wgs0 be2 si0
            n2119 [knob] N=1 score=0.9463 best-subtree=0.9463 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg8x4 pf3 wgs0 be1
            n2180 [knob] N=1 score=0.9524 best-subtree=0.9524 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg8x4 pf3 wgs0 be3
          n2040 [knob] N=1 score=0.8040 best-subtree=0.8040 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x8 pf3 wgs56 be2 si
        n1982 [knob] N=5 score=0.9590 best-subtree=0.9590 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1989 [knob] N=3 score=0.9469 best-subtree=0.9545 knob sg on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
            n2089 [knob] N=1 score=0.9238 best-subtree=0.9238 knob sg on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg4x8 pf3 wgs0 be4
            n2158 [knob] N=1 score=0.9545 best-subtree=0.9545 knob barrier on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be
          n1999 [knob] N=1 score=0.3439 best-subtree=0.3439 knob cache_a on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs0 be2 
        n2461 [knob] N=2 score=0.9438 best-subtree=0.9438 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg8x4 pf4 wgs0 be4
          n2801 [knob] N=1 score=0.9125 best-subtree=0.9125 knob wgs on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg8x4 pf3 wgs224 be2 si
    n141 [knob] N=13 score=0.9425 best-subtree=0.9425 knob tile on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
      n149 [knob] N=3 score=0.9088 best-subtree=0.9088 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n852 [knob] N=1 score=0.8114 best-subtree=0.8114 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x64x16 sg8x2 pf3 wgs0
        n1508 [knob] N=1 score=0.8731 best-subtree=0.8731 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
      n226 [knob] N=7 score=0.9416 best-subtree=0.9416 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
        n597 [knob] N=5 score=0.9314 best-subtree=0.9314 knob sg on m_colB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs0 be2 si
          n1063 [knob] N=3 score=0.9254 best-subtree=0.9254 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n1352 [knob] N=1 score=0.7240 best-subtree=0.7240 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 128x128x32 sg4x2 pf3 wgs0 be2
            n1850 [knob] N=1 score=0.7909 best-subtree=0.7909 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 cp1
          n1166 [knob] N=1 score=0.7922 best-subtree=0.7922 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 cp1
        n703 [knob] N=1 score=0.8594 best-subtree=0.8594 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
      n2312 [knob] N=2 score=0.9298 best-subtree=0.9298 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n2845 [knob] N=1 score=0.8886 best-subtree=0.8886 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
    n1567 [knob] N=6 score=0.9209 best-subtree=0.9209 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
      n1610 [knob] N=3 score=0.9191 best-subtree=0.9201 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n1668 [knob] N=1 score=0.9170 best-subtree=0.9170 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
        n1808 [knob] N=1 score=0.9201 best-subtree=0.9201 knob prefetch on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 128x256x16 sg4x4 pf4 wgs0
      n1622 [knob] N=2 score=0.9156 best-subtree=0.9156 knob sg on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
        n1690 [knob] N=1 score=0.9133 best-subtree=0.9133 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
  n035 [knob] N=126 score=0.9886 best-subtree=1.0136 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
    n054 [knob] N=3 score=0.7076 best-subtree=0.7076 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
      n101 [knob] N=1 score=0.6088 best-subtree=0.6088 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
      n091 [knob] N=1 score=0.4912 best-subtree=0.4912 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb3 -> 256x256x64 sg8x4 pf2 wgs0 cb3
    n056 [knob] N=1 score=0.5891 best-subtree=0.5891 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
    n106 [knob] N=61 score=1.0136 best-subtree=1.0136 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
      n120 [knob] N=14 score=0.9509 best-subtree=0.9509 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg16x4 pf3 wgs56 ca2 g1
        n161 [knob] N=1 score=0.3227 best-subtree=0.3227 knob tile_k on k_grouped: 256x256x16 sg16x4 pf3 wgs56 ca2 g128 -> 256x256x64 sg16x4 pf2 wg
        n206 [knob] N=11 score=0.8600 best-subtree=0.8661 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
          n534 [knob] N=9 score=0.8661 best-subtree=0.8661 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg8x4 pf3 wgs0 
            n751 [knob] N=4 score=0.8636 best-subtree=0.8636 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
              n1104 [knob] N=1 score=0.7720 best-subtree=0.7720 knob tile on k_grouped: 256x256x16 sg16x4 pf3 wgs56 ca2 g128 -> 128x256x16 sg8x4 pf3 wgs0 
              n1363 [knob] N=2 score=0.7946 best-subtree=0.7946 knob barrier on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be4 
                n2109 [knob] N=1 score=0.7146 best-subtree=0.7146 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 cp1 -> 256x256x64 sg8x4 pf2 wg
            n909 [knob] N=4 score=0.8613 best-subtree=0.8613 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
              n1256 [knob] N=2 score=0.8541 best-subtree=0.8541 knob wgs on k_grouped: 256x256x16 sg16x4 pf3 wgs56 ca2 g128 -> 256x256x16 sg16x4 pf3 wgs11
                n2430 [knob] N=1 score=0.6850 best-subtree=0.6850 knob tile on k_grouped: 256x256x16 sg16x4 pf3 wgs112 ca2 g128 -> 256x64x16 sg16x1 pf3 wgs0
              n1885 [knob] N=1 score=0.2150 best-subtree=0.2150 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n630 [knob] N=1 score=0.5420 best-subtree=0.5420 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
        n2024 [knob] N=1 score=0.6668 best-subtree=0.6668 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n155 [knob] N=1 score=0.8337 best-subtree=0.8337 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
      n210 [knob] N=44 score=0.9738 best-subtree=0.9738 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf3 wgs168 ca2
        n270 [knob] N=1 score=0.6257 best-subtree=0.6257 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs168 ca2 -> 64x128x16 sg1x4 pf3 wgs168 ca2
        n357 [knob] N=4 score=0.6726 best-subtree=0.6726 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
          n414 [knob] N=1 score=0.4278 best-subtree=0.4278 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs168 ca2 -> 256x256x64 sg8x4 pf2 wgs168 c
          n443 [knob] N=2 score=0.6516 best-subtree=0.6516 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
            n504 [knob] N=1 score=0.4758 best-subtree=0.4758 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb3 -> 256x256x64 sg4x8 pf2 wgs0 b
        n580 [knob] N=37 score=0.9632 best-subtree=0.9709 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 ca2 -> 256x256x16 sg8x4 pf3 wgs168 
          n613 [knob] N=21 score=0.9668 best-subtree=0.9709 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
            n672 [knob] N=1 score=0.7125 best-subtree=0.7125 knob grf on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg16x4 pf2 wgs56 be2 si
            n748 [knob] N=11 score=0.9416 best-subtree=0.9709 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
              n790 [knob] N=1 score=0.7965 best-subtree=0.7965 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 128x128x32 sg4x2 pf3 wgs0 be2
              n835 [knob] N=9 score=0.9534 best-subtree=0.9709 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be4 ca2 -> 256x256x32 sg8x4 pf3 wgs1
                n903 [knob] N=4 score=0.9709 best-subtree=0.9709 knob prefetch on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
                  n951 [knob] N=1 score=0.8450 best-subtree=0.8450 knob cache_pf on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
                  n1328 [knob] N=2 score=0.9522 best-subtree=0.9522 knob cache_b on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 
                    n2282 [knob] N=1 score=0.6489 best-subtree=0.6489 knob cache_b on k_grouped: 256x256x32 sg8x4 pf3 wgs168 be4 ca2 -> 256x256x32 sg8x4 pf3 wgs
                n916 [knob] N=4 score=0.9560 best-subtree=0.9607 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be
                  n1276 [knob] N=2 score=0.9607 best-subtree=0.9607 knob barrier on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si0 -> 256x256x32 sg4x8 pf2 wgs0 be4
                    n2483 [knob] N=1 score=0.9035 best-subtree=0.9035 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 128x256x32 sg4x4 pf3 wgs0 be2
                  n1711 [knob] N=1 score=0.9403 best-subtree=0.9403 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf1 wgs0
            n1814 [knob] N=8 score=0.9614 best-subtree=0.9614 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
              n1900 [knob] N=1 score=0.6242 best-subtree=0.6242 knob cache_b on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2 
              n1983 [knob] N=6 score=0.9081 best-subtree=0.9081 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be2 si
                n1990 [knob] N=4 score=0.8644 best-subtree=0.8644 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be4 ca2 -> 256x256x16 sg16x4 pf3 wgs168
                  n2095 [knob] N=2 score=0.8259 best-subtree=0.8351 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs168 be1 si
                    n2317 [knob] N=1 score=0.8351 best-subtree=0.8351 knob barrier on m_rowB: 256x128x32 sg8x2 pf2 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be1 
                  n2102 [knob] N=1 score=0.7829 best-subtree=0.7829 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1
                n2036 [knob] N=1 score=0.7918 best-subtree=0.7918 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1
          n619 [knob] N=1 score=0.6662 best-subtree=0.6662 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
          n990 [knob] N=14 score=0.9624 best-subtree=0.9624 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be4 ca2 -> 256x256x16 sg8x4 pf4 wg
            n1015 [knob] N=3 score=0.9046 best-subtree=0.9046 knob grf on k_grouped: 256x256x16 sg8x4 pf4 wgs168 be4 ca2 -> 256x256x16 sg16x4 pf4 wgs168
              n1263 [knob] N=1 score=0.6435 best-subtree=0.6435 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
              n2027 [knob] N=1 score=0.6227 best-subtree=0.6227 knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
            n1134 [knob] N=8 score=0.9439 best-subtree=0.9471 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
              n1178 [knob] N=1 score=0.6726 best-subtree=0.6726 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
              n1182 [knob] N=6 score=0.9471 best-subtree=0.9471 knob barrier on k_grouped: 256x256x16 sg8x4 pf4 wgs168 be4 ca2 -> 256x256x16 sg8x4 pf4 wgs
                n1317 [knob] N=3 score=0.9365 best-subtree=0.9365 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
                  n1824 [knob] N=1 score=0.9345 best-subtree=0.9345 knob cache_b on m_rowB: 256x256x32 sg4x8 pf1 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2 
                  n1934 [knob] N=1 score=0.9138 best-subtree=0.9138 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf1 wgs0 be
                n1680 [knob] N=2 score=0.8933 best-subtree=0.9431 knob sg on k_grouped: 256x256x16 sg8x4 pf4 wgs168 be2 ca2 -> 256x256x16 sg4x8 pf4 wgs168 b
                  n2470 [knob] N=1 score=0.9431 best-subtree=0.9431 knob wgs on k_grouped: 256x256x16 sg4x8 pf4 wgs168 be2 ca2 -> 256x256x16 sg4x8 pf4 wgs0 be
            n2091 [knob] N=2 score=0.8857 best-subtree=0.8857 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
              n2167 [knob] N=1 score=0.7322 best-subtree=0.7322 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg8x8 pf3 wgs56 be2
        n2210 [knob] N=1 score=0.7175 best-subtree=0.7175 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs168 ca2 -> 256x256x16 sg8x4 pf3 wgs168
      n1761 [knob] N=1 score=0.7461 best-subtree=0.7461 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg4x2 pf3 wgs0 be2 si
    n216 [knob] N=36 score=1.0026 best-subtree=1.0049 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
      n264 [knob] N=1 score=0.7069 best-subtree=0.7069 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
      n343 [knob] N=21 score=0.9981 best-subtree=1.0049 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
        n354 [knob] N=6 score=0.9876 best-subtree=0.9876 knob sg on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 si
          n576 [knob] N=2 score=0.9677 best-subtree=0.9677 knob prefetch on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
            n1268 [knob] N=1 score=0.9652 best-subtree=0.9652 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb1
          n755 [knob] N=3 score=0.9825 best-subtree=0.9825 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be
            n986 [knob] N=1 score=0.9500 best-subtree=0.9500 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
            n2098 [knob] N=1 score=0.9636 best-subtree=0.9636 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
        n362 [knob] N=11 score=0.9866 best-subtree=1.0049 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
          n636 [knob] N=7 score=0.9681 best-subtree=1.0049 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 be2
            n1399v1 [llm] N=2 score=0.9797 best-subtree=0.9900 For the M-grouped kinds (fwd and dX), the mainloop in gemm_tile is unrolled by the barrier
              n2241 [knob] N=1 score=0.9900 best-subtree=0.9900 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
            n1399v2 [llm] N=3 score=1.0028 best-subtree=1.0049 The K-grouped (grad_weight) kernel now gets the same device-side wave-tail split the M-gro
              n1911 [knob] N=1 score=1.0049 best-subtree=1.0049 knob prefetch on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2
              n2371 [knob] N=1 score=1.0039 best-subtree=1.0039 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n1399v3 [llm] N=1 score=0.5057 best-subtree=0.5057 New opt-in Cfg::kPipeline gives a register double-buffered M-grouped mainloop: the A/B loa
          n914 [knob] N=3 score=0.9701 best-subtree=0.9701 knob prefetch on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
            n1137 [knob] N=1 score=0.9293 best-subtree=0.9293 knob tile on m_rowB: 256x256x32 sg4x8 pf1 wgs0 be2 si -> 128x256x32 sg4x4 pf1 wgs0 be2 si
            n1972 [knob] N=1 score=0.9644 best-subtree=0.9644 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 be2
        n1747 [knob] N=3 score=0.9506 best-subtree=0.9506 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 128x256x32 sg4x4 pf3 wgs0 be1 si
          n1807 [knob] N=1 score=0.9111 best-subtree=0.9111 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
          n1956 [knob] N=1 score=0.5163 best-subtree=0.5163 knob tile_k on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
      n364 [knob] N=13 score=0.9925 best-subtree=0.9925 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n374 [knob] N=10 score=0.9427 best-subtree=0.9427 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
          n616 [knob] N=6 score=0.9163 best-subtree=0.9186 knob wgs on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs168 be2 si
            n863 [knob] N=4 score=0.9186 best-subtree=0.9186 knob prefetch on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf2 wgs5
              n1320 [knob] N=2 score=0.8828 best-subtree=0.8828 knob prefetch on k_grouped: 256x256x16 sg16x4 pf2 wgs56 g128 -> 256x256x16 sg16x4 pf1 wgs5
                n2478 [knob] N=1 score=0.8789 best-subtree=0.8789 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg4x8 pf3 wgs0 be2 si0
              n1802 [knob] N=1 score=0.8618 best-subtree=0.8618 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs168 be2 si -> 256x128x32 sg8x2 pf2 wgs168 be2
            n1043 [knob] N=1 score=0.8273 best-subtree=0.8273 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 128x256x32 sg4x4 pf3 wgs0 be2 si
          n710 [knob] N=3 score=0.8890 best-subtree=0.8890 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be2 si
            n1207 [knob] N=1 score=0.8830 best-subtree=0.8830 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg4x8 pf3 wgs0 be2 si0
            n1858 [knob] N=1 score=0.3869 best-subtree=0.3869 knob cache_a on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs56
        n448 [knob] N=1 score=0.5119 best-subtree=0.5119 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be2
        n2155 [knob] N=1 score=0.5526 best-subtree=0.5526 knob tile_k on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
    n2489 [knob] N=24 score=1.0017 best-subtree=1.0017 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n2508 [knob] N=9 score=0.9642 best-subtree=0.9642 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs112 be
        n2517 [knob] N=3 score=0.9411 best-subtree=0.9411 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be4
          n2593 [knob] N=1 score=0.6736 best-subtree=0.6736 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si cb1 -> 256x256x64 sg8x4 pf2 wgs1
          n2647 [knob] N=1 score=0.8391 best-subtree=0.8391 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 128x128x16 sg4x4 pf3 wgs0 be4
        n2523 [knob] N=5 score=0.9524 best-subtree=0.9524 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si cb1 -> 256x256x32 sg8x4 pf3 w
          n2583 [knob] N=1 score=0.6907 best-subtree=0.6907 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
          n2643 [knob] N=3 score=0.8110 best-subtree=0.8277 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x128x16 sg2x2 pf3 wgs0
            n2679 [knob] N=1 score=0.8151 best-subtree=0.8151 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2
            n2686 [knob] N=1 score=0.8277 best-subtree=0.8277 knob tile on k_grouped: 64x128x16 sg2x2 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
      n2513 [knob] N=1 score=0.6628 best-subtree=0.6628 knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
      n2695 [knob] N=13 score=1.0011 best-subtree=1.0011 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
        n2714 [knob] N=11 score=0.8051 best-subtree=0.9996 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
          n2775 [knob] N=1 score=0.6603 best-subtree=0.6603 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x64x16 sg16x2 pf3 wgs0 be2
          n2810 [knob] N=9 score=0.7548 best-subtree=0.9996 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca3 cb1 -> 256x256x32 sg8x4 pf3 wgs11
            n2815 [knob] N=7 score=0.5904 best-subtree=0.9996 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si ca3 cb1 -> 256x256x64 sg8x4 pf2 
              n2869 [knob] N=4 score=0.6000 best-subtree=0.9996 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be3
                n2898v1 [llm] N=1 score=0.9941 best-subtree=0.9941 The grad_weight kernel (KGroupedKernel) now gets the device-side wave-tail split that the 
                n2898v2 [llm] N=1 score=0.9996 best-subtree=0.9996 The wave-tail sub-tiles in MGroupedKernel now pick their own sub-group grid, shifting sub-
                n2898v3 [llm] N=1 score=0.9818 best-subtree=0.9818 A new one-pass `Scheduler::locate_prologue` reads `offs` once and returns the total tile c
              n2879 [knob] N=2 score=0.6052 best-subtree=0.6052 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
                n2888 [knob] N=1 score=0.5709 best-subtree=0.5709 knob sg on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 si
            n2865 [knob] N=1 score=0.5653 best-subtree=0.5653 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
        n2769 [knob] N=1 score=0.6736 best-subtree=0.6736 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x64 sg8x4 pf2 wgs0 b
  n028 [knob] N=14 score=0.9105 best-subtree=0.9198 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
    n055 [knob] N=6 score=0.9058 best-subtree=0.9198 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs224
      n125 [knob] N=1 score=0.7259 best-subtree=0.7259 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x64 sg8x4 pf2 wgs0 b
      n1294 [knob] N=4 score=0.9198 best-subtree=0.9198 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg8x4 pf3 wgs0 
        n1303 [knob] N=1 score=0.5269 best-subtree=0.5269 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cp1 -> 256x256x32 sg8x4 pf3 wgs0 
        n1582 [knob] N=2 score=0.7608 best-subtree=0.7608 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs224 -> 256x64x16 sg8x1 pf3 wgs0
          n2908 [knob] N=1 score=0.5508 best-subtree=0.5508 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cp1 -> 64x128x32 sg4x2 pf3 wgs0 be1 
    n066 [knob] N=3 score=0.8909 best-subtree=0.8909 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
      n193 [knob] N=1 score=0.8239 best-subtree=0.8239 knob grf on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg16x4 pf1 wgs56 g128
      n2196 [knob] N=1 score=0.6366 best-subtree=0.6366 knob tile_k on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x64 sg8x4 pf1 wgs0
    n221 [knob] N=4 score=0.9058 best-subtree=0.9077 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n1044 [knob] N=1 score=0.8413 best-subtree=0.8413 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
      n1298 [knob] N=2 score=0.9077 best-subtree=0.9077 knob skip_idle on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be
        n1841 [knob] N=1 score=0.3767 best-subtree=0.3767 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca4
  n010 [knob] N=1 score=0.7036 best-subtree=0.7036 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
  n030 [knob] N=28 score=0.9405 best-subtree=0.9405 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
    n057 [knob] N=1 score=0.8129 best-subtree=0.8129 knob tile on m_rowB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
    n092 [knob] N=20 score=0.9246 best-subtree=0.9274 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
      n136 [knob] N=14 score=0.9274 best-subtree=0.9274 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs0 be
        n260 [knob] N=1 score=0.5540 best-subtree=0.5540 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
        n267 [knob] N=9 score=0.6504 best-subtree=0.8044 knob grf on m_rowB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs112 be2 s
          n701 [knob] N=7 score=0.6473 best-subtree=0.8044 knob skip_idle on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs0 b
            n869 [knob] N=1 score=0.6395 best-subtree=0.6395 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
            n993 [knob] N=5 score=0.8044 best-subtree=0.8044 knob sg on m_rowB: 256x128x32 sg16x2 pf3 wgs112 be2 si g128 -> 256x128x32 sg8x4 pf3 wgs112
              n1125 [knob] N=1 score=0.6202 best-subtree=0.6202 knob cache_a on m_rowB: 256x128x32 sg8x4 pf3 wgs112 be2 si g128 -> 256x128x32 sg8x4 pf3 wg
              n1243 [knob] N=3 score=0.7811 best-subtree=0.7811 knob prefetch on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
                n1756 [knob] N=1 score=0.6880 best-subtree=0.6880 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x128x16 sg2x2 pf3 wgs0
                n1966 [knob] N=1 score=0.7495 best-subtree=0.7495 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
          n819 [knob] N=1 score=0.6243 best-subtree=0.6243 knob cache_a on m_rowB: 256x128x32 sg16x2 pf3 wgs112 be2 si g128 -> 256x128x32 sg16x2 pf3 
        n2171 [knob] N=3 score=0.8962 best-subtree=0.8962 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
          n2773 [knob] N=1 score=0.8069 best-subtree=0.8069 knob tile on m_rowB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
          n2953 [knob] N=1 score=0.8926 best-subtree=0.8926 knob sg on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si0 -> 256x256x32 sg4x8 pf4 wgs0 be2 si0
      n160 [knob] N=1 score=0.7215 best-subtree=0.7215 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x64x32 sg8x1 pf3 wgs0 be2 si0
      n1396 [knob] N=4 score=0.8807 best-subtree=0.8940 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x128x32 sg8x2 pf3 wgs0 be2 si
        n1454 [knob] N=1 score=0.8059 best-subtree=0.8059 knob cache_pf on m_colB: 256x128x32 sg8x2 pf3 wgs0 be2 si0 -> 256x128x32 sg8x2 pf3 wgs0 be
        n1641 [knob] N=2 score=0.8940 best-subtree=0.8940 knob prefetch on m_rowB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be2
          n1856 [knob] N=1 score=0.8917 best-subtree=0.8917 knob barrier on m_rowB: 256x128x32 sg8x2 pf2 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be3 
    n222 [knob] N=6 score=0.8961 best-subtree=0.8961 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
      n229 [knob] N=1 score=0.3714 best-subtree=0.3714 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n381 [knob] N=4 score=0.7222 best-subtree=0.7222 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x4 pf3 wgs0 be2 si
        n1068 [knob] N=2 score=0.7181 best-subtree=0.7181 knob tile on m_rowB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
          n2363 [knob] N=1 score=0.6342 best-subtree=0.6342 knob sg on m_colB: 64x128x32 sg2x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
        n1528 [knob] N=1 score=0.5906 best-subtree=0.5906 knob cache_pf on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0 cp1
  n018 [knob] N=1 score=0.7660 best-subtree=0.7660 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
  n032 [knob] N=121 score=0.9688 best-subtree=0.9784 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
    n059 [knob] N=29 score=0.9706 best-subtree=0.9706 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
      n073 [knob] N=1 score=0.7120 best-subtree=0.7120 knob grf on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg16x4 pf1 wgs56 be2 si
      n204 [knob] N=26 score=0.9193 best-subtree=0.9243 knob tile on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 512x128x32 sg16x2 pf1 wgs0 be2 si
        n286 [knob] N=23 score=0.9195 best-subtree=0.9243 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf2 wgs0 be2
          n500 [knob] N=8 score=0.9008 best-subtree=0.9091 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 512x128x16 sg16x2 pf2 wgs0 be2
            n812 [knob] N=5 score=0.9091 best-subtree=0.9091 knob barrier on k_grouped: 512x128x16 sg16x2 pf2 wgs0 be2 -> 512x128x16 sg16x2 pf2 wgs0 be
              n980 [knob] N=1 score=0.8362 best-subtree=0.8362 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
              n1175 [knob] N=3 score=0.9034 best-subtree=0.9034 knob barrier on k_grouped: 512x128x16 sg16x2 pf2 wgs0 be1 -> 512x128x16 sg16x2 pf2 wgs0 be
                n1289 [knob] N=1 score=0.6555 best-subtree=0.6555 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
                n1672 [knob] N=1 score=0.8947 best-subtree=0.8947 knob barrier on m_colB: 512x128x32 sg16x2 pf1 wgs0 be2 si -> 512x128x32 sg16x2 pf1 wgs0 be
            n870 [knob] N=2 score=0.8590 best-subtree=0.8590 knob tile on m_colB: 512x128x32 sg16x2 pf1 wgs0 be2 si -> 128x128x32 sg4x4 pf1 wgs0 be2 si
              n1546 [knob] N=1 score=0.3632 best-subtree=0.3632 knob cache_b on m_colB: 128x128x32 sg4x4 pf1 wgs0 be2 si -> 128x128x32 sg4x4 pf1 wgs0 be2 
          n772 [knob] N=2 score=0.8599 best-subtree=0.8599 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x16 sg8x4 pf1 wgs0 be2
            n1069 [knob] N=1 score=0.8563 best-subtree=0.8563 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 be2 -> 256x128x16 sg4x4 pf1 wgs0 be2
          n1778 [knob] N=12 score=0.9168 best-subtree=0.9243 knob cache_b on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x16 sg8x4 pf2 wgs0 be2 
            n1899 [knob] N=2 score=0.8793 best-subtree=0.8793 knob sg on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 cb1 -> 256x256x16 sg4x8 pf2 wgs0 be2 c
              n2406 [knob] N=1 score=0.6180 best-subtree=0.6180 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
            n1996 [knob] N=8 score=0.9243 best-subtree=0.9243 knob sg on m_colB: 512x128x32 sg16x2 pf1 wgs0 be2 si -> 512x128x32 sg8x4 pf1 wgs0 be2 si
              n2141 [knob] N=1 score=0.8376 best-subtree=0.8376 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 cb1 -> 256x64x16 sg8x1 pf2 wgs0 be2 
              n2200 [knob] N=6 score=0.9004 best-subtree=0.9126 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs168 be2 si
                n2259 [knob] N=1 score=0.6482 best-subtree=0.6482 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 cb1 -> 256x256x16 sg8x4 pf2 wgs0 
                n2553 [knob] N=4 score=0.9073 best-subtree=0.9126 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs168 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 
                  n2663 [knob] N=1 score=0.7170 best-subtree=0.7170 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x64x32 sg16x2 pf3 wgs224 be2
                  n2725 [knob] N=2 score=0.9126 best-subtree=0.9126 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 s
                    n2840 [knob] N=1 score=0.6561 best-subtree=0.6561 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg16x4 pf3 wgs224 be2
            n2951 [knob] N=1 score=0.9119 best-subtree=0.9119 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 cb1 -> 256x256x16 sg8x4 pf2 wgs0 
        n359 [knob] N=1 score=0.7858 best-subtree=0.7858 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2
        n1462 [knob] N=1 score=0.5917 best-subtree=0.5917 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x64 sg8x4 pf2 wgs0 be2
      n582 [knob] N=1 score=0.3748 best-subtree=0.3748 knob cache_b on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2 
    n062 [knob] N=44 score=0.9661 best-subtree=0.9781 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
      n117 [knob] N=29 score=0.9741 best-subtree=0.9781 knob sg on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 si
        n250 [knob] N=9 score=0.9421 best-subtree=0.9421 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
          n694 [knob] N=7 score=0.8875 best-subtree=0.8937 knob sg on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 128x256x16 sg8x4 pf3 wgs0
            n867 [knob] N=1 score=0.8387 best-subtree=0.8387 knob wgs on k_grouped: 128x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg8x4 pf3 wgs112
            n912 [knob] N=5 score=0.8928 best-subtree=0.8937 knob cache_b on k_grouped: 128x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg8x4 pf3 wgs0 cb1
              n1114 [knob] N=2 score=0.8937 best-subtree=0.8937 knob grf on k_grouped: 128x256x16 sg8x4 pf3 wgs0 cb1 -> 128x256x16 sg8x4 pf3 wgs112 cb1 g1
                n1347 [knob] N=1 score=0.7621 best-subtree=0.7621 knob tile on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 64x128x32 sg2x2 pf1 wgs0 be2 si
              n1201 [knob] N=2 score=0.8852 best-subtree=0.8852 knob barrier on k_grouped: 128x256x16 sg8x4 pf3 wgs0 cb1 -> 128x256x16 sg8x4 pf3 wgs0 be2 
                n1451 [knob] N=1 score=0.3687 best-subtree=0.3687 knob cache_b on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2 
          n776 [knob] N=1 score=0.8179 best-subtree=0.8179 knob tile on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x64x32 sg8x1 pf1 wgs0 be2 si
        n387 [knob] N=1 score=0.8406 best-subtree=0.8406 knob tile on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 128x128x32 sg8x2 pf4 wgs0 be2 si
        n1583 [knob] N=18 score=0.9777 best-subtree=0.9781 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb2
          n1589 [knob] N=1 score=0.6845 best-subtree=0.6845 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 ca3 
          n1618 [knob] N=9 score=0.9741 best-subtree=0.9781 knob prefetch on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
            n1623 [knob] N=6 score=0.9702 best-subtree=0.9781 knob barrier on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be3 
              n1809 [knob] N=1 score=0.8247 best-subtree=0.8247 knob tile on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 64x128x32 sg2x2 pf1 wgs0 be2 si
              n1857 [knob] N=4 score=0.9781 best-subtree=0.9781 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 ca2 
                n1924 [knob] N=2 score=0.9731 best-subtree=0.9731 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
                  n2174 [knob] N=1 score=0.9730 best-subtree=0.9730 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca2 cb2 -> 256x256x16 sg8x4 pf3 w
                n2050 [knob] N=1 score=0.7849 best-subtree=0.7849 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 cb2 -> 256x64x16 sg16x2 pf3 wgs0 ca2
            n1722 [knob] N=2 score=0.9264 best-subtree=0.9264 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg16x4 pf3 wgs56 cb2 g1
              n1959 [knob] N=1 score=0.3217 best-subtree=0.3217 knob tile_k on k_grouped: 256x256x16 sg16x4 pf3 wgs56 cb2 g128 -> 256x256x64 sg16x4 pf2 wg
          n2204 [knob] N=7 score=0.9706 best-subtree=0.9706 knob barrier on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be1 
            n2249 [knob] N=1 score=0.6429 best-subtree=0.6429 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x64 sg8x4 pf2 wgs0 cb2
            n2335 [knob] N=5 score=0.9448 best-subtree=0.9492 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x128x16 sg8x2 pf3 wgs0 cb2
              n2412 [knob] N=1 score=0.9070 best-subtree=0.9070 knob grf on k_grouped: 256x128x16 sg8x2 pf3 wgs0 cb2 -> 256x128x16 sg16x2 pf3 wgs112 cb2 g
              n2491 [knob] N=3 score=0.9492 best-subtree=0.9492 knob barrier on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be3 
                n2561 [knob] N=1 score=0.9455 best-subtree=0.9455 knob cache_b on k_grouped: 256x128x16 sg8x2 pf3 wgs0 cb2 -> 256x128x16 sg8x2 pf3 wgs0
                n2713 [knob] N=1 score=0.9430 best-subtree=0.9430 knob barrier on m_colB: 256x256x32 sg8x4 pf1 wgs0 be3 si -> 256x256x32 sg8x4 pf1 wgs0 be4 
      n183 [knob] N=8 score=0.9455 best-subtree=0.9455 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs168
        n325 [knob] N=4 score=0.9413 best-subtree=0.9413 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 cb1
          n1036 [knob] N=1 score=0.5491 best-subtree=0.5491 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs168 cb1 -> 256x256x64 sg8x4 pf2 wgs168 c
          n1759 [knob] N=2 score=0.6891 best-subtree=0.6891 knob grf on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg16x4 pf1 wgs56 be2 si
            n2588 [knob] N=1 score=0.6461 best-subtree=0.6461 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs168 cb1 -> 256x256x16 sg8x4 pf3 wgs168
        n854 [knob] N=3 score=0.9370 best-subtree=0.9370 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 be2
          n1474 [knob] N=1 score=0.9026 best-subtree=0.9026 knob prefetch on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
          n2187 [knob] N=1 score=0.9116 best-subtree=0.9116 knob wgs on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs224 be2 si
      n543 [knob] N=1 score=0.6813 best-subtree=0.6813 knob cache_b on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2 
      n2721 [knob] N=5 score=0.9384 best-subtree=0.9384 knob wgs on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs168 be2 si
        n2790 [knob] N=1 score=0.8740 best-subtree=0.8740 knob tile on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 128x256x32 sg4x8 pf1 wgs0 be2 si
        n2848 [knob] N=3 score=0.8987 best-subtree=0.9233 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
          n2912 [knob] N=1 score=0.9194 best-subtree=0.9194 knob cache_a on m_rowB: 256x256x32 sg8x4 pf4 wgs168 be2 si -> 256x256x32 sg8x4 pf4 wgs168 
          n2986 [knob] N=1 score=0.9233 best-subtree=0.9233 knob tile_k on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x32 sg16x2 pf3 wgs0
    n138 [knob] N=45 score=0.9784 best-subtree=0.9784 knob cache_b on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2 
      n190 [knob] N=6 score=0.8069 best-subtree=0.9237 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
        n231 [knob] N=4 score=0.7836 best-subtree=0.9237 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
          n384 [knob] N=2 score=0.9237 best-subtree=0.9237 knob tile on m_rowB: 256x64x32 sg8x1 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
            n2991 [knob] N=1 score=0.7851 best-subtree=0.7851 knob grf on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x32 sg16x4 pf3 wgs56 be2 s
          n2181 [knob] N=1 score=0.7513 best-subtree=0.7513 knob wgs on m_rowB: 256x64x32 sg8x1 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs168 be2 si
        n289 [knob] N=1 score=0.7282 best-subtree=0.7282 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x128x16 sg8x4 pf3 wgs0
      n198 [knob] N=1 score=0.5023 best-subtree=0.5023 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n490 [knob] N=36 score=0.9510 best-subtree=0.9722 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
        n548 [knob] N=17 score=0.9425 best-subtree=0.9722 knob barrier on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf1 wgs0 
          n804 [knob] N=9 score=0.9548 best-subtree=0.9722 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n1107 [knob] N=5 score=0.9722 best-subtree=0.9722 knob prefetch on m_colB: 256x256x32 sg8x4 pf1 wgs0 be3 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
              n1293 [knob] N=2 score=0.9293 best-subtree=0.9293 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si cb2 -> 256x128x32 sg8x2 pf2 wgs0 be3
                n2730 [knob] N=1 score=0.9171 best-subtree=0.9171 knob barrier on m_colB: 256x128x32 sg8x2 pf2 wgs0 be3 si cb2 -> 256x128x32 sg8x2 pf2 wgs0 
              n1661 [knob] N=2 score=0.9370 best-subtree=0.9370 knob wgs on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si cb2 -> 256x256x32 sg8x4 pf2 wgs168 be
                n1769 [knob] N=1 score=0.9200 best-subtree=0.9200 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
            n1142 [knob] N=3 score=0.9473 best-subtree=0.9473 knob sg on m_colB: 256x256x32 sg8x4 pf1 wgs0 be3 si cb2 -> 256x256x32 sg4x8 pf1 wgs0 be3 s
              n1467 [knob] N=1 score=0.9148 best-subtree=0.9148 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
              n2003 [knob] N=1 score=0.7477 best-subtree=0.7477 knob grf on m_colB: 256x256x32 sg4x8 pf1 wgs0 be3 si cb2 -> 256x256x32 sg16x4 pf1 wgs56 be
          n907 [knob] N=2 score=0.8938 best-subtree=0.9029 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 128x256x16 sg2x8 pf3 wgs0
            n1916 [knob] N=1 score=0.9029 best-subtree=0.9029 knob barrier on m_colB: 256x256x32 sg8x4 pf1 wgs0 be3 si cb2 -> 256x256x32 sg8x4 pf1 wgs0 
          n2195 [knob] N=5 score=0.9335 best-subtree=0.9629 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
            n2369 [knob] N=1 score=0.8837 best-subtree=0.8837 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 128x256x32 sg4x8 pf3 wgs0 be4 si
            n2546 [knob] N=3 score=0.9492 best-subtree=0.9629 knob prefetch on m_colB: 256x256x32 sg8x4 pf1 wgs0 be3 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
              n2567 [knob] N=1 score=0.9492 best-subtree=0.9492 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 be3
              n2857 [knob] N=1 score=0.9629 best-subtree=0.9629 knob prefetch on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si cb2 -> 256x256x32 sg8x4 pf4 wgs0
        n645 [knob] N=16 score=0.9703 best-subtree=0.9703 knob prefetch on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0
          n735 [knob] N=13 score=0.9187 best-subtree=0.9256 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x8 pf3 wgs0 be2 si
            n946 [knob] N=4 score=0.9096 best-subtree=0.9096 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
              n1539 [knob] N=2 score=0.9026 best-subtree=0.9026 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
                n2455 [knob] N=1 score=0.7420 best-subtree=0.7420 knob cache_b on k_grouped: 512x128x16 sg8x4 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0 cb3
              n1953 [knob] N=1 score=0.8086 best-subtree=0.8086 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 64x128x16 sg2x2 pf3 wgs0
            n988 [knob] N=6 score=0.9256 best-subtree=0.9256 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
              n1393 [knob] N=4 score=0.8781 best-subtree=0.8852 knob sg on m_rowB: 128x256x32 sg4x8 pf3 wgs0 be2 si -> 128x256x32 sg8x4 pf3 wgs0 be2 si
                n1821 [knob] N=1 score=0.7645 best-subtree=0.7645 knob tile on m_rowB: 128x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg4x8 pf3 wgs0 be2 si
                n2092 [knob] N=2 score=0.8852 best-subtree=0.8852 knob cache_b on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0 
                  n2617 [knob] N=1 score=0.6981 best-subtree=0.6981 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb1 -> 64x128x32 sg2x2 pf2 wgs0 be2 
              n1753 [knob] N=1 score=0.7418 best-subtree=0.7418 knob tile on m_rowB: 128x256x32 sg4x8 pf3 wgs0 be2 si -> 64x128x32 sg4x2 pf3 wgs0 be2 si
            n2833 [knob] N=2 score=0.8856 best-subtree=0.8856 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs112 be
              n2917 [knob] N=1 score=0.5582 best-subtree=0.5582 knob tile_k on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x64 sg16x2 pf2 wgs0
          n860 [knob] N=1 score=0.4882 best-subtree=0.4882 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n2301 [knob] N=1 score=0.8150 best-subtree=0.8150 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 64x128x16 sg2x4 pf3 wgs0
        n1238 [knob] N=2 score=0.8659 best-subtree=0.8659 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs0 be2 si
          n2233 [knob] N=1 score=0.8397 best-subtree=0.8397 knob prefetch on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf1 wgs0
      n2717 [knob] N=1 score=0.8352 best-subtree=0.8352 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
    n281 [knob] N=1 score=0.6947 best-subtree=0.6947 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
    n2577 [knob] N=1 score=0.3720 best-subtree=0.3720 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb4
  n004 [knob] N=123 score=0.9748 best-subtree=0.9903 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
    n061 [knob] N=19 score=0.9628 best-subtree=0.9680 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf1 wgs0 be4
      n111 [knob] N=9 score=0.9680 best-subtree=0.9680 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n169 [knob] N=6 score=0.9413 best-subtree=0.9413 knob prefetch on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
          n746 [knob] N=1 score=0.6697 best-subtree=0.6697 knob cache_b on m_colB: 256x256x32 sg8x4 pf1 wgs0 be4 si -> 256x256x32 sg8x4 pf1 wgs0 be4 
          n1310 [knob] N=4 score=0.8858 best-subtree=0.9021 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
            n1532 [knob] N=1 score=0.6642 best-subtree=0.6642 knob grf on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg16x4 pf1 wgs56 be2 si
            n1957 [knob] N=2 score=0.8878 best-subtree=0.9021 knob wgs on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs224 g1
              n2429 [knob] N=1 score=0.9021 best-subtree=0.9021 knob prefetch on m_colB: 256x256x32 sg8x4 pf1 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4
        n545 [knob] N=2 score=0.8780 best-subtree=0.8780 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
          n2074 [knob] N=1 score=0.8458 best-subtree=0.8458 knob tile on m_colB: 256x256x32 sg8x4 pf1 wgs0 be4 si -> 128x256x32 sg4x4 pf1 wgs0 be4 si
      n109 [knob] N=7 score=0.9433 best-subtree=0.9632 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n188 [knob] N=2 score=0.9399 best-subtree=0.9399 knob wgs on m_colB: 256x256x32 sg8x4 pf1 wgs0 be4 si -> 256x256x32 sg8x4 pf1 wgs224 be4 si
          n1421 [knob] N=1 score=0.9332 best-subtree=0.9332 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
        n918 [knob] N=4 score=0.9632 best-subtree=0.9632 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n1039 [knob] N=1 score=0.4932 best-subtree=0.4932 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
          n1721 [knob] N=2 score=0.7984 best-subtree=0.7984 knob cache_a on m_colB: 256x256x32 sg8x4 pf1 wgs0 be4 si -> 256x256x32 sg8x4 pf1 wgs0 be4 
            n2226 [knob] N=1 score=0.5813 best-subtree=0.5813 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si cb1 -> 256x256x32 sg16x4 pf3 wgs56 be
      n196 [knob] N=2 score=0.9054 best-subtree=0.9054 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
        n1220 [knob] N=1 score=0.4659 best-subtree=0.4659 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n060 [knob] N=2 score=0.8717 best-subtree=0.8717 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4
      n674 [knob] N=1 score=0.7590 best-subtree=0.7590 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si cp1 -> 256x256x64 sg8x4 pf2 wgs0 b
    n130 [knob] N=63 score=0.9903 best-subtree=0.9903 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb2
      n156 [knob] N=1 score=0.6466 best-subtree=0.6466 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x64 sg8x4 pf2 wgs0 cb2
      n175 [knob] N=49 score=0.9830 best-subtree=0.9901 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 be3 
        n218 [knob] N=17 score=0.9793 best-subtree=0.9895 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
          n350 [knob] N=7 score=0.9807 best-subtree=0.9885 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca1 cb2 -> 256x256x16 sg8x4 pf3 w
            n787 [knob] N=3 score=0.9885 best-subtree=0.9885 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 ca1 cb2 -> 256x256x16 sg8x4 pf2 
              n1097 [knob] N=1 score=0.9710 best-subtree=0.9710 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be
              n1425 [knob] N=1 score=0.8038 best-subtree=0.8038 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
            n833 [knob] N=3 score=0.9804 best-subtree=0.9884 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 ca1 cb2 -> 256x256x16 sg8x4 pf4 
              n1232 [knob] N=1 score=0.9545 best-subtree=0.9545 knob prefetch on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be1 ca1 cb2 -> 256x256x16 sg8x4 pf1 
              n1578 [knob] N=1 score=0.9884 best-subtree=0.9884 knob tile_k on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be1 ca1 cb2 -> 256x256x32 sg8x4 pf4 wg
          n453 [knob] N=8 score=0.9846 best-subtree=0.9895 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n620 [knob] N=5 score=0.9824 best-subtree=0.9895 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n1133 [knob] N=3 score=0.9895 best-subtree=0.9895 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca1 cb2 -> 256x256x16 sg8x4 pf4 
                n1331 [knob] N=1 score=0.9465 best-subtree=0.9465 knob wgs on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs112 be2 si
                n1434 [knob] N=1 score=0.9615 best-subtree=0.9615 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
              n1187 [knob] N=1 score=0.8473 best-subtree=0.8473 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca1 cb2 -> 256x256x16 sg8x4 pf3 
            n961 [knob] N=2 score=0.9236 best-subtree=0.9236 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg2x8 pf3 wgs0 be2 si
              n1986 [knob] N=1 score=0.5076 best-subtree=0.5076 knob tile_k on m_rowB: 128x256x32 sg2x8 pf3 wgs0 be2 si -> 128x256x64 sg2x8 pf2 wgs0 be2 s
          n1319 [knob] N=1 score=0.8392 best-subtree=0.8392 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca1 cb2 -> 256x256x16 sg8x4 pf3 
        n304 [knob] N=6 score=0.9566 best-subtree=0.9566 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs224 be4 si
          n405 [knob] N=4 score=0.9461 best-subtree=0.9541 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
            n1034 [knob] N=2 score=0.9541 best-subtree=0.9541 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n1484 [knob] N=1 score=0.7895 best-subtree=0.7895 knob cache_a on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
            n1282 [knob] N=1 score=0.8864 best-subtree=0.8864 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb1 -> 256x256x16 sg4x8 pf3 wgs0 be3 c
          n634 [knob] N=1 score=0.5952 best-subtree=0.5952 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb2 -> 256x256x64 sg8x4 pf2 wgs0 b
        n463 [knob] N=15 score=0.9855 best-subtree=0.9855 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
          n491 [knob] N=6 score=0.9592 best-subtree=0.9783 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
            n510 [knob] N=2 score=0.9552 best-subtree=0.9552 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be
              n1227 [knob] N=1 score=0.9145 best-subtree=0.9145 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si0 -> 256x256x32 sg8x4 pf3 wgs168 be4 s
            n881 [knob] N=3 score=0.9643 best-subtree=0.9783 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 cb2 -> 256x256x16 sg8x4 pf2 wgs0
              n1000 [knob] N=1 score=0.9599 best-subtree=0.9599 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be1 cb2 -> 256x256x16 sg8x4 pf2 wgs0 
              n1323 [knob] N=1 score=0.9783 best-subtree=0.9783 knob sg on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2 si
          n506 [knob] N=4 score=0.9477 best-subtree=0.9477 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 512x128x32 sg16x2 pf3 wgs0 be4 si
            n716 [knob] N=2 score=0.9446 best-subtree=0.9446 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
              n1266 [knob] N=1 score=0.8697 best-subtree=0.8697 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
            n1102 [knob] N=1 score=0.3724 best-subtree=0.3724 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
          n1382 [knob] N=4 score=0.9830 best-subtree=0.9830 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
            n1439 [knob] N=1 score=0.9494 best-subtree=0.9494 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 ca2 cb2 -> 256x256x16 sg4x8 pf3 wgs0 b
            n1975 [knob] N=2 score=0.9805 best-subtree=0.9805 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be
              n2065 [knob] N=1 score=0.9674 best-subtree=0.9674 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
        n2125 [knob] N=10 score=0.9856 best-subtree=0.9901 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2169 [knob] N=4 score=0.9839 best-subtree=0.9839 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf2 wgs0 be4
            n2220 [knob] N=1 score=0.9664 best-subtree=0.9664 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
            n2270 [knob] N=2 score=0.9777 best-subtree=0.9777 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
              n2422 [knob] N=1 score=0.6063 best-subtree=0.6063 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb2 -> 256x256x64 sg8x4 pf2 wgs0 b
          n2177 [knob] N=5 score=0.9901 best-subtree=0.9901 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb2 -> 256x256x32 sg8x4 pf3 wgs0 b
            n2213 [knob] N=2 score=0.9604 best-subtree=0.9604 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be3 cb2 -> 256x256x32 sg8x4 pf3 wgs168 be
              n2436 [knob] N=1 score=0.6702 best-subtree=0.6702 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
            n2263 [knob] N=2 score=0.9658 best-subtree=0.9658 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf1 wgs0 be4
              n2323 [knob] N=1 score=0.5439 best-subtree=0.5439 knob cache_a on m_colB: 256x256x32 sg8x4 pf1 wgs0 be4 si -> 256x256x32 sg8x4 pf1 wgs0 be4 
      n316 [knob] N=1 score=0.7763 best-subtree=0.7763 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 cb2
      n1609 [knob] N=11 score=0.9548 best-subtree=0.9577 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 128x256x16 sg4x4 pf3 wgs0 cb2
        n1642 [knob] N=1 score=0.6862 best-subtree=0.6862 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 64x128x32 sg2x2 pf3 wgs0 be4 si
        n1646 [knob] N=9 score=0.9560 best-subtree=0.9577 knob cache_b on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb2 -> 128x256x16 sg4x4 pf3 wgs0 cb1
          n1774 [knob] N=4 score=0.9412 best-subtree=0.9577 knob barrier on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb1 -> 128x256x16 sg4x4 pf3 wgs0 be3 
            n1878 [knob] N=1 score=0.9460 best-subtree=0.9460 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf2 wgs0 be4
            n1970 [knob] N=2 score=0.9577 best-subtree=0.9577 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
              n2034 [knob] N=1 score=0.8202 best-subtree=0.8202 knob tile on k_grouped: 128x256x16 sg4x4 pf3 wgs0 be3 cb1 -> 64x128x16 sg2x2 pf3 wgs0 be3 
          n1810 [knob] N=4 score=0.9487 best-subtree=0.9487 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
            n1867 [knob] N=2 score=0.9051 best-subtree=0.9051 knob grf on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb1 -> 128x256x16 sg8x4 pf3 wgs112 cb1 g1
              n2376 [knob] N=1 score=0.7646 best-subtree=0.7646 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg4x4 pf3 wgs0 be2 si
            n1920 [knob] N=1 score=0.5711 best-subtree=0.5711 knob tile_k on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb1 -> 128x256x64 sg4x4 pf2 wgs0 cb1
    n203 [knob] N=17 score=0.9661 best-subtree=0.9661 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs224 be4 si
      n207 [knob] N=8 score=0.9628 best-subtree=0.9651 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
        n344 [knob] N=1 score=0.7364 best-subtree=0.7364 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n499 [knob] N=6 score=0.9651 best-subtree=0.9651 knob prefetch on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
          n811 [knob] N=4 score=0.7839 best-subtree=0.8364 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0 cp1
            n1473 [knob] N=1 score=0.6570 best-subtree=0.6570 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs224 be4 si -> 256x256x64 sg8x4 pf2 wgs224 b
            n1963 [knob] N=2 score=0.8364 best-subtree=0.8364 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
              n2139 [knob] N=1 score=0.7358 best-subtree=0.7358 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cp1 -> 256x64x16 sg8x1 pf2 wgs0 cp1
          n1161 [knob] N=1 score=0.6787 best-subtree=0.6787 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0 ca3
      n214 [knob] N=7 score=0.9554 best-subtree=0.9599 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs224 be4 si -> 256x256x32 sg4x8 pf3 wgs224 be4 s
        n451 [knob] N=3 score=0.9558 best-subtree=0.9558 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
          n1273 [knob] N=1 score=0.6059 best-subtree=0.6059 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
          n2277 [knob] N=1 score=0.7738 best-subtree=0.7738 knob grf on m_colB: 256x256x32 sg4x8 pf3 wgs224 be4 si -> 256x256x32 sg8x8 pf3 wgs224 be4 
        n628 [knob] N=3 score=0.9599 best-subtree=0.9599 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
          n1004 [knob] N=1 score=0.9244 best-subtree=0.9244 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg4x8 pf3 wgs0 ca1
          n1684 [knob] N=1 score=0.5436 best-subtree=0.5436 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs224 be4 si -> 64x128x32 sg1x4 pf3 wgs224 be4 
      n1338 [knob] N=1 score=0.5634 best-subtree=0.5634 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs224 be4 si -> 64x128x32 sg2x2 pf3 wgs224 be4 
    n2441 [knob] N=21 score=0.9778 best-subtree=0.9778 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
      n2450 [knob] N=1 score=0.6820 best-subtree=0.6820 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
      n2515 [knob] N=18 score=0.9463 best-subtree=0.9511 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
        n2519 [knob] N=8 score=0.9511 best-subtree=0.9511 knob prefetch on k_grouped: 512x128x16 sg8x4 pf3 wgs0 -> 512x128x16 sg8x4 pf2 wgs0
          n2559 [knob] N=1 score=0.7184 best-subtree=0.7184 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca1 -> 256x256x64 sg8x4 pf2 wgs0 b
          n2622 [knob] N=6 score=0.7870 best-subtree=0.7887 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
            n2676 [knob] N=4 score=0.7887 best-subtree=0.7887 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca3 -> 256x256x32 sg8x4 pf2 wgs0
              n2906 [knob] N=1 score=0.4498 best-subtree=0.4498 knob cache_a on k_grouped: 512x128x16 sg8x4 pf2 wgs0 -> 512x128x16 sg8x4 pf2 wgs0 ca3
              n2939 [knob] N=2 score=0.6556 best-subtree=0.6556 knob sg on m_colB: 256x256x32 sg8x4 pf2 wgs0 be4 si ca3 -> 256x256x32 sg4x8 pf2 wgs0 be4 s
                n2993 [knob] N=1 score=0.5684 best-subtree=0.5684 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
            n2750 [knob] N=1 score=0.6254 best-subtree=0.6254 knob cache_pf on k_grouped: 512x128x16 sg8x4 pf2 wgs0 -> 512x128x16 sg8x4 pf2 wgs0 cp1
        n2549 [knob] N=6 score=0.9442 best-subtree=0.9442 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n2566 [knob] N=2 score=0.9079 best-subtree=0.9293 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf2 wgs0
            n2787 [knob] N=1 score=0.9293 best-subtree=0.9293 knob cache_b on k_grouped: 512x128x16 sg8x4 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0 cb1
          n2667 [knob] N=3 score=0.9367 best-subtree=0.9367 knob wgs on k_grouped: 512x128x16 sg8x4 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs224
            n2729 [knob] N=1 score=0.7410 best-subtree=0.7410 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x64 sg8x4 pf2 wgs0 b
            n2988 [knob] N=1 score=0.9139 best-subtree=0.9139 knob tile on k_grouped: 512x128x16 sg8x4 pf3 wgs224 -> 256x128x16 sg8x2 pf3 wgs224
        n2816 [knob] N=3 score=0.9087 best-subtree=0.9149 knob tile_k on k_grouped: 512x128x16 sg8x4 pf3 wgs0 -> 512x128x32 sg8x4 pf3 wgs0
          n2850 [knob] N=1 score=0.9149 best-subtree=0.9149 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
          n2858 [knob] N=1 score=0.2292 best-subtree=0.2292 knob cache_a on k_grouped: 512x128x32 sg8x4 pf3 wgs0 -> 512x128x32 sg8x4 pf3 wgs0 ca4
      n2740 [knob] N=1 score=0.7333 best-subtree=0.7333 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
  n011 [knob] N=1 score=0.5293 best-subtree=0.5293 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
  n007 [knob] N=108 score=0.9855 best-subtree=0.9961 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
    n064 [knob] N=27 score=0.9675 best-subtree=0.9791 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0
      n094 [knob] N=15 score=0.9733 best-subtree=0.9791 knob tile on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
        n173 [knob] N=1 score=0.6600 best-subtree=0.6600 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg16x4 pf3 wgs56 be1 si
        n236 [knob] N=12 score=0.9791 best-subtree=0.9791 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
          n275 [knob] N=9 score=0.9551 best-subtree=0.9740 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf1 wgs0 be1
            n730 [knob] N=1 score=0.8596 best-subtree=0.8596 knob tile on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be1 si -> 128x128x32 sg4x4 pf1 wgs0 be1 si
            n845 [knob] N=7 score=0.9499 best-subtree=0.9740 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 be2
              n958 [knob] N=5 score=0.9371 best-subtree=0.9740 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be4 
                n1250 [knob] N=1 score=0.8105 best-subtree=0.8105 knob cache_pf on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be2 -> 512x128x16 sg16x2 pf3 wgs0 b
                n1275 [knob] N=3 score=0.9427 best-subtree=0.9740 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2
                  n1496 [knob] N=1 score=0.9562 best-subtree=0.9562 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2 
                  n2580 [knob] N=1 score=0.9740 best-subtree=0.9740 knob sg on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be1 si -> 256x256x32 sg4x8 pf1 wgs0 be1 si
              n1053 [knob] N=1 score=0.8100 best-subtree=0.8100 knob cache_pf on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be2 -> 512x128x16 sg16x2 pf3 wgs0 b
          n324 [knob] N=1 score=0.6987 best-subtree=0.6987 knob grf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg16x4 pf4 wgs56 be2 si
          n2966 [knob] N=1 score=0.9444 best-subtree=0.9444 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
        n1440 [knob] N=1 score=0.6642 best-subtree=0.6642 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n113 [knob] N=10 score=0.9680 best-subtree=0.9680 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n186 [knob] N=8 score=0.9548 best-subtree=0.9576 knob cache_a on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0 ca2
          n655 [knob] N=2 score=0.9188 best-subtree=0.9188 knob wgs on k_grouped: 256x128x16 sg8x2 pf3 wgs0 ca2 -> 256x128x16 sg8x2 pf3 wgs224 ca2
            n1355 [knob] N=1 score=0.5242 best-subtree=0.5242 knob tile_k on k_grouped: 256x128x16 sg8x2 pf3 wgs224 ca2 -> 256x128x64 sg8x2 pf2 wgs224 c
          n762 [knob] N=5 score=0.9576 best-subtree=0.9576 knob prefetch on k_grouped: 256x128x16 sg8x2 pf3 wgs0 ca2 -> 256x128x16 sg8x2 pf2 wgs0 ca2
            n1017 [knob] N=2 score=0.9036 best-subtree=0.9081 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
              n1570 [knob] N=1 score=0.9081 best-subtree=0.9081 knob cache_b on k_grouped: 256x128x16 sg8x2 pf2 wgs0 ca2 -> 256x128x16 sg8x2 pf2 wgs0 ca2 
            n1127 [knob] N=2 score=0.8880 best-subtree=0.8880 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si0 -> 256x256x32 sg8x4 pf3 wgs0 be
              n2742 [knob] N=1 score=0.7378 best-subtree=0.7378 knob cache_pf on k_grouped: 256x128x16 sg8x2 pf2 wgs0 ca2 -> 256x128x16 sg8x2 pf2 wgs0 ca2
        n241 [knob] N=1 score=0.5969 best-subtree=0.5969 knob tile_k on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 256x128x64 sg8x2 pf2 wgs0
      n220 [knob] N=1 score=0.7676 best-subtree=0.7676 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x64 sg8x4 pf2 wgs0 be1 s
    n063 [knob] N=1 score=0.2361 best-subtree=0.2361 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
    n121 [knob] N=1 score=0.6843 best-subtree=0.6843 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n332 [knob] N=77 score=0.9835 best-subtree=0.9961 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n341 [knob] N=27 score=0.9899 best-subtree=0.9899 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
        n385 [knob] N=11 score=0.9693 best-subtree=0.9850 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si ca2 -> 256x256x32 sg4x8 pf3 wgs0 
          n503 [knob] N=5 score=0.9837 best-subtree=0.9850 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
            n786 [knob] N=2 score=0.9850 best-subtree=0.9850 knob sg on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si ca2 -> 256x256x32 sg8x4 pf3 wgs0 be3 s
              n1257 [knob] N=1 score=0.7953 best-subtree=0.7953 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x64 sg8x4 pf2 wgs0 be1 s
            n1049 [knob] N=2 score=0.9769 best-subtree=0.9769 knob tile_k on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf4 wgs0
              n1537 [knob] N=1 score=0.3841 best-subtree=0.3841 knob cache_b on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf4 wgs0 cb4
          n594 [knob] N=5 score=0.9815 best-subtree=0.9815 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb2
            n898 [knob] N=2 score=0.9074 best-subtree=0.9074 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1
              n2957 [knob] N=1 score=0.8521 best-subtree=0.8521 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x8 pf3 wgs56 cb2 g12
            n1095 [knob] N=2 score=0.9207 best-subtree=0.9207 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x8 pf3 wgs56 cb2 g12
              n1446 [knob] N=1 score=0.9147 best-subtree=0.9147 knob skip_idle on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si ca2 -> 256x256x32 sg4x8 pf3 wgs
        n479 [knob] N=11 score=0.9875 best-subtree=0.9875 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
          n487 [knob] N=9 score=0.9575 best-subtree=0.9645 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si ca2 -> 256x256x32 sg4x8 pf3 wgs168 be
            n690 [knob] N=4 score=0.9587 best-subtree=0.9587 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf2 wgs0 ca1
              n1020 [knob] N=1 score=0.9142 best-subtree=0.9142 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 ca1 -> 256x256x16 sg8x4 pf1 wgs0 ca1
              n1193 [knob] N=2 score=0.9561 best-subtree=0.9561 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                n1647 [knob] N=1 score=0.9334 best-subtree=0.9334 knob sg on k_grouped: 256x256x16 sg8x4 pf2 wgs0 ca1 -> 256x256x16 sg4x8 pf2 wgs0 ca1
            n848 [knob] N=4 score=0.9579 best-subtree=0.9645 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x32 sg8x4 pf3 wgs0 ca1
              n1088 [knob] N=1 score=0.9230 best-subtree=0.9230 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 512x128x32 sg16x2 pf3 wgs0 be1 si
              n1324 [knob] N=2 score=0.9645 best-subtree=0.9645 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs0 ca1 -> 256x256x32 sg8x4 pf3 wgs0 be4 
                n1501 [knob] N=1 score=0.7986 best-subtree=0.7986 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 ca1 -> 128x256x32 sg2x8 pf3 wgs0 be4
          n508 [knob] N=1 score=0.5450 best-subtree=0.5450 knob tile_k on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si ca2 -> 256x256x64 sg4x8 pf2 wgs0 b
        n600 [knob] N=4 score=0.9498 best-subtree=0.9498 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si ca2 -> 512x128x32 sg8x4 pf3 wgs0 be2
          n648 [knob] N=2 score=0.9295 best-subtree=0.9295 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs224 be1 si
            n1390 [knob] N=1 score=0.7839 best-subtree=0.7839 knob cache_pf on m_colB: 512x128x32 sg8x4 pf3 wgs0 be2 si ca2 -> 512x128x32 sg8x4 pf3 wgs0
          n963 [knob] N=1 score=0.9106 best-subtree=0.9106 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs112 be1 si
      n382 [knob] N=11 score=0.9660 best-subtree=0.9660 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs168 be2 si
        n434 [knob] N=1 score=0.4877 best-subtree=0.4877 knob tile_k on m_colB: 256x256x32 sg4x8 pf3 wgs168 be2 si -> 256x256x64 sg4x8 pf2 wgs168 b
        n495 [knob] N=9 score=0.6798 best-subtree=0.8479 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
          n564 [knob] N=5 score=0.6682 best-subtree=0.8479 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb3 -> 256x256x32 sg8x4 pf3 wgs0 cb3
            n1169 [knob] N=2 score=0.6869 best-subtree=0.8479 knob cache_pf on k_grouped: 256x256x32 sg8x4 pf3 wgs0 cb3 -> 256x256x32 sg8x4 pf3 wgs0 cb3
              n2970 [knob] N=1 score=0.8479 best-subtree=0.8479 knob cache_b on k_grouped: 256x256x32 sg8x4 pf3 wgs0 cb3 cp1 -> 256x256x32 sg8x4 pf3 wgs0 
            n1386 [knob] N=2 score=0.7003 best-subtree=0.7003 knob prefetch on m_colB: 256x256x32 sg4x8 pf3 wgs168 be2 si -> 256x256x32 sg4x8 pf2 wgs168
              n1596 [knob] N=1 score=0.6804 best-subtree=0.6804 knob tile on m_colB: 256x256x32 sg4x8 pf2 wgs168 be2 si -> 512x128x32 sg16x2 pf2 wgs168 be
          n663 [knob] N=3 score=0.6881 best-subtree=0.6881 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
            n822 [knob] N=1 score=0.6667 best-subtree=0.6667 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb3 -> 256x256x16 sg8x4 pf3 wgs0
            n965 [knob] N=1 score=0.6844 best-subtree=0.6844 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
      n483 [knob] N=37 score=0.9291 best-subtree=0.9961 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
        n489 [knob] N=1 score=0.7520 best-subtree=0.7520 knob grf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
        n760 [knob] N=34 score=0.9296 best-subtree=0.9961 knob prefetch on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
          n1264 [knob] N=5 score=0.9515 best-subtree=0.9515 knob grf on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg4x8 pf3 wgs0
            n1283 [knob] N=2 score=0.9393 best-subtree=0.9393 knob barrier on m_colB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be4 
              n2284 [knob] N=1 score=0.9156 best-subtree=0.9156 knob wgs on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs168
            n2055 [knob] N=2 score=0.9190 best-subtree=0.9190 knob wgs on m_colB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs168 be2 si
              n2569 [knob] N=1 score=0.7335 best-subtree=0.7335 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 64x128x16 sg4x4 pf3 wgs0
          n1267 [knob] N=27 score=0.9292 best-subtree=0.9961 knob sg on m_colB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 si
            n1682v1 [llm] N=20 score=0.9961 best-subtree=0.9961 In the K-grouped kernel only, `gemm_tile` now issues the barrier wait for the last K tile 
              n1903 [knob] N=1 score=0.8125 best-subtree=0.8125 knob cache_a on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 
              n1949 [knob] N=9 score=0.9290 best-subtree=0.9581 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs112 be1 si
                n2011 [knob] N=2 score=0.8878 best-subtree=0.8878 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be1 si -> 512x128x32 sg16x2 pf3 wgs112 be
                  n2463 [knob] N=1 score=0.8843 best-subtree=0.8843 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
                n2205 [knob] N=6 score=0.9472 best-subtree=0.9581 knob sg on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2 si
                  n2238 [knob] N=4 score=0.9581 best-subtree=0.9581 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be1 si -> 256x256x32 sg8x4 pf3 wgs168 be1 
                    n2289 [knob] N=2 score=0.9259 best-subtree=0.9306 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0
                      n2364 [knob] N=1 score=0.9306 best-subtree=0.9306 knob barrier on m_colB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be1 
                    n2327 [knob] N=1 score=0.3750 best-subtree=0.3750 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca4
                  n2245 [knob] N=1 score=0.5939 best-subtree=0.5939 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
              n2537 [knob] N=9 score=0.9568 best-subtree=0.9579 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
                n2623 [knob] N=6 score=0.9579 best-subtree=0.9579 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf2 wgs0 be1
                  n2673 [knob] N=3 score=0.9018 best-subtree=0.9018 knob sg on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg4x8 pf1 wgs0
                    n2781 [knob] N=1 score=0.7359 best-subtree=0.7359 knob tile on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be1 si -> 64x128x32 sg2x2 pf2 wgs0 be1 si
                    n2851 [knob] N=1 score=0.8475 best-subtree=0.8475 knob tile on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be1 si -> 128x128x32 sg4x2 pf2 wgs0 be1 si
                  n2710 [knob] N=2 score=0.8665 best-subtree=0.8665 knob grf on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x8 pf1 wgs56 g128
                    n2899 [knob] N=1 score=0.7501 best-subtree=0.7501 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 64x256x32 sg2x4 pf2 wgs0 be2 si
                n2666 [knob] N=2 score=0.9078 best-subtree=0.9078 knob wgs on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs168
                  n2835 [knob] N=1 score=0.8883 best-subtree=0.8883 knob wgs on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs224 be2 si
            n1682v2 [llm] N=3 score=0.9311 best-subtree=0.9369 The tile scheduler now loads each lane's group bounds from `offs` into registers once per 
              n2150 [knob] N=1 score=0.9369 best-subtree=0.9369 knob prefetch on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
              n2404 [knob] N=1 score=0.9126 best-subtree=0.9126 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf1 wgs0 be1
            n1682v3 [llm] N=3 score=0.9339 best-subtree=0.9340 In the M-grouped kernel, each work-group's wave-tail sub-tile is now looked up before the 
              n2107 [knob] N=1 score=0.9340 best-subtree=0.9340 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
              n2504 [knob] N=1 score=0.9330 best-subtree=0.9330 knob sg on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg8x8 pf3 wgs56 g128
          n2068 [knob] N=1 score=0.8328 best-subtree=0.8328 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x8 pf3 wgs56 be1 si 
        n1955 [knob] N=1 score=0.8089 best-subtree=0.8089 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 128x128x32 sg4x2 pf3 wgs0 be1 si
      n1491 [knob] N=1 score=0.5394 best-subtree=0.5394 knob tile_k on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
    n2843 [knob] N=1 score=0.6355 best-subtree=0.6355 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
  n026 [knob] N=1 score=0.2295 best-subtree=0.2295 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
  n024 [knob] N=1 score=0.7361 best-subtree=0.7361 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
  n021 [knob] N=137 score=0.9989 best-subtree=0.9989 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n068 [knob] N=46 score=0.9728 best-subtree=0.9861 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
      n079 [knob] N=20 score=0.9861 best-subtree=0.9861 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n127 [knob] N=5 score=0.9351 best-subtree=0.9515 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg4x8 pf3 wgs0 be3
          n592 [knob] N=3 score=0.9515 best-subtree=0.9515 knob barrier on k_grouped: 256x256x16 sg4x8 pf3 wgs0 be3 -> 256x256x16 sg4x8 pf3 wgs0 be4
            n1262 [knob] N=1 score=0.7820 best-subtree=0.7820 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
            n1574 [knob] N=1 score=0.9067 best-subtree=0.9067 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs112 be2 si
          n919 [knob] N=1 score=0.8695 best-subtree=0.8695 knob wgs on k_grouped: 256x256x16 sg4x8 pf3 wgs0 be3 -> 256x256x16 sg4x8 pf3 wgs112 be3
        n303 [knob] N=13 score=0.9823 best-subtree=0.9837 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be2
          n399 [knob] N=1 score=0.8408 best-subtree=0.8408 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 128x128x32 sg2x4 pf3 wgs0 be2 si
          n471 [knob] N=9 score=0.9824 best-subtree=0.9831 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs224 be2
            n659 [knob] N=1 score=0.8364 best-subtree=0.8364 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs224 be2 -> 256x256x16 sg8x4 pf3 wgs224
            n749 [knob] N=7 score=0.8508 best-subtree=0.9831 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs224 be2 -> 256x128x16 sg8x4 pf3 wgs224 be2
              n967 [knob] N=5 score=0.8801 best-subtree=0.9831 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
                n1196 [knob] N=3 score=0.9831 best-subtree=0.9831 knob tile on k_grouped: 256x128x16 sg8x4 pf3 wgs224 be2 -> 256x256x16 sg8x4 pf3 wgs224 be2
                  n1453 [knob] N=1 score=0.9773 best-subtree=0.9773 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs224 be2 -> 256x256x16 sg8x4 pf3 wgs224 
                  n1465 [knob] N=1 score=0.8369 best-subtree=0.8369 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs224 be2 -> 256x256x16 sg8x4 pf3 wgs224
                n1353 [knob] N=1 score=0.9060 best-subtree=0.9060 knob grf on k_grouped: 256x128x16 sg8x4 pf3 wgs224 be2 -> 256x128x16 sg16x2 pf3 wgs224 be2
              n1111 [knob] N=1 score=0.8749 best-subtree=0.8749 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
          n1526 [knob] N=2 score=0.9837 best-subtree=0.9837 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs
            n1837 [knob] N=1 score=0.9820 best-subtree=0.9820 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2 
        n1158 [knob] N=1 score=0.6718 best-subtree=0.6718 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
      n118 [knob] N=7 score=0.9564 best-subtree=0.9570 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs168 be
        n170 [knob] N=4 score=0.9558 best-subtree=0.9570 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs168 be2 si cb2 -> 256x256x32 sg8x4 pf4 wg
          n708 [knob] N=1 score=0.8042 best-subtree=0.8042 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf4 wgs168 be2 si cb2 -> 256x256x32 sg8x4 pf4 wg
          n1018 [knob] N=2 score=0.9570 best-subtree=0.9570 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf4 wgs168 be2 si cb2 -> 256x256x32 sg8x4 pf4 w
            n1249 [knob] N=1 score=0.7401 best-subtree=0.7401 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n531 [knob] N=2 score=0.9064 best-subtree=0.9215 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg4x8 pf3 wgs0 be3
          n1488 [knob] N=1 score=0.9215 best-subtree=0.9215 knob wgs on k_grouped: 256x256x16 sg4x8 pf3 wgs0 be3 -> 256x256x16 sg4x8 pf3 wgs224 be3
      n224 [knob] N=17 score=0.9738 best-subtree=0.9813 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
        n291 [knob] N=1 score=0.7968 best-subtree=0.7968 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n319 [knob] N=9 score=0.9554 best-subtree=0.9642 knob prefetch on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf1 wgs0
          n539 [knob] N=5 score=0.9642 best-subtree=0.9642 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be1
            n814 [knob] N=3 score=0.9142 best-subtree=0.9419 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 -> 256x256x16 sg16x4 pf3 wgs56 be1 g1
              n1388 [knob] N=1 score=0.9096 best-subtree=0.9096 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n1483 [knob] N=1 score=0.9419 best-subtree=0.9419 knob prefetch on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0
            n1152 [knob] N=1 score=0.6868 best-subtree=0.6868 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
          n643 [knob] N=3 score=0.9388 best-subtree=0.9507 knob wgs on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf1 wgs224 be
            n931 [knob] N=1 score=0.9507 best-subtree=0.9507 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be4
            n1237 [knob] N=1 score=0.7277 best-subtree=0.7277 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n1612 [knob] N=6 score=0.9778 best-subtree=0.9813 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n1702 [knob] N=2 score=0.9428 best-subtree=0.9428 knob wgs on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs112 be
            n1901 [knob] N=1 score=0.6225 best-subtree=0.6225 knob tile_k on m_rowB: 256x256x32 sg8x4 pf2 wgs112 be2 si cb2 -> 256x256x64 sg8x4 pf2 wgs1
          n1715 [knob] N=3 score=0.9813 best-subtree=0.9813 knob cache_a on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 
            n1767 [knob] N=1 score=0.9516 best-subtree=0.9516 knob prefetch on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf1 wgs0
            n1787 [knob] N=1 score=0.9246 best-subtree=0.9246 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg4x8 pf3 wgs0 be3
      n1626 [knob] N=1 score=0.8486 best-subtree=0.8486 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 64x256x16 sg1x8 pf3 wgs0 be3
    n069 [knob] N=1 score=0.5089 best-subtree=0.5089 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
    n123 [knob] N=53 score=0.9863 best-subtree=0.9967 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
      n142 [knob] N=32 score=0.9713 best-subtree=0.9967 knob prefetch on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
        n180 [knob] N=9 score=0.9259 best-subtree=0.9305 knob wgs on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs112 be2 si
          n363 [knob] N=7 score=0.9219 best-subtree=0.9305 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
            n561 [knob] N=5 score=0.9305 best-subtree=0.9305 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x32 sg4x8 pf3 wgs0 be1 s
              n747 [knob] N=3 score=0.9258 best-subtree=0.9262 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
                n935 [knob] N=1 score=0.9262 best-subtree=0.9262 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si cb2 -> 256x256x32 sg4x8 pf3 wgs
                n1115 [knob] N=1 score=0.7604 best-subtree=0.7604 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si cb2 -> 64x256x32 sg4x8 pf3 wgs0 be1 
              n927 [knob] N=1 score=0.8745 best-subtree=0.8745 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0
            n651 [knob] N=1 score=0.6640 best-subtree=0.6640 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
          n474 [knob] N=1 score=0.6251 best-subtree=0.6251 knob cache_b on m_colB: 256x256x32 sg8x4 pf1 wgs112 be2 si -> 256x256x32 sg8x4 pf1 wgs112 
        n294 [knob] N=1 score=0.6159 best-subtree=0.6159 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
        n1156 [knob] N=21 score=0.9711 best-subtree=0.9967 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
          n1245 [knob] N=1 score=0.7569 best-subtree=0.7569 knob grf on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg16x4 pf1 wgs56 be2 si
          n1253 [knob] N=18 score=0.9795 best-subtree=0.9967 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
            n1315 [knob] N=7 score=0.9751 best-subtree=0.9751 knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 
              n1391 [knob] N=2 score=0.9180 best-subtree=0.9180 knob cache_pf on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
                n1762 [knob] N=1 score=0.8694 best-subtree=0.8694 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
              n1471 [knob] N=4 score=0.9481 best-subtree=0.9500 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs168
                n1486 [knob] N=2 score=0.9500 best-subtree=0.9500 knob barrier on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be1 
                  n1793 [knob] N=1 score=0.8571 best-subtree=0.8571 knob tile_k on m_colB: 256x256x32 sg8x4 pf1 wgs0 be1 si -> 256x256x64 sg8x4 pf1 wgs0 be1 s
                n1653 [knob] N=1 score=0.7573 best-subtree=0.7573 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si ca1 cb1 -> 256x64x32 sg4x2 pf3 wgs0 
            n1384 [knob] N=3 score=0.9496 best-subtree=0.9496 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
              n1460 [knob] N=1 score=0.7522 best-subtree=0.7522 knob grf on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg16x4 pf1 wgs56 be2 si
              n1534 [knob] N=1 score=0.9416 best-subtree=0.9416 knob sg on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2 si
            n1943 [knob] N=7 score=0.9967 best-subtree=0.9967 knob prefetch on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n1948 [knob] N=1 score=0.6553 best-subtree=0.6553 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
              n1954 [knob] N=5 score=0.7136 best-subtree=0.8970 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 64x256x32 sg2x4 pf4 wgs0 be2 si
                n2014 [knob] N=3 score=0.8970 best-subtree=0.8970 knob tile on m_colB: 64x256x32 sg2x4 pf4 wgs0 be2 si -> 128x256x32 sg4x4 pf4 wgs0 be2 si
                  n2077 [knob] N=1 score=0.8952 best-subtree=0.8952 knob cache_a on m_colB: 128x256x32 sg4x4 pf4 wgs0 be2 si -> 128x256x32 sg4x4 pf4 wgs0 be2 
                  n2126 [knob] N=1 score=0.8817 best-subtree=0.8817 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
                n2064 [knob] N=1 score=0.7032 best-subtree=0.7032 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 be2 s
          n1709 [knob] N=1 score=0.8543 best-subtree=0.8543 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
      n146 [knob] N=9 score=0.9517 best-subtree=0.9517 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
        n197 [knob] N=7 score=0.9411 best-subtree=0.9440 knob sg on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 si
          n598 [knob] N=4 score=0.9440 best-subtree=0.9440 knob prefetch on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
            n1014 [knob] N=1 score=0.8956 best-subtree=0.8956 knob tile on k_grouped: 512x128x16 sg8x4 pf3 wgs0 -> 256x128x16 sg8x4 pf3 wgs0
            n1190 [knob] N=2 score=0.9407 best-subtree=0.9407 knob sg on m_colB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 si
              n1842 [knob] N=1 score=0.7194 best-subtree=0.7194 knob grf on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg16x4 pf2 wgs56 be2 si
          n775 [knob] N=2 score=0.9031 best-subtree=0.9031 knob tile on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 128x256x32 sg4x8 pf4 wgs0 be2 si
            n1576 [knob] N=1 score=0.8873 best-subtree=0.8873 knob prefetch on m_colB: 128x256x32 sg4x8 pf4 wgs0 be2 si -> 128x256x32 sg4x8 pf3 wgs0 be2
        n431 [knob] N=1 score=0.7171 best-subtree=0.7171 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 64x256x32 sg1x8 pf4 wgs0 be2 si
      n271 [knob] N=10 score=0.9566 best-subtree=0.9566 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs112 be
        n274 [knob] N=8 score=0.9552 best-subtree=0.9552 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
          n533 [knob] N=1 score=0.4515 best-subtree=0.4515 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs
          n664 [knob] N=6 score=0.9425 best-subtree=0.9425 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si cb2 -> 256x256x32 sg4x8 pf3 wgs112 b
            n849 [knob] N=1 score=0.7860 best-subtree=0.7860 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 64x256x32 sg4x4 pf4 wgs0 be2 si
            n1062 [knob] N=4 score=0.9421 best-subtree=0.9421 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 128x256x16 sg4x4 pf3 wgs0 ca2
              n1199 [knob] N=2 score=0.9252 best-subtree=0.9252 knob tile_k on k_grouped: 128x256x16 sg4x4 pf3 wgs0 ca2 -> 128x256x32 sg4x4 pf3 wgs0 ca2
                n1780 [knob] N=1 score=0.7241 best-subtree=0.7241 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
              n1492 [knob] N=1 score=0.7813 best-subtree=0.7813 knob cache_pf on k_grouped: 128x256x16 sg4x4 pf3 wgs0 ca2 -> 128x256x16 sg4x4 pf3 wgs0 ca2
        n313 [knob] N=1 score=0.3802 best-subtree=0.3802 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca4
      n1619 [knob] N=1 score=0.2281 best-subtree=0.2281 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
    n185 [knob] N=1 score=0.7014 best-subtree=0.7014 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
    n2133 [knob] N=35 score=0.9813 best-subtree=0.9894 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
      n2146 [knob] N=1 score=0.8154 best-subtree=0.8154 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n2151 [knob] N=32 score=0.9894 best-subtree=0.9894 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
        n2157 [knob] N=11 score=0.9881 best-subtree=0.9881 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n2219 [knob] N=7 score=0.9788 best-subtree=0.9840 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
            n2342 [knob] N=5 score=0.9840 best-subtree=0.9840 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2
              n2703 [knob] N=3 score=0.7861 best-subtree=0.7861 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x64 sg8x4 pf2 wgs0 b
                n2900 [knob] N=1 score=0.7685 best-subtree=0.7685 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si cb2 -> 256x256x32 sg8x4 pf3 wgs
                n2971 [knob] N=1 score=0.7670 best-subtree=0.7670 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si cb2 -> 256x256x32 sg4x8 pf3 wgs0 be3 s
              n2807 [knob] N=1 score=0.3860 best-subtree=0.3860 knob cache_a on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2 
            n2385 [knob] N=1 score=0.6851 best-subtree=0.6851 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x32 sg16x4 pf3 wgs56 be
          n2332 [knob] N=3 score=0.9487 best-subtree=0.9487 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs168 be3 si
            n2594 [knob] N=1 score=0.8987 best-subtree=0.8987 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x128x32 sg8x2 pf3 wgs0 be1
            n2924 [knob] N=1 score=0.9187 best-subtree=0.9187 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x128x16 sg8x2 pf3 wgs0 be2
        n2170 [knob] N=10 score=0.9857 best-subtree=0.9857 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x32 sg8x4 pf3 wgs
          n2275 [knob] N=1 score=0.8274 best-subtree=0.8274 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si0 cb2 -> 256x256x32 sg8x4 pf3 wgs
          n2338 [knob] N=8 score=0.9473 best-subtree=0.9473 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be2
            n2356 [knob] N=5 score=0.9261 best-subtree=0.9355 knob grf on k_grouped: 256x256x16 sg4x8 pf3 wgs0 be2 -> 256x256x16 sg16x4 pf3 wgs56 be2 g1
              n2691 [knob] N=3 score=0.9355 best-subtree=0.9355 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si0 cb2 -> 256x256x32 sg8x4 pf3 wgs0
                n2847 [knob] N=1 score=0.6863 best-subtree=0.6863 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 cb2 -> 256x256x64 sg8x4 pf2 wgs0 
                n2967 [knob] N=1 score=0.9223 best-subtree=0.9223 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
              n2763 [knob] N=1 score=0.6634 best-subtree=0.6634 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si0 cb2 -> 256x64x32 sg8x1 pf3 wgs0 be1
            n2440 [knob] N=2 score=0.8902 best-subtree=0.8956 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si0 cb2 -> 256x128x32 sg8x2 pf3 wgs0 be
              n2919 [knob] N=1 score=0.8956 best-subtree=0.8956 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2503 [knob] N=10 score=0.9741 best-subtree=0.9870 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
          n2510 [knob] N=8 score=0.9870 best-subtree=0.9870 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n2528 [knob] N=4 score=0.9353 best-subtree=0.9418 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg16x4 pf3 wgs56 be2 g1
              n2639 [knob] N=2 score=0.9359 best-subtree=0.9418 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                n2963 [knob] N=1 score=0.9418 best-subtree=0.9418 knob barrier on k_grouped: 256x256x16 sg16x4 pf3 wgs56 be2 g128 -> 256x256x16 sg16x4 pf3 w
              n2839 [knob] N=1 score=0.8975 best-subtree=0.8975 knob wgs on k_grouped: 256x256x16 sg16x4 pf3 wgs56 be2 g128 -> 256x256x16 sg16x4 pf3 wgs16
            n2533 [knob] N=3 score=0.9260 best-subtree=0.9260 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x128x32 sg8x2 pf3 wgs0 be2
              n2757 [knob] N=1 score=0.9077 best-subtree=0.9077 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf2 wgs0 be2
              n2914 [knob] N=1 score=0.8752 best-subtree=0.8752 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg16x4 pf3 wgs56 be2 g1
          n2522 [knob] N=1 score=0.8609 best-subtree=0.8609 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 128x128x32 sg4x2 pf3 wgs0 be1 si
      n2382 [knob] N=1 score=0.8209 best-subtree=0.8209 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 64x128x16 sg2x2 pf3 wgs0 be2
  n019 [knob] N=90 score=0.9891 best-subtree=0.9977 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
    n074 [knob] N=4 score=0.9167 best-subtree=0.9167 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
      n078 [knob] N=1 score=0.7109 best-subtree=0.7109 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x64 sg8x4 pf2 wgs0 be3 s
      n230 [knob] N=2 score=0.7252 best-subtree=0.7340 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
        n2674 [knob] N=1 score=0.7340 best-subtree=0.7340 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
    n072 [knob] N=32 score=0.9863 best-subtree=0.9897 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be
      n128 [knob] N=13 score=0.9897 best-subtree=0.9897 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n195 [knob] N=4 score=0.9602 best-subtree=0.9607 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 256x256x32 sg8x4 pf3 wgs224 be3 s
          n1322 [knob] N=1 score=0.9047 best-subtree=0.9047 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs224 be3 si0 -> 256x128x32 sg4x4 pf3 wgs224 be
          n2159 [knob] N=2 score=0.9607 best-subtree=0.9607 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
            n2875 [knob] N=1 score=0.9073 best-subtree=0.9073 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg16x4 pf3 wgs56 ca1 g1
        n201 [knob] N=7 score=0.9840 best-subtree=0.9878 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 256x256x32 sg8x4 pf3 wgs0 be3
          n1164 [knob] N=3 score=0.9813 best-subtree=0.9813 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 cb2 -> 256x256x32 sg8x4 pf2 wgs
            n2013 [knob] N=1 score=0.9376 best-subtree=0.9376 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si0 cb2 -> 256x128x32 sg8x2 pf2 wgs0 be
            n2492 [knob] N=1 score=0.9590 best-subtree=0.9590 knob prefetch on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si0 cb2 -> 256x256x32 sg8x4 pf1 wgs
          n1536 [knob] N=3 score=0.9878 best-subtree=0.9878 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 cb2 -> 256x256x32 sg8x4 pf3 wgs0
            n1639 [knob] N=1 score=0.7364 best-subtree=0.7364 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 ca1 cb2 -> 256x256x64 sg8x4 pf2 w
            n2420 [knob] N=1 score=0.3706 best-subtree=0.3706 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb4
        n2736 [knob] N=1 score=0.7950 best-subtree=0.7950 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 64x128x32 sg4x4 pf3 wgs0 be2 
      n174 [knob] N=8 score=0.9726 best-subtree=0.9726 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n559 [knob] N=1 score=0.7582 best-subtree=0.7582 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 64x256x32 sg2x4 pf3 wgs0 be2 si0
        n1071 [knob] N=6 score=0.9203 best-subtree=0.9465 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 128x256x32 sg4x4 pf3 wgs0 be3 si
          n1426 [knob] N=3 score=0.9285 best-subtree=0.9465 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 b
            n2271 [knob] N=1 score=0.8936 best-subtree=0.8936 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n2905 [knob] N=1 score=0.9465 best-subtree=0.9465 knob prefetch on m_colB: 128x256x32 sg4x4 pf3 wgs0 be3 si0 -> 128x256x32 sg4x4 pf1 wgs0 be
          n1890 [knob] N=2 score=0.9215 best-subtree=0.9215 knob cache_a on m_colB: 128x256x32 sg4x4 pf3 wgs0 be3 si0 -> 128x256x32 sg4x4 pf3 wgs0 be3
            n2621 [knob] N=1 score=0.8865 best-subtree=0.8865 knob wgs on m_colB: 128x256x32 sg4x4 pf3 wgs0 be3 si0 ca2 -> 128x256x32 sg4x4 pf3 wgs168 b
      n237 [knob] N=10 score=0.9823 best-subtree=0.9823 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
        n515 [knob] N=2 score=0.8976 best-subtree=0.8976 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 128x256x32 sg4x4 pf3 wgs224 be2
          n2563 [knob] N=1 score=0.5903 best-subtree=0.5903 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
        n1065 [knob] N=7 score=0.9682 best-subtree=0.9682 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
          n1308 [knob] N=4 score=0.9054 best-subtree=0.9196 knob wgs on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs112
            n1724 [knob] N=1 score=0.8869 best-subtree=0.8869 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 256x256x32 sg8x4 pf1 wgs0 be
            n2339 [knob] N=2 score=0.9070 best-subtree=0.9196 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 256x256x32 sg8x4 pf3 wgs0 b
              n2806 [knob] N=1 score=0.9196 best-subtree=0.9196 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n1487 [knob] N=2 score=0.8868 best-subtree=0.8884 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224
            n2073 [knob] N=1 score=0.8884 best-subtree=0.8884 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si0 -> 256x256x32 sg8x4 pf3 wgs0 be1
    n139 [knob] N=1 score=0.7726 best-subtree=0.7726 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x8 pf3 wgs56 be3 si 
    n243 [knob] N=52 score=0.9784 best-subtree=0.9977 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n311 [knob] N=10 score=0.9765 best-subtree=0.9890 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n465 [knob] N=8 score=0.9890 best-subtree=0.9890 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
          n1121 [knob] N=1 score=0.7116 best-subtree=0.7116 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg16x4 pf3 wgs56 be
          n1318 [knob] N=6 score=0.9821 best-subtree=0.9869 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf3 wgs0 be4 
            n1389 [knob] N=1 score=0.8841 best-subtree=0.8841 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 ca2 -> 256x64x16 sg8x1 pf3 wgs0 be4 
            n1634 [knob] N=4 score=0.9850 best-subtree=0.9869 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf4 wgs0 be4
              n1935 [knob] N=2 score=0.9763 best-subtree=0.9869 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 ca2 -> 256x256x16 sg8x4 pf3 wgs0 
                n2328 [knob] N=1 score=0.9869 best-subtree=0.9869 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
              n2153 [knob] N=1 score=0.7613 best-subtree=0.7613 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x64 sg8x4 pf2 wgs0 b
        n473 [knob] N=1 score=0.8064 best-subtree=0.8064 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x64x32 sg16x1 pf3 wgs0 be4 si
      n322 [knob] N=14 score=0.9850 best-subtree=0.9964 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf2 wgs0 be3
        n421 [knob] N=3 score=0.9850 best-subtree=0.9949 knob cache_b on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si -> 256x256x32 sg8x4 pf2 wgs0 be3 
          n1586 [knob] N=1 score=0.7563 best-subtree=0.7563 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x64 sg8x4 pf2 wgs0 b
          n2221 [knob] N=1 score=0.9949 best-subtree=0.9949 knob barrier on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si cb2 -> 256x256x32 sg8x4 pf2 wgs0 
        n861v1 [llm] N=3 score=0.9763 best-subtree=0.9763 I added the device-side wave-tail split, which the M-grouped kernel already has, to the K-
          n1777 [knob] N=1 score=0.8665 best-subtree=0.8665 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
          n2428 [knob] N=1 score=0.9462 best-subtree=0.9462 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si -> 256x128x32 sg8x2 pf2 wgs0 be3 si
        n861v2 [llm] N=3 score=0.9852 best-subtree=0.9852 When there are at most 16 groups (every routed case in the suite), each sub-group lane now
          n1489 [knob] N=1 score=0.9678 best-subtree=0.9678 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
          n2124 [knob] N=1 score=0.9262 best-subtree=0.9262 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x128x16 sg4x4 pf3 wgs0
        n861v3 [llm] N=4 score=0.9875 best-subtree=0.9964 A new helper issues the first tile's prologue K-tile prefetches as soon as each work-group
          n1431 [knob] N=2 score=0.9964 best-subtree=0.9964 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
            n2345 [knob] N=1 score=0.9909 best-subtree=0.9909 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf2 wgs0
          n1964 [knob] N=1 score=0.9423 best-subtree=0.9423 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be3 si -> 256x128x32 sg4x4 pf2 wgs0 be3 si
      n554 [knob] N=14 score=0.9775 best-subtree=0.9977 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
        n610v1 [llm] N=5 score=0.9977 best-subtree=0.9977 In `KGroupedKernel` (grad_weight), the per-tile sub-group scan over `offs` is replaced by 
          n1209 [knob] N=1 score=0.7768 best-subtree=0.7768 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 128x128x32 sg4x2 pf3 wgs0 be3 si
          n1524 [knob] N=3 score=0.9765 best-subtree=0.9870 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs224
            n1831 [knob] N=1 score=0.9870 best-subtree=0.9870 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n2278 [knob] N=1 score=0.7853 best-subtree=0.7853 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
        n610v2 [llm] N=5 score=0.9942 best-subtree=0.9942 In the M-grouped kernel, each work-group's wave-tail sub-tile is now located while its las
          n1269 [knob] N=1 score=0.8740 best-subtree=0.8740 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 64x256x32 sg2x8 pf3 wgs0 be2 
          n1696 [knob] N=3 score=0.9342 best-subtree=0.9541 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x8 pf3 wgs56 g128
            n2172 [knob] N=1 score=0.9335 best-subtree=0.9335 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf4 wgs0 be3
            n2389 [knob] N=1 score=0.9541 best-subtree=0.9541 knob grf on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 256x256x16 sg4x8 pf3 wgs0
        n610v3 [llm] N=3 score=0.9788 best-subtree=0.9788 A new Cfg flag `kSgSpread` (set through "extra" on m_rowB and m_colB only) changes which a
          n1364 [knob] N=1 score=0.9550 best-subtree=0.9550 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
          n2063 [knob] N=1 score=0.9218 best-subtree=0.9218 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs112
      n2547 [knob] N=13 score=0.9893 best-subtree=0.9976 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
        n2554 [knob] N=1 score=0.6104 best-subtree=0.6104 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x64 sg8x4 pf2 wgs0 be2
        n2571 [knob] N=10 score=0.9976 best-subtree=0.9976 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
          n2590 [knob] N=1 score=0.7061 best-subtree=0.7061 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2 
          n2626 [knob] N=8 score=0.8313 best-subtree=0.9030 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 128x128x32 sg4x2 pf3 wgs0 be1 si
            n2727 [knob] N=6 score=0.8148 best-subtree=0.9030 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf2 wgs0 be2
              n2796 [knob] N=4 score=0.9030 best-subtree=0.9030 knob prefetch on m_colB: 128x128x32 sg4x2 pf3 wgs0 be1 si -> 128x128x32 sg4x2 pf2 wgs0 be1
                n2827 [knob] N=2 score=0.8796 best-subtree=0.8796 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
                  n2956 [knob] N=1 score=0.6277 best-subtree=0.6277 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si cb1 -> 256x256x64 sg8x4 pf2 wgs0 b
                n2884 [knob] N=1 score=0.8723 best-subtree=0.8723 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2
              n2818 [knob] N=1 score=0.7599 best-subtree=0.7599 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
            n2783 [knob] N=1 score=0.7863 best-subtree=0.7863 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg16x4 pf3 wgs56 be2 g1
        n2892 [knob] N=1 score=0.8271 best-subtree=0.8271 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 64x128x16 sg2x2 pf3 wgs0 be2
  n031 [knob] N=127 score=0.9981 best-subtree=1.0018 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
    n076 [knob] N=36 score=0.9993 best-subtree=0.9993 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
      n084 [knob] N=19 score=0.9977 best-subtree=0.9992 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf3 wgs0 ca1
        n178 [knob] N=1 score=0.6819 best-subtree=0.6819 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
        n279 [knob] N=9 score=0.7515 best-subtree=0.7651 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n464 [knob] N=1 score=0.3342 best-subtree=0.3342 knob grf on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg16x4 pf2 wgs56 be2 si
          n641 [knob] N=7 score=0.6429 best-subtree=0.7651 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
            n784 [knob] N=2 score=0.7225 best-subtree=0.7225 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf3 wgs0 be3 
              n1659 [knob] N=1 score=0.5100 best-subtree=0.5100 knob sg on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 si
            n1079 [knob] N=4 score=0.7419 best-subtree=0.7651 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be
              n1271 [knob] N=1 score=0.6611 best-subtree=0.6611 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 64x128x16 sg2x2 pf3 wgs0 ca1
              n1463 [knob] N=2 score=0.7386 best-subtree=0.7651 knob barrier on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si0 -> 256x256x32 sg8x4 pf1 wgs0 be1
                n1683 [knob] N=1 score=0.7651 best-subtree=0.7651 knob prefetch on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be1 si0 -> 256x256x32 sg8x4 pf2 wgs0 be
        n1784 [knob] N=8 score=0.9992 best-subtree=0.9992 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1967 [knob] N=1 score=0.7073 best-subtree=0.7073 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf3 wgs0 ca1 
          n2016 [knob] N=6 score=0.9717 best-subtree=0.9950 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg4x8 pf3 wgs0 ca1
            n2165 [knob] N=2 score=0.9697 best-subtree=0.9697 knob cache_a on k_grouped: 256x256x16 sg4x8 pf3 wgs0 ca1 -> 256x256x16 sg4x8 pf3 wgs0
              n2490 [knob] N=1 score=0.9026 best-subtree=0.9026 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
            n2306 [knob] N=3 score=0.9755 best-subtree=0.9950 knob prefetch on k_grouped: 256x256x16 sg4x8 pf3 wgs0 ca1 -> 256x256x16 sg4x8 pf2 wgs0 ca1
              n2374 [knob] N=1 score=0.5889 best-subtree=0.5889 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
              n2648 [knob] N=1 score=0.9950 best-subtree=0.9950 knob sg on k_grouped: 256x256x16 sg4x8 pf2 wgs0 ca1 -> 256x256x16 sg8x4 pf2 wgs0 ca1
      n115 [knob] N=1 score=0.5139 best-subtree=0.5139 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n330 [knob] N=15 score=0.9945 best-subtree=0.9945 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf3 wgs0 be3 
        n403 [knob] N=1 score=0.6783 best-subtree=0.6783 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
        n452 [knob] N=9 score=0.9747 best-subtree=0.9834 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
          n523 [knob] N=5 score=0.9831 best-subtree=0.9834 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be2
            n1026 [knob] N=1 score=0.8945 best-subtree=0.8945 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 ca1 -> 256x256x32 sg8x4 pf3 wgs
            n1174 [knob] N=3 score=0.9811 best-subtree=0.9834 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 ca1 -> 256x256x32 sg8x4 pf3 wgs0
              n1560 [knob] N=1 score=0.9834 best-subtree=0.9834 knob prefetch on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
              n1744 [knob] N=1 score=0.9246 best-subtree=0.9246 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca2 -> 256x256x16 sg16x4 pf3 wgs56 be
          n676 [knob] N=3 score=0.9398 best-subtree=0.9501 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca2 -> 256x256x16 sg4x8 pf3 wgs0 be3 c
            n1345 [knob] N=1 score=0.9501 best-subtree=0.9501 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be2
            n1883 [knob] N=1 score=0.3731 best-subtree=0.3731 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
        n2082 [knob] N=4 score=0.9874 best-subtree=0.9874 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca2 -> 256x256x16 sg8x4 pf2 wgs0
          n2292 [knob] N=1 score=0.9477 best-subtree=0.9477 knob wgs on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs224 be2 si
          n2324 [knob] N=2 score=0.9809 best-subtree=0.9861 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n2602 [knob] N=1 score=0.9861 best-subtree=0.9861 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1 si
    n077 [knob] N=42 score=0.9964 best-subtree=1.0018 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
      n086 [knob] N=16 score=0.9924 best-subtree=0.9959 knob wgs on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs224
        n273 [knob] N=1 score=0.7275 best-subtree=0.7275 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
        n436 [knob] N=13 score=0.9841 best-subtree=0.9959 knob prefetch on k_grouped: 256x256x16 sg8x4 pf4 wgs224 -> 256x256x16 sg8x4 pf2 wgs224
          n513 [knob] N=6 score=0.9901 best-subtree=0.9959 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n816v1 [llm] N=2 score=0.9959 best-subtree=0.9959 The forward / grad_input kernel now finds the total tile count and the work-group's first 
              n2022 [knob] N=1 score=0.7802 best-subtree=0.7802 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n816v2 [llm] N=2 score=0.9753 best-subtree=0.9753 For grad_weight only (switched on by `kRegPipeA = true` in the `k_grouped` config), the A 
              n2378 [knob] N=1 score=0.9295 best-subtree=0.9295 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
            n816v3 [llm] N=1 score=0.9706 best-subtree=0.9706 grad_weight now chooses its K step per tile on the device: groups with at least 1024 route
          n665 [knob] N=5 score=0.9890 best-subtree=0.9955 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs224 -> 256x256x16 sg8x4 pf2 wgs0
            n1444 [knob] N=2 score=0.9846 best-subtree=0.9846 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
              n1775 [knob] N=1 score=0.6934 best-subtree=0.6934 knob grf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg16x4 pf4 wgs56 be2 si
            n1670 [knob] N=2 score=0.9807 best-subtree=0.9955 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
              n2176 [knob] N=1 score=0.9955 best-subtree=0.9955 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf4 wgs0 
          n2300 [knob] N=1 score=0.8426 best-subtree=0.8426 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf2 wgs224 -> 256x256x16 sg8x4 pf2 wgs224 cp1
        n1843 [knob] N=1 score=0.8754 best-subtree=0.8754 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs224 -> 64x256x16 sg2x4 pf4 wgs0
      n168 [knob] N=21 score=0.9983 best-subtree=1.0018 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
        n194 [knob] N=12 score=1.0018 best-subtree=1.0018 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
          n455 [knob] N=6 score=0.9955 best-subtree=0.9955 knob barrier on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 be2
            n758 [knob] N=1 score=0.8547 best-subtree=0.8547 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf4 wgs0 be2 -> 256x256x16 sg8x4 pf4 wgs0 be2
            n1514 [knob] N=4 score=0.9782 best-subtree=0.9782 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf4 wgs0 be3
              n1927 [knob] N=1 score=0.6824 best-subtree=0.6824 knob cache_b on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be3 si -> 256x256x32 sg4x8 pf4 wgs0 be3 
              n2231 [knob] N=2 score=0.8986 best-subtree=0.9039 knob cache_pf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
                n2310 [knob] N=1 score=0.9039 best-subtree=0.9039 knob prefetch on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3
          n650 [knob] N=4 score=0.9873 best-subtree=0.9873 knob sg on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 si
            n1340 [knob] N=1 score=0.5540 best-subtree=0.5540 knob tile_k on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
            n1733 [knob] N=2 score=0.9794 best-subtree=0.9794 knob prefetch on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf1 wgs0 be2
              n2010 [knob] N=1 score=0.9612 best-subtree=0.9612 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs224 be3 si
          n2329 [knob] N=1 score=0.9390 best-subtree=0.9390 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x128x32 sg8x4 pf3 wgs0 be3 si
        n369 [knob] N=7 score=0.9837 best-subtree=0.9837 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
          n565 [knob] N=5 score=0.6653 best-subtree=0.6753 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg16x4 pf3 wgs56 be3 si
            n1387 [knob] N=1 score=0.3850 best-subtree=0.3850 knob tile on m_rowB: 256x256x32 sg16x4 pf3 wgs56 be3 si g128 -> 256x64x32 sg16x1 pf3 wgs56
            n1795 [knob] N=3 score=0.6753 best-subtree=0.6753 knob cache_pf on m_rowB: 256x256x32 sg16x4 pf3 wgs56 be3 si g128 -> 256x256x32 sg16x4 pf3 
              n2115 [knob] N=1 score=0.3549 best-subtree=0.3549 knob tile_k on m_rowB: 256x256x32 sg16x4 pf3 wgs56 be3 si cp1 g128 -> 256x256x64 sg16x4 pf
              n2499 [knob] N=1 score=0.5800 best-subtree=0.5800 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 64x256x32 sg4x4 pf4 wgs0 be2 
          n1216 [knob] N=1 score=0.5164 best-subtree=0.5164 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
        n1561 [knob] N=1 score=0.8060 best-subtree=0.8060 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n285 [knob] N=1 score=0.7053 best-subtree=0.7053 knob grf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg16x4 pf4 wgs56 be2 si
      n2555 [knob] N=3 score=0.9888 best-subtree=0.9950 knob cache_b on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 cb1
        n2607 [knob] N=1 score=0.6330 best-subtree=0.6330 knob tile_k on k_grouped: 256x256x16 sg8x4 pf4 wgs0 cb1 -> 256x256x64 sg8x4 pf2 wgs0 cb1
        n2659 [knob] N=1 score=0.9950 best-subtree=0.9950 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
    n100 [knob] N=22 score=0.9889 best-subtree=0.9889 knob skip_idle on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be
      n166 [knob] N=10 score=0.9790 best-subtree=0.9848 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
        n234 [knob] N=3 score=0.9476 best-subtree=0.9499 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
          n1608 [knob] N=1 score=0.9499 best-subtree=0.9499 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs0 be1
          n2318 [knob] N=1 score=0.9402 best-subtree=0.9402 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs224
        n446 [knob] N=6 score=0.9848 best-subtree=0.9848 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
          n1023 [knob] N=4 score=0.9504 best-subtree=0.9504 knob prefetch on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
            n1839 [knob] N=2 score=0.9283 best-subtree=0.9283 knob wgs on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs224 be2 s
              n2427 [knob] N=1 score=0.6940 best-subtree=0.6940 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs224 be2 si0 -> 256x256x64 sg8x4 pf2 wgs224 
            n2002 [knob] N=1 score=0.6845 best-subtree=0.6845 knob grf on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg16x4 pf1 wgs56 be2 si
          n1130 [knob] N=1 score=0.6832 best-subtree=0.6832 knob grf on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg16x4 pf4 wgs56 be2 si
      n177 [knob] N=4 score=0.9523 best-subtree=0.9523 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n365 [knob] N=1 score=0.9381 best-subtree=0.9381 knob grf on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
        n1456 [knob] N=2 score=0.9458 best-subtree=0.9458 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
          n2108 [knob] N=1 score=0.8783 best-subtree=0.8783 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
      n511 [knob] N=7 score=0.9719 best-subtree=0.9719 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
        n638 [knob] N=5 score=0.9609 best-subtree=0.9655 knob barrier on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 be3
          n1301 [knob] N=1 score=0.9201 best-subtree=0.9201 knob sg on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be3 -> 512x128x16 sg8x4 pf3 wgs0 be3
          n1739 [knob] N=3 score=0.9655 best-subtree=0.9655 knob prefetch on k_grouped: 512x128x16 sg16x2 pf3 wgs0 be3 -> 512x128x16 sg16x2 pf2 wgs0 b
            n2227 [knob] N=1 score=0.7415 best-subtree=0.7415 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n2616 [knob] N=1 score=0.9231 best-subtree=0.9231 knob sg on k_grouped: 512x128x16 sg16x2 pf2 wgs0 be3 -> 512x128x16 sg8x4 pf2 wgs0 be3
        n707 [knob] N=1 score=0.8852 best-subtree=0.8852 knob cache_pf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs0 be
    n184 [knob] N=1 score=0.7080 best-subtree=0.7080 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
    n2671 [knob] N=25 score=0.9953 best-subtree=0.9953 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n2681 [knob] N=12 score=0.9378 best-subtree=0.9488 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x8 pf3 wgs56 g128
        n2711 [knob] N=7 score=0.9134 best-subtree=0.9488 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
          n2782 [knob] N=3 score=0.9488 best-subtree=0.9488 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1 si
            n2864 [knob] N=1 score=0.7010 best-subtree=0.7010 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg16x4 pf3 wgs56 be1 si
            n2890 [knob] N=1 score=0.8741 best-subtree=0.8741 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 128x256x32 sg4x4 pf3 wgs0 be1 si
          n2788 [knob] N=3 score=0.9353 best-subtree=0.9353 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n2872 [knob] N=1 score=0.6945 best-subtree=0.6945 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x64x32 sg8x1 pf4 wgs0 be2 si
            n2933 [knob] N=1 score=0.9294 best-subtree=0.9294 knob skip_idle on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be
        n2768 [knob] N=3 score=0.9080 best-subtree=0.9080 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs112 be3 si
          n2820 [knob] N=1 score=0.7104 best-subtree=0.7104 knob wgs on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 256x256x16 sg8x8 pf3 wgs0 g128
          n2948 [knob] N=1 score=0.8874 best-subtree=0.8874 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be3 si -> 256x256x32 sg8x4 pf3 wgs112 
        n2965 [knob] N=1 score=0.7107 best-subtree=0.7107 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n2690 [knob] N=11 score=0.9454 best-subtree=0.9454 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n2702 [knob] N=9 score=0.8634 best-subtree=0.8760 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x128x32 sg4x4 pf4 wgs0 be2 si
          n2774 [knob] N=4 score=0.8760 best-subtree=0.8760 knob wgs on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs224
            n2826 [knob] N=1 score=0.4537 best-subtree=0.4537 knob tile_k on k_grouped: 256x256x16 sg4x8 pf3 wgs224 -> 256x256x64 sg4x8 pf2 wgs224
            n2868 [knob] N=2 score=0.6950 best-subtree=0.6950 knob tile on m_colB: 256x128x32 sg4x4 pf4 wgs0 be2 si -> 256x64x32 sg8x1 pf4 wgs0 be2 si
              n2955 [knob] N=1 score=0.4009 best-subtree=0.4009 knob tile_k on k_grouped: 256x256x16 sg4x8 pf3 wgs224 -> 256x256x64 sg4x8 pf2 wgs224
          n2800 [knob] N=4 score=0.8379 best-subtree=0.8729 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x128x16 sg8x2 pf3 wgs0
            n2883 [knob] N=2 score=0.8729 best-subtree=0.8729 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
              n2969 [knob] N=1 score=0.5218 best-subtree=0.5218 knob cache_b on m_colB: 256x128x32 sg4x4 pf4 wgs0 be2 si -> 256x128x32 sg4x4 pf4 wgs0 be2 
            n2941 [knob] N=1 score=0.8555 best-subtree=0.8555 knob sg on k_grouped: 256x128x16 sg8x2 pf3 wgs0 -> 256x128x16 sg4x4 pf3 wgs0
        n2718 [knob] N=1 score=0.7042 best-subtree=0.7042 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x64x32 sg8x1 pf4 wgs0 be2 si
      n2811 [knob] N=1 score=0.7561 best-subtree=0.7561 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
  n036 [knob] N=5 score=0.8764 best-subtree=0.8764 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
    n087 [knob] N=2 score=0.8201 best-subtree=0.8201 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
      n1788 [knob] N=1 score=0.3651 best-subtree=0.3651 knob tile_k on m_rowB: 256x256x32 sg8x8 pf3 wgs56 be2 si g128 -> 256x256x64 sg8x8 pf2 wgs5
    n150 [knob] N=2 score=0.8358 best-subtree=0.8358 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg2x8 pf3 wgs0 be2 si
      n941 [knob] N=1 score=0.7645 best-subtree=0.7645 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0
  n008v1 [llm] N=64 score=0.9381 best-subtree=1.0018 The grad_weight (K-grouped) mainloop now issues its register loads one step ahead: each K 
    n253 [knob] N=2 score=0.5733 best-subtree=0.5733 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
      n293 [knob] N=1 score=0.5645 best-subtree=0.5645 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
    n256 [knob] N=59 score=0.8714 best-subtree=1.0018 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg4x4 pf3 wgs0 be2 si
      n340 [knob] N=1 score=0.2117 best-subtree=0.2117 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
      n484v1 [llm] N=22 score=0.9960 best-subtree=1.0018 The grad_weight kernel no longer waits at the last K step's split barrier. The wait now ha
        n780 [knob] N=10 score=0.9957 best-subtree=1.0018 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb2
          n953 [knob] N=5 score=1.0018 best-subtree=1.0018 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 ca1 
            n1148 [knob] N=2 score=0.9377 best-subtree=0.9377 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 cb2 -> 256x256x16 sg8x8 pf3 wgs56 ca1
              n2636 [knob] N=1 score=0.9363 best-subtree=0.9363 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n1281 [knob] N=2 score=0.9536 best-subtree=0.9536 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 cb2 -> 256x256x16 sg4x8 pf3 wgs0 ca1 c
              n2178 [knob] N=1 score=0.9467 best-subtree=0.9467 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n985 [knob] N=4 score=0.9982 best-subtree=0.9982 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 ca2 
            n1172 [knob] N=2 score=0.9927 best-subtree=0.9927 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
              n2418 [knob] N=1 score=0.9896 best-subtree=0.9896 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 cb2 -> 256x256x16 sg8x4 pf3 wgs0 
            n1478 [knob] N=1 score=0.9885 best-subtree=0.9885 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 cb2 -> 256x256x16 sg8x4 pf2 wgs0
        n872 [knob] N=4 score=0.9572 best-subtree=0.9643 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
          n1051 [knob] N=2 score=0.9643 best-subtree=0.9643 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n2507 [knob] N=1 score=0.9569 best-subtree=0.9569 knob tile_k on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 128x256x32 sg4x4 pf3 wgs0
          n1311 [knob] N=1 score=0.9169 best-subtree=0.9169 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
        n1606 [knob] N=7 score=0.9757 best-subtree=0.9862 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n1749 [knob] N=2 score=0.9574 best-subtree=0.9621 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs168 be2 si
            n2066 [knob] N=1 score=0.9621 best-subtree=0.9621 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs168 be2 si -> 256x256x32 sg8x4 pf2 wgs168
          n1887 [knob] N=4 score=0.9862 best-subtree=0.9862 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
            n1961 [knob] N=2 score=0.9798 best-subtree=0.9798 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x32 sg8x4 pf3 wgs0 be2
              n2687 [knob] N=1 score=0.7432 best-subtree=0.7432 knob grf on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg16x4 pf2 wgs56 be2 si
            n2316 [knob] N=1 score=0.6787 best-subtree=0.6787 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n484v2 [llm] N=23 score=0.9981 best-subtree=1.0006 The grad_weight kernel now finds its tiles with a direct division instead of the sub-group
        n779v1 [llm] N=4 score=0.9687 best-subtree=0.9720 The grad_weight kernel now prefetches up to 12 leading K tiles of the work-group's next ti
          n1419 [knob] N=2 score=0.9720 best-subtree=0.9720 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n2224 [knob] N=1 score=0.8042 best-subtree=0.8042 knob tile on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
          n1707 [knob] N=1 score=0.6699 best-subtree=0.6699 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
        n779v2 [llm] N=9 score=0.9854 best-subtree=1.0006 The forward/grad_input scheduler now keeps a group table in registers: when there are at m
          n1413 [knob] N=2 score=0.9435 best-subtree=0.9435 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs112
            n2130 [knob] N=1 score=0.9149 best-subtree=0.9149 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs112 -> 512x128x16 sg16x2 pf3 wgs112
          n1507 [knob] N=6 score=1.0006 best-subtree=1.0006 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n1566 [knob] N=1 score=0.9363 best-subtree=0.9363 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
            n1789 [knob] N=4 score=0.9956 best-subtree=0.9986 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
              n1910 [knob] N=2 score=0.9897 best-subtree=0.9986 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
                n2576 [knob] N=1 score=0.9986 best-subtree=0.9986 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
              n2457 [knob] N=1 score=0.9402 best-subtree=0.9402 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 128x256x32 sg4x8 pf4 wgs0 be2 si
        n779v3 [llm] N=9 score=0.9913 best-subtree=0.9913 The forward/grad_input mainloop for busy sub-groups is unrolled over the barrier span: two
          n1105v1 [llm] N=2 score=0.9912 best-subtree=0.9912 The M-grouped (forward / grad_input) kernel now reads `offs` once per launch when there ar
            n2004 [knob] N=1 score=0.7542 best-subtree=0.7542 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n1105v2 [llm] N=2 score=0.9842 best-subtree=0.9889 A new per-kind knob `kNarrowN`, turned on for m_colB and k_grouped, runs a ragged last N t
            n2370 [knob] N=1 score=0.9889 best-subtree=0.9889 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
          n1105v3 [llm] N=4 score=0.9735 best-subtree=0.9753 The grad_weight kernel now picks the K step per group on the device from `offs` (new knob 
            n2745v1 [llm] N=1 score=0.9647 best-subtree=0.9647 Output tiles where at most half of the 256-wide tile lies inside N now run as one 256x128 
            n2745v2 [llm] N=1 score=0.9569 best-subtree=0.9569 For the forward and grad_input kinds, a group's last row tile with at most 192 rows inside
            n2745v3 [llm] N=1 score=0.9753 best-subtree=0.9753 The grad_weight epilogue now alternates its 8x32 bf16 store messages between two separatel
      n484v3 [llm] N=12 score=0.9876 best-subtree=0.9876 The forward/dX K loop (barrier every 2 K steps) now has a fast inner loop for every barrie
        n827 [knob] N=9 score=0.8153 best-subtree=0.8153 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
          n1022 [knob] N=7 score=0.8140 best-subtree=0.8140 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
            n1223 [knob] N=5 score=0.6456 best-subtree=0.6723 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
              n1666 [knob] N=2 score=0.6279 best-subtree=0.6723 knob cache_pf on m_rowB: 256x256x32 sg8x8 pf3 wgs56 be2 si g128 -> 256x256x32 sg8x8 pf3 wg
                n2265 [knob] N=1 score=0.6723 best-subtree=0.6723 knob tile on m_colB: 64x256x32 sg2x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
              n1838 [knob] N=2 score=0.6392 best-subtree=0.6392 knob prefetch on m_rowB: 256x256x32 sg8x8 pf3 wgs56 be2 si g128 -> 256x256x32 sg8x8 pf4 wg
                n2052 [knob] N=1 score=0.6125 best-subtree=0.6125 knob wgs on m_rowB: 256x256x32 sg8x8 pf4 wgs56 be2 si g128 -> 256x256x32 sg8x8 pf4 wgs112 
            n1365 [knob] N=1 score=0.5848 best-subtree=0.5848 knob sg on m_rowB: 256x256x32 sg8x8 pf3 wgs56 be2 si g128 -> 256x256x32 sg16x4 pf3 wgs56 b
          n1110 [knob] N=1 score=0.2373 best-subtree=0.2373 knob cache_b on m_rowB: 256x256x32 sg8x8 pf3 wgs56 be2 si g128 -> 256x256x32 sg8x8 pf3 wgs
        n904 [knob] N=1 score=0.6234 best-subtree=0.6234 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n2544 [knob] N=1 score=0.9556 best-subtree=0.9556 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
    n372 [knob] N=1 score=0.6689 best-subtree=0.6689 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
    n1751 [knob] N=1 score=0.6945 best-subtree=0.6945 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
  n008v2 [llm] N=81 score=0.9952 best-subtree=1.0115 The K-grouped kernel now gets the same last-wave balancing the M-grouped kernel already ha
    n258 [knob] N=5 score=0.9546 best-subtree=0.9546 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs168
      n263 [knob] N=2 score=0.9535 best-subtree=0.9535 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs168 -> 256x256x16 sg8x4 pf3 wgs168 be4
        n1580 [knob] N=1 score=0.7361 best-subtree=0.7361 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n969 [knob] N=2 score=0.9247 best-subtree=0.9247 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
        n2424 [knob] N=1 score=0.8639 best-subtree=0.8639 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3
    n255 [knob] N=22 score=1.0050 best-subtree=1.0070 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
      n321 [knob] N=1 score=0.8217 best-subtree=0.8217 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg4x8 pf3 wgs0 be2 si
      n375 [knob] N=9 score=0.9927 best-subtree=0.9969 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
        n437 [knob] N=1 score=0.3855 best-subtree=0.3855 knob cache_a on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 ca4
        n512 [knob] N=7 score=0.9969 best-subtree=0.9969 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n553 [knob] N=1 score=0.7923 best-subtree=0.7923 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 64x128x16 sg2x2 pf4 wgs0
          n970 [knob] N=5 score=0.9734 best-subtree=0.9734 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs112 be2 si
            n1064 [knob] N=1 score=0.8603 best-subtree=0.8603 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 64x256x16 sg2x4 pf4 wgs0
            n1165 [knob] N=3 score=0.9076 best-subtree=0.9076 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 128x256x32 sg4x4 pf3 wgs0 be3 si
              n1359 [knob] N=1 score=0.8720 best-subtree=0.8720 knob sg on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg4x8 pf4 wgs0
              n1515 [knob] N=1 score=0.9052 best-subtree=0.9052 knob cache_b on m_colB: 128x256x32 sg4x4 pf3 wgs0 be3 si -> 128x256x32 sg4x4 pf3 wgs0 be3 
      n1632 [knob] N=11 score=1.0026 best-subtree=1.0070 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n1695 [knob] N=1 score=0.7496 best-subtree=0.7496 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
        n1835 [knob] N=9 score=1.0070 best-subtree=1.0070 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
          n1897 [knob] N=1 score=0.7397 best-subtree=0.7397 knob grf on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 256x256x32 sg16x4 pf2 wgs56 be2 si
          n1965 [knob] N=7 score=0.9923 best-subtree=0.9974 knob tile_k on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf4 wgs0
            n2144 [knob] N=1 score=0.7074 best-subtree=0.7074 knob tile on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 64x128x32 sg2x2 pf4 wgs0
            n2201 [knob] N=5 score=0.9974 best-subtree=0.9974 knob prefetch on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
              n2410 [knob] N=2 score=0.9755 best-subtree=0.9755 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs224
                n2680 [knob] N=1 score=0.6952 best-subtree=0.6952 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
              n2589 [knob] N=2 score=0.9554 best-subtree=0.9562 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
                n2853 [knob] N=1 score=0.9562 best-subtree=0.9562 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf1 wgs0
    n252v1 [llm] N=24 score=0.9926 best-subtree=1.0115 Both kernels now build a per-sub-group table of the groups once at kernel start, with a si
      n626 [knob] N=4 score=0.9435 best-subtree=0.9623 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
        n1016 [knob] N=1 score=0.9343 best-subtree=0.9343 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 ca2
        n2595 [knob] N=2 score=0.9620 best-subtree=0.9623 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n2738 [knob] N=1 score=0.9623 best-subtree=0.9623 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n718 [knob] N=13 score=1.0067 best-subtree=1.0115 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n770 [knob] N=1 score=0.6928 best-subtree=0.6928 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
        n813 [knob] N=9 score=1.0055 best-subtree=1.0079 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
          n847 [knob] N=7 score=1.0079 best-subtree=1.0079 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
            n1119 [knob] N=2 score=0.9437 best-subtree=0.9437 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs112
              n2185 [knob] N=1 score=0.8929 best-subtree=0.8929 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs112 -> 256x256x16 sg8x4 pf1 wgs112
            n1270 [knob] N=4 score=0.9876 best-subtree=0.9876 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf1 wgs0
              n1395 [knob] N=1 score=0.9311 best-subtree=0.9311 knob tile on m_rowB: 256x256x32 sg4x8 pf1 wgs0 be2 si cb1 -> 128x256x32 sg4x4 pf1 wgs0 be2
              n1981 [knob] N=2 score=0.9850 best-subtree=0.9850 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                n2484 [knob] N=1 score=0.6771 best-subtree=0.6771 knob cache_a on m_rowB: 256x256x32 sg4x8 pf1 wgs0 be2 si cb1 -> 256x256x32 sg4x8 pf1 wgs0 
          n923 [knob] N=1 score=0.3617 best-subtree=0.3617 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2909 [knob] N=2 score=1.0115 best-subtree=1.0115 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
          n2960 [knob] N=1 score=1.0022 best-subtree=1.0022 knob barrier on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 be3
      n1505 [knob] N=6 score=0.9867 best-subtree=0.9867 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
        n1615 [knob] N=1 score=0.8967 best-subtree=0.8967 knob cache_pf on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0 cp1
        n1692 [knob] N=4 score=0.9767 best-subtree=0.9767 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs224
          n1745 [knob] N=2 score=0.9346 best-subtree=0.9346 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
            n2313 [knob] N=1 score=0.6238 best-subtree=0.6238 knob tile_k on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x64 sg16x2 pf2 wgs0 be2
          n1928 [knob] N=1 score=0.5733 best-subtree=0.5733 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs224 -> 64x128x32 sg2x2 pf3 wgs224
    n252v2 [llm] N=14 score=0.9942 best-subtree=0.9942 The new `prefetch_tile_head` issues the first `kPrefetchDist` K-tile prefetches of a work-
      n599 [knob] N=5 score=0.9831 best-subtree=0.9831 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
        n893 [knob] N=3 score=0.8500 best-subtree=0.8500 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf3 wgs0 ca1
          n1645 [knob] N=1 score=0.7093 best-subtree=0.7093 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 cp1 -> 256x256x16 sg4x8 pf3 wgs0 ca1 c
          n2093 [knob] N=1 score=0.6705 best-subtree=0.6705 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n1211 [knob] N=1 score=0.6618 best-subtree=0.6618 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n682 [knob] N=7 score=0.9907 best-subtree=0.9907 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
        n805 [knob] N=3 score=0.9436 best-subtree=0.9512 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs168
          n1791 [knob] N=1 score=0.3483 best-subtree=0.3483 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs168 -> 256x256x16 sg8x4 pf2 wgs168 ca4
          n2977 [knob] N=1 score=0.9512 best-subtree=0.9512 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs168 -> 256x256x16 sg8x4 pf4 wgs168
        n1060 [knob] N=3 score=0.9471 best-subtree=0.9565 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
          n1449 [knob] N=1 score=0.9514 best-subtree=0.9514 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x32 sg8x4 pf2 wgs0
          n2642 [knob] N=1 score=0.9565 best-subtree=0.9565 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n2368 [knob] N=1 score=0.8084 best-subtree=0.8084 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
    n252v3 [llm] N=15 score=0.9971 best-subtree=0.9971 New per-kind knob `kStorePayloads` (via configs.json "extra", set to 4 for `k_grouped` onl
      n575 [knob] N=1 score=0.7497 best-subtree=0.7497 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n661 [knob] N=9 score=0.9384 best-subtree=0.9667 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x8 pf3 wgs56 g128
        n728 [knob] N=4 score=0.9141 best-subtree=0.9667 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
          n1120 [knob] N=1 score=0.5069 best-subtree=0.5069 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n1686 [knob] N=2 score=0.9667 best-subtree=0.9667 knob grf on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 256x256x16 sg8x4 pf3 wgs0
            n1869 [knob] N=1 score=0.7943 best-subtree=0.7943 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x128x16 sg2x4 pf3 wgs0
        n878 [knob] N=4 score=0.9289 best-subtree=0.9289 knob barrier on k_grouped: 256x256x16 sg8x8 pf3 wgs56 g128 -> 256x256x16 sg8x8 pf3 wgs56 b
          n974 [knob] N=1 score=0.9020 best-subtree=0.9020 knob tile on k_grouped: 256x256x16 sg8x8 pf3 wgs56 be3 g128 -> 512x128x16 sg32x2 pf3 wgs56
          n1307 [knob] N=2 score=0.9248 best-subtree=0.9248 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n1563 [knob] N=1 score=0.8410 best-subtree=0.8410 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
      n2038 [knob] N=4 score=0.9871 best-subtree=0.9871 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
        n2251 [knob] N=1 score=0.5169 best-subtree=0.5169 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2531 [knob] N=2 score=0.9783 best-subtree=0.9783 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n2803 [knob] N=1 score=0.8711 best-subtree=0.8711 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 64x256x16 sg2x4 pf3 wgs0 be2
  n008v3 [llm] N=65 score=0.9982 best-subtree=0.9982 Both persistent kernels now find their first tile and issue its first prefetch-distance K 
    n251 [knob] N=4 score=0.9322 best-subtree=0.9322 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
      n280 [knob] N=1 score=0.3640 best-subtree=0.3640 knob cache_b on k_grouped: 128x128x16 sg4x2 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0 cb4
      n346 [knob] N=2 score=0.7190 best-subtree=0.7190 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n355 [knob] N=1 score=0.6692 best-subtree=0.6692 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs0 be2 si
    n257 [knob] N=33 score=0.9884 best-subtree=0.9903 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n312 [knob] N=22 score=0.9819 best-subtree=0.9903 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb2
        n353 [knob] N=1 score=0.7109 best-subtree=0.7109 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n402 [knob] N=16 score=0.9903 best-subtree=0.9903 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n470 [knob] N=2 score=0.8975 best-subtree=0.8975 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 128x128x16 sg2x4 pf3 wgs0 cb2
            n736 [knob] N=1 score=0.8732 best-subtree=0.8732 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x32 sg8x4 pf1 wgs0
          n615 [knob] N=12 score=0.9222 best-subtree=0.9718 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 128x128x16 sg4x2 pf3 wgs0 cb2
            n660 [knob] N=1 score=0.8471 best-subtree=0.8471 knob tile_k on k_grouped: 128x128x16 sg4x2 pf3 wgs0 cb2 -> 128x128x32 sg4x2 pf3 wgs0 cb2
            n771 [knob] N=9 score=0.9697 best-subtree=0.9718 knob tile on k_grouped: 128x128x16 sg4x2 pf3 wgs0 cb2 -> 256x128x16 sg8x2 pf3 wgs0 cb2
              n857 [knob] N=1 score=0.7791 best-subtree=0.7791 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 128x128x32 sg4x2 pf3 wgs0 be2
              n976 [knob] N=7 score=0.9610 best-subtree=0.9718 knob tile on k_grouped: 256x128x16 sg8x2 pf3 wgs0 cb2 -> 128x256x16 sg4x4 pf3 wgs0 cb2
                n1089 [knob] N=1 score=0.6601 best-subtree=0.6601 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca2 -> 256x256x64 sg8x4 pf2 wgs0 b
                n1144 [knob] N=5 score=0.9718 best-subtree=0.9718 knob cache_b on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb2 -> 128x256x16 sg4x4 pf3 wgs0 cb1
                  n1170 [knob] N=3 score=0.9245 best-subtree=0.9253 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf1 wgs0
                    n1398 [knob] N=1 score=0.8932 best-subtree=0.8932 knob wgs on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb1 -> 128x256x16 sg4x4 pf3 wgs224 cb1
                    n1404 [knob] N=1 score=0.9253 best-subtree=0.9253 knob barrier on k_grouped: 128x256x16 sg4x4 pf3 wgs0 cb1 -> 128x256x16 sg4x4 pf3 wgs0 be2 
                  n1279 [knob] N=1 score=0.2267 best-subtree=0.2267 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
            n1441 [knob] N=1 score=0.7600 best-subtree=0.7600 knob cache_pf on k_grouped: 128x128x16 sg4x2 pf3 wgs0 cb2 -> 128x128x16 sg4x2 pf3 wgs0 cb2
          n1221 [knob] N=1 score=0.6645 best-subtree=0.6645 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg16x4 pf3 wgs56 be
        n899 [knob] N=4 score=0.9413 best-subtree=0.9427 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg16x4 pf3 wgs56 cb2 g1
          n932 [knob] N=1 score=0.9175 best-subtree=0.9175 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
          n1006 [knob] N=2 score=0.9427 best-subtree=0.9427 knob prefetch on k_grouped: 256x256x16 sg16x4 pf3 wgs56 cb2 g128 -> 256x256x16 sg16x4 pf4 
            n1369 [knob] N=1 score=0.6356 best-subtree=0.6356 knob tile on k_grouped: 256x256x16 sg16x4 pf4 wgs56 cb2 g128 -> 256x64x16 sg16x1 pf4 wgs56
      n327 [knob] N=1 score=0.8620 best-subtree=0.8620 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg16x1 pf3 wgs0
      n493 [knob] N=9 score=0.9697 best-subtree=0.9697 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0
        n536 [knob] N=1 score=0.7287 best-subtree=0.7287 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n542 [knob] N=7 score=0.8038 best-subtree=0.8038 knob cache_a on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf2 wgs0 
          n693 [knob] N=3 score=0.7932 best-subtree=0.7932 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
            n928 [knob] N=1 score=0.7651 best-subtree=0.7651 knob wgs on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si ca3 cb2 -> 256x256x32 sg8x4 pf2 wgs11
            n1212 [knob] N=1 score=0.5799 best-subtree=0.5799 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n809 [knob] N=3 score=0.7847 best-subtree=0.7866 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n1035 [knob] N=1 score=0.7866 best-subtree=0.7866 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
            n1336 [knob] N=1 score=0.5933 best-subtree=0.5933 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg1x4 pf3 wgs0 be2 si
    n254 [knob] N=1 score=0.7615 best-subtree=0.7615 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n1480 [knob] N=26 score=0.9884 best-subtree=0.9982 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
      n1517 [knob] N=6 score=0.9519 best-subtree=0.9982 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 512x128x16 sg8x4 pf2 wgs0
        n1600 [knob] N=1 score=0.9042 best-subtree=0.9042 knob tile on k_grouped: 512x128x16 sg8x4 pf2 wgs0 -> 256x128x16 sg16x2 pf2 wgs0
        n1719 [knob] N=4 score=0.9437 best-subtree=0.9982 knob prefetch on k_grouped: 512x128x16 sg8x4 pf2 wgs0 -> 512x128x16 sg8x4 pf3 wgs0
          n2707v1 [llm] N=1 score=0.6584 best-subtree=0.6584 In the forward/dX kernels, the A/B loads for the next K step now go out before the DPAS wo
          n2707v2 [llm] N=1 score=0.9982 best-subtree=0.9982 grad_weight only (new knob kDualStore, set for k_grouped): the epilogue alternates its 8x3
          n2707v3 [llm] N=1 score=0.9848 best-subtree=0.9848 The grad_weight kernel gets the same device-side tail balancing the M-grouped kernels alre
      n1549 [knob] N=7 score=0.9725 best-subtree=0.9803 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
        n1554 [knob] N=2 score=0.9517 best-subtree=0.9517 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
          n1671 [knob] N=1 score=0.4899 best-subtree=0.4899 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
        n1633 [knob] N=4 score=0.9803 best-subtree=0.9803 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
          n1662 [knob] N=1 score=0.9587 best-subtree=0.9587 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n1752 [knob] N=2 score=0.9803 best-subtree=0.9803 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
            n1797 [knob] N=1 score=0.6855 best-subtree=0.6855 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
      n1847 [knob] N=12 score=0.9957 best-subtree=0.9971 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
        n1859 [knob] N=7 score=0.9971 best-subtree=0.9971 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1941v1 [llm] N=1 score=0.9895 best-subtree=0.9895 Both scheduler kernels now build a group table held in registers once at kernel start: eac
          n1941v2 [llm] N=1 score=0.9835 best-subtree=0.9835 In the M-grouped mainloop, when the barrier span is greater than 1, the loop is now unroll
          n1941v3 [llm] N=4 score=0.9945 best-subtree=0.9945 The K-grouped (grad_weight) kernel gets the same wave-tail split the M-grouped kernel alre
            n2454v1 [llm] N=1 score=0.9587 best-subtree=0.9587 In the grad_weight (K-grouped) mainloop, the transposed A operand for K tile k+1 is now lo
            n2454v2 [llm] N=1 score=0.9843 best-subtree=0.9843 The wave-tail split now picks S = 1, 2 or 4 to minimise ceil(S*rem/nwg)/S and deals the S*
            n2454v3 [llm] N=1 score=0.9844 best-subtree=0.9844 When there are at most 16 groups (all EP cases here), each sub-group lane reads its group'
        n1909 [knob] N=4 score=0.9551 best-subtree=0.9614 knob sg on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg4x8 pf4 wgs0
          n2194v1 [llm] N=1 score=0.9539 best-subtree=0.9539 The output store at the end of every tile now alternates between two separately built stor
          n2194v2 [llm] N=1 score=0.9588 best-subtree=0.9588 The grad_weight (K-grouped) kernel now gets the last-wave split the M-grouped kernel alrea
          n2194v3 [llm] N=1 score=0.9614 best-subtree=0.9614 In the M-grouped kernel (fwd/dX), each work-group now finds its last-wave sub-tile before 
  n001v1 [llm] N=70 score=0.9978 best-subtree=0.9996 The scheduler now reads `offs` into the sub-group's registers once per work-group when the
    n298 [knob] N=4 score=0.9330 best-subtree=0.9330 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
      n358 [knob] N=2 score=0.7776 best-subtree=0.7776 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
        n876 [knob] N=1 score=0.6966 best-subtree=0.6966 knob tile on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x128x16 sg16x2 pf3 wgs0 g12
      n415 [knob] N=1 score=0.5039 best-subtree=0.5039 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n301 [knob] N=1 score=0.6942 best-subtree=0.6942 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n328 [knob] N=42 score=0.9971 best-subtree=0.9996 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
      n360 [knob] N=4 score=0.9400 best-subtree=0.9400 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
        n408 [knob] N=2 score=0.9265 best-subtree=0.9265 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n2439 [knob] N=1 score=0.9163 best-subtree=0.9163 knob barrier on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be4 
        n1103 [knob] N=1 score=0.9257 best-subtree=0.9257 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x32 sg8x4 pf3 wgs0 ca2
      n390 [knob] N=13 score=0.9881 best-subtree=0.9881 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf3 wgs0 be4 
        n467 [knob] N=7 score=0.9851 best-subtree=0.9854 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 ca2 -> 256x256x16 sg8x4 pf3 wgs224 be
          n574 [knob] N=2 score=0.9418 best-subtree=0.9418 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
            n1377 [knob] N=1 score=0.6944 best-subtree=0.6944 knob grf on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x32 sg32x2 pf3 wgs56 be2 s
          n669 [knob] N=4 score=0.9854 best-subtree=0.9854 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n1046 [knob] N=2 score=0.9596 best-subtree=0.9596 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
              n1533 [knob] N=1 score=0.9535 best-subtree=0.9535 knob barrier on m_colB: 256x256x32 sg8x4 pf1 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be3 
            n1213 [knob] N=1 score=0.7004 best-subtree=0.7004 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs224 be4 ca2 -> 256x256x16 sg8x4 pf3 wgs
        n469 [knob] N=4 score=0.9574 best-subtree=0.9578 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 ca2 -> 256x256x16 sg8x4 pf3 wgs168 be
          n625 [knob] N=2 score=0.9578 best-subtree=0.9578 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs168 be4 ca2 -> 256x256x32 sg8x4 pf3 wgs1
            n2662 [knob] N=1 score=0.9543 best-subtree=0.9543 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n1287 [knob] N=1 score=0.7638 best-subtree=0.7638 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg1x8 pf3 wgs0 be2 si
        n2375 [knob] N=1 score=0.8237 best-subtree=0.8237 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 ca2 -> 64x128x16 sg4x2 pf3 wgs0 be4 
      n472 [knob] N=21 score=0.9385 best-subtree=0.9996 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg4x4 pf3 wgs0 be2 si
        n518 [knob] N=2 score=0.9451 best-subtree=0.9451 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1176 [knob] N=1 score=0.9122 best-subtree=0.9122 knob grf on m_colB: 256x128x32 sg4x4 pf3 wgs0 be2 si -> 256x128x32 sg16x4 pf3 wgs56 be2 si
        n714v1 [llm] N=7 score=0.9996 best-subtree=0.9996 The grad_weight (K-grouped) kernel now uses the same wave-tail split the forward/dX kernel
          n925 [knob] N=4 score=0.9661 best-subtree=0.9661 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg4x8 pf3 wgs0 ca2
            n1251 [knob] N=1 score=0.9297 best-subtree=0.9297 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
            n1432 [knob] N=2 score=0.9480 best-subtree=0.9480 knob cache_a on k_grouped: 256x256x16 sg4x8 pf3 wgs0 ca2 -> 256x256x16 sg4x8 pf3 wgs0
              n2500 [knob] N=1 score=0.6799 best-subtree=0.6799 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n998 [knob] N=2 score=0.9252 best-subtree=0.9252 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 128x128x16 sg4x2 pf3 wgs0 ca2
            n1581 [knob] N=1 score=0.8755 best-subtree=0.8755 knob tile_k on k_grouped: 128x128x16 sg4x2 pf3 wgs0 ca2 -> 128x128x32 sg4x2 pf3 wgs0 ca2
        n714v2 [llm] N=4 score=0.9554 best-subtree=0.9692 The grad_weight kernel now gives each work-group one contiguous block of ceil(total/56) ti
          n1135 [knob] N=2 score=0.9692 best-subtree=0.9692 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n2612 [knob] N=1 score=0.5022 best-subtree=0.5022 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n1335 [knob] N=1 score=0.8785 best-subtree=0.8785 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg8x4 pf3 wgs0 be2 si
        n714v3 [llm] N=7 score=0.9970 best-subtree=0.9970 In the forward/dX kernel, each work-group now works out its wave-tail sub-tile before its 
          n960 [knob] N=2 score=0.9354 best-subtree=0.9354 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x8 pf3 wgs0 be2 si
            n1629 [knob] N=1 score=0.9100 best-subtree=0.9100 knob wgs on m_colB: 128x256x32 sg4x8 pf3 wgs0 be2 si -> 128x256x32 sg4x8 pf3 wgs168 be2 si
          n1042 [knob] N=4 score=0.9773 best-subtree=0.9805 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
            n1254 [knob] N=1 score=0.9737 best-subtree=0.9737 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf3 wgs0 be2 
            n1482 [knob] N=2 score=0.9805 best-subtree=0.9805 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
              n2720 [knob] N=1 score=0.9742 best-subtree=0.9742 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
      n2837 [knob] N=3 score=0.9674 best-subtree=0.9674 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca2 -> 256x256x16 sg8x4 pf1 wgs0 ca2
        n2871 [knob] N=1 score=0.8021 best-subtree=0.8021 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
        n2944 [knob] N=1 score=0.9647 best-subtree=0.9647 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
    n1636 [knob] N=22 score=0.9872 best-subtree=0.9872 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
      n1687 [knob] N=4 score=0.9108 best-subtree=0.9108 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 128x256x32 sg4x4 pf3 wgs0 be4 si
        n1781 [knob] N=2 score=0.9105 best-subtree=0.9105 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
          n1998 [knob] N=1 score=0.8888 best-subtree=0.8888 knob tile on m_rowB: 128x256x32 sg4x4 pf3 wgs0 be4 si -> 256x128x32 sg8x2 pf3 wgs0 be4 si
        n1898 [knob] N=1 score=0.8784 best-subtree=0.8784 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
      n1735 [knob] N=6 score=0.9280 best-subtree=0.9288 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
        n1738 [knob] N=2 score=0.9177 best-subtree=0.9177 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1917 [knob] N=1 score=0.9169 best-subtree=0.9169 knob prefetch on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf4 wgs5
        n1833 [knob] N=3 score=0.9220 best-subtree=0.9288 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n1891 [knob] N=1 score=0.7714 best-subtree=0.7714 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
          n1946 [knob] N=1 score=0.9288 best-subtree=0.9288 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si cb1 -> 256x256x32 sg8x4 pf4 wgs0
      n2045 [knob] N=11 score=0.9808 best-subtree=0.9808 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n2101 [knob] N=5 score=0.9728 best-subtree=0.9728 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb2
          n2168 [knob] N=1 score=0.6378 best-subtree=0.6378 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si cb2 -> 256x64x32 sg8x1 pf3 wgs0 be4 
          n2264 [knob] N=3 score=0.7658 best-subtree=0.7658 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n2403 [knob] N=1 score=0.7450 best-subtree=0.7450 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 -> 256x256x16 sg8x4 pf3 wgs0 be4 
            n2791 [knob] N=1 score=0.7164 best-subtree=0.7164 knob barrier on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be4 
        n2137 [knob] N=5 score=0.9717 best-subtree=0.9717 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
          n2216 [knob] N=3 score=0.8930 best-subtree=0.8930 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
            n2557 [knob] N=1 score=0.8342 best-subtree=0.8342 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 128x256x32 sg4x4 pf3 wgs0 be2
            n2910 [knob] N=1 score=0.8849 best-subtree=0.8849 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0 ca2
          n2319 [knob] N=1 score=0.7301 best-subtree=0.7301 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
  n001v2 [llm] N=64 score=0.9985 best-subtree=0.9985 grad_weight (`KGroupedKernel`) now has the same device-side wave-tail split as the M-group
    n300 [knob] N=18 score=0.9926 best-subtree=0.9926 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
      n368 [knob] N=10 score=0.9876 best-subtree=0.9876 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n435 [knob] N=3 score=0.9652 best-subtree=0.9652 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs224 be2 s
          n1729 [knob] N=1 score=0.6826 best-subtree=0.6826 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n2518 [knob] N=1 score=0.9491 best-subtree=0.9491 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si0 -> 256x256x32 sg8x4 pf1 wgs22
        n441 [knob] N=6 score=0.9826 best-subtree=0.9867 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
          n497 [knob] N=3 score=0.9867 best-subtree=0.9867 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf4 wgs0 be
            n2085 [knob] N=1 score=0.7580 best-subtree=0.7580 knob tile_k on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n2793 [knob] N=1 score=0.7165 best-subtree=0.7165 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si0 -> 256x64x32 sg8x1 pf4 wgs0 be2 si0
          n1929 [knob] N=2 score=0.9845 best-subtree=0.9845 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg4x8 pf3 wgs0 be2 si0
            n2670 [knob] N=1 score=0.6634 best-subtree=0.6634 knob tile on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 64x128x32 sg2x2 pf4 wgs0 be2 si
      n404 [knob] N=2 score=0.9037 best-subtree=0.9037 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 128x256x32 sg4x8 pf3 wgs0
        n2197 [knob] N=1 score=0.7139 best-subtree=0.7139 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n546 [knob] N=5 score=0.9596 best-subtree=0.9596 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs168
        n555 [knob] N=1 score=0.7325 best-subtree=0.7325 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n602 [knob] N=3 score=0.9299 best-subtree=0.9299 knob sg on k_grouped: 256x256x32 sg8x4 pf3 wgs168 -> 256x256x32 sg4x8 pf3 wgs168
          n2347 [knob] N=1 score=0.7079 best-subtree=0.7079 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n2974 [knob] N=1 score=0.6816 best-subtree=0.6816 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
    n323 [knob] N=1 score=0.7695 best-subtree=0.7695 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n297v1 [llm] N=3 score=0.9284 best-subtree=0.9284 grad_weight (K-grouped) now loads one K tile ahead in registers. Right after K tile k is m
      n824 [knob] N=1 score=0.8745 best-subtree=0.8745 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0
      n1782 [knob] N=1 score=0.8668 best-subtree=0.8668 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs112
    n297v2 [llm] N=20 score=0.9960 best-subtree=0.9960 When there are 16 groups or fewer (all the MoE cases), each sub-group lane now keeps one g
      n647 [knob] N=3 score=0.9040 best-subtree=0.9040 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n983 [knob] N=1 score=0.8994 best-subtree=0.8994 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n2630 [knob] N=1 score=0.7368 best-subtree=0.7368 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg4x8 pf3 wgs0
      n742 [knob] N=15 score=0.9394 best-subtree=0.9659 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
        n788 [knob] N=1 score=0.8608 best-subtree=0.8608 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0
        n874 [knob] N=10 score=0.9526 best-subtree=0.9659 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs11
          n921 [knob] N=2 score=0.9121 best-subtree=0.9121 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
            n2882 [knob] N=1 score=0.8831 best-subtree=0.8831 knob sg on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 128x256x16 sg2x8 pf3 wgs0
          n1325v1 [llm] N=4 score=0.9659 best-subtree=0.9659 In `gemm_tile`, the split barrier opened by the last K step is now closed after the epilog
            n1879 [knob] N=1 score=0.9109 best-subtree=0.9109 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
            n2142 [knob] N=2 score=0.9440 best-subtree=0.9440 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n2243 [knob] N=1 score=0.9299 best-subtree=0.9299 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
          n1325v2 [llm] N=2 score=0.9464 best-subtree=0.9464 When the last N tile column is at most half full (N=1408 = 5.5 x 256), the scheduler now m
            n2030 [knob] N=1 score=0.6144 best-subtree=0.6144 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si0 -> 256x256x64 sg8x4 pf2 wgs112 
          n1325v3 [llm] N=1 score=0.8988 best-subtree=0.8988 For M-grouped kernels, a group's partial last row tile with at most 192 rows now runs as 1
        n2353 [knob] N=3 score=0.9265 best-subtree=0.9265 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
          n2456 [knob] N=1 score=0.7217 best-subtree=0.7217 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n2780 [knob] N=1 score=0.2182 best-subtree=0.2182 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs112 
      n1886 [knob] N=1 score=0.2370 best-subtree=0.2370 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n297v3 [llm] N=21 score=0.9852 best-subtree=0.9967 For forward and grad_input (M-grouped), the main loop is split in two. While the tile's ow
      n691 [knob] N=18 score=0.9671 best-subtree=0.9967 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n871 [knob] N=4 score=0.9588 best-subtree=0.9588 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
          n1535 [knob] N=2 score=0.9264 best-subtree=0.9264 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
            n2922 [knob] N=1 score=0.8828 best-subtree=0.8828 knob tile on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 512x128x32 sg16x2 pf4 wgs0 be2 si
          n1973 [knob] N=1 score=0.6932 best-subtree=0.6932 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x64 sg8x4 pf2 wgs224 b
        n978 [knob] N=9 score=0.9597 best-subtree=0.9967 knob wgs on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs168 be2 si
          n1024v1 [llm] N=2 score=0.9848 best-subtree=0.9848 The M-grouped kernel now builds a per-group tile table once at kernel start when there are
            n2088 [knob] N=1 score=0.9752 best-subtree=0.9752 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
          n1024v2 [llm] N=3 score=0.9873 best-subtree=0.9873 A new grad_weight-only store, XE_STORE_2D_FRESH, builds a separate address payload for eac
            n1677 [knob] N=1 score=0.9827 best-subtree=0.9827 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
            n2834 [knob] N=1 score=0.9840 best-subtree=0.9840 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
          n1024v3 [llm] N=3 score=0.9967 best-subtree=0.9967 The peeled steady-state mainloop (forward and grad_input) now keeps the inner loop over a 
            n1616 [knob] N=1 score=0.9813 best-subtree=0.9813 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
            n2724 [knob] N=1 score=0.9695 best-subtree=0.9695 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
        n2202 [knob] N=4 score=0.9681 best-subtree=0.9681 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
          n2297 [knob] N=1 score=0.5789 best-subtree=0.5789 knob grf on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg16x4 pf4 wgs56 be2 si
          n2396 [knob] N=2 score=0.9593 best-subtree=0.9593 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be4
            n2578 [knob] N=1 score=0.7193 best-subtree=0.7193 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si0 -> 256x256x64 sg8x4 pf2 wgs0 be4 
      n743 [knob] N=1 score=0.7035 best-subtree=0.7035 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
      n1826 [knob] N=1 score=0.6221 best-subtree=0.6221 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
  n001v3 [llm] N=56 score=0.9896 best-subtree=1.0016 For the M-grouped kinds (barrier span above 1, long K), the K mainloop is split into a ste
    n302 [knob] N=4 score=0.9359 best-subtree=0.9359 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
      n377 [knob] N=1 score=0.5162 best-subtree=0.5162 knob cache_b on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs56
      n764 [knob] N=2 score=0.5799 best-subtree=0.5799 knob tile on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 64x128x16 sg4x2 pf3 wgs56 g128
        n1316 [knob] N=1 score=0.5239 best-subtree=0.5239 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be2 si
    n299 [knob] N=19 score=0.9537 best-subtree=0.9987 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
      n338 [knob] N=4 score=0.9605 best-subtree=0.9646 knob prefetch on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf2 wgs0
        n702 [knob] N=2 score=0.9646 best-subtree=0.9646 knob cache_a on k_grouped: 256x256x16 sg4x8 pf2 wgs0 -> 256x256x16 sg4x8 pf2 wgs0 ca2
          n1356 [knob] N=1 score=0.9623 best-subtree=0.9623 knob prefetch on k_grouped: 256x256x16 sg4x8 pf2 wgs0 ca2 -> 256x256x16 sg4x8 pf4 wgs0 ca2
        n929 [knob] N=1 score=0.4676 best-subtree=0.4676 knob tile_k on k_grouped: 256x256x16 sg4x8 pf2 wgs0 -> 256x256x64 sg4x8 pf2 wgs0
      n413 [knob] N=8 score=0.9443 best-subtree=0.9987 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
        n796 [knob] N=1 score=0.9397 best-subtree=0.9397 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n1651v1 [llm] N=1 score=0.9951 best-subtree=0.9951 The grad_weight (K-grouped) kernel now uses the same on-device split of the last partial w
        n1651v2 [llm] N=1 score=0.9966 best-subtree=0.9966 The K mainloop goes back to the production single loop, removing the steady-state/tail spl
        n1651v3 [llm] N=4 score=0.9987 best-subtree=0.9987 The two-store-chain epilogue for grad_weight is reverted because each sub-group's whole ou
          n2019v1 [llm] N=1 score=0.9935 best-subtree=0.9935 The grad_weight (k_grouped) kernel now gets the same device-side wave-tail split the M-gro
          n2019v2 [llm] N=1 score=0.6034 best-subtree=0.6034 The M-grouped kinds get a register double-buffered mainloop (new Cfg `kRegPipe`, set throu
          n2019v3 [llm] N=1 score=0.9969 best-subtree=0.9969 m_colB and k_grouped get a compile-time option (`kNTailHalf`, set in their "extra") so tha
      n2409v1 [llm] N=1 score=0.9304 best-subtree=0.9304 The scheduler now reads the group table once per kernel: when there are at most 16 groups 
      n2409v2 [llm] N=1 score=0.9575 best-subtree=0.9575 In the M-grouped kernel (forward and dX), the first tile is located and its first prefetch
      n2409v3 [llm] N=4 score=0.9578 best-subtree=0.9578 A new Cfg member, `kKTailSplit` (enabled through the k_grouped `extra` key in configs.json
        n2705v1 [llm] N=1 score=0.9372 best-subtree=0.9372 The output store at the end of each tile now uses two separate address headers and alterna
        n2705v2 [llm] N=1 score=0.9501 best-subtree=0.9501 The prefetch pipeline now carries on into the smaller sub-tiles that the last partial wave
        n2705v3 [llm] N=1 score=0.9566 best-subtree=0.9566 The kernel start-up now reads `offs` once, in a new `Scheduler::locate_count`, to both cou
    n331 [knob] N=31 score=0.9865 best-subtree=1.0016 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n373 [knob] N=28 score=0.9924 best-subtree=1.0016 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
        n498 [knob] N=1 score=0.7725 best-subtree=0.7725 knob grf on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg16x4 pf2 wgs56 be2 si
        n541 [knob] N=10 score=0.9886 best-subtree=0.9886 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
          n589 [knob] N=6 score=0.9854 best-subtree=0.9854 knob cache_b on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 
            n729 [knob] N=2 score=0.9512 best-subtree=0.9512 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si cb2 -> 128x256x32 sg4x4 pf2 wgs0 be2
              n1437 [knob] N=1 score=0.9188 best-subtree=0.9188 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n832 [knob] N=3 score=0.9562 best-subtree=0.9678 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
              n877 [knob] N=1 score=0.9376 best-subtree=0.9376 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 128x256x16 sg4x4 pf1 wgs0
              n1584 [knob] N=1 score=0.9678 best-subtree=0.9678 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 be3
          n653 [knob] N=3 score=0.9570 best-subtree=0.9638 knob wgs on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs168 be2 si
            n793 [knob] N=1 score=0.9638 best-subtree=0.9638 knob prefetch on m_colB: 256x256x32 sg8x4 pf2 wgs168 be2 si -> 256x256x32 sg8x4 pf3 wgs168
            n926 [knob] N=1 score=0.9459 best-subtree=0.9459 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs224
        n956 [knob] N=16 score=0.9939 best-subtree=1.0016 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
          n999 [knob] N=5 score=0.9929 best-subtree=0.9929 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
            n1085 [knob] N=2 score=0.9862 best-subtree=0.9862 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf4 wgs0 be3
              n1208 [knob] N=1 score=0.5850 best-subtree=0.5850 knob tile_k on m_rowB: 256x256x32 sg4x8 pf4 wgs0 be3 si -> 256x256x64 sg4x8 pf2 wgs0 be3 s
            n1180 [knob] N=2 score=0.9558 best-subtree=0.9558 knob wgs on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs168 be2 si
              n1611 [knob] N=1 score=0.9296 best-subtree=0.9296 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 512x128x32 sg8x4 pf3 wgs0 be3 si
          n1033 [knob] N=6 score=0.9953 best-subtree=1.0016 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf2 wgs0 be3
            n1078 [knob] N=1 score=0.9349 best-subtree=0.9349 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
            n1129 [knob] N=4 score=1.0016 best-subtree=1.0016 knob barrier on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be1 
              n1184 [knob] N=2 score=0.9420 best-subtree=0.9420 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x8 pf3 wgs56 g128
                n1265 [knob] N=1 score=0.7170 best-subtree=0.7170 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be3 si -> 64x128x32 sg2x2 pf2 wgs0 be3 si
              n1259 [knob] N=1 score=0.5813 best-subtree=0.5813 knob tile_k on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be3 si -> 256x256x64 sg4x8 pf2 wgs0 be3 s
          n1383 [knob] N=4 score=0.9840 best-subtree=0.9840 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be
            n1430 [knob] N=1 score=0.9675 best-subtree=0.9675 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si0 -> 256x256x32 sg4x8 pf3 wgs112 be3 s
            n1497 [knob] N=2 score=0.9807 best-subtree=0.9807 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si0 -> 256x256x32 sg4x8 pf2 wgs0 be
              n1540 [knob] N=1 score=0.7537 best-subtree=0.7537 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be3 si0 -> 64x128x32 sg2x2 pf2 wgs0 be3 si0
      n459 [knob] N=1 score=0.8443 best-subtree=0.8443 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x128x16 sg2x2 pf3 wgs0
      n662 [knob] N=1 score=0.6727 best-subtree=0.6727 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x64 sg8x4 pf2 wgs0 be3 s
    n1443 [knob] N=1 score=0.6879 best-subtree=0.6879 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
  n006v1 [llm] N=74 score=0.9990 best-subtree=1.0029 The grad_weight (K-grouped) kernel now splits its last partial wave the same way the M-gro
    n308 [knob] N=2 score=0.6936 best-subtree=0.6936 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n361 [knob] N=1 score=0.6207 best-subtree=0.6207 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb3 -> 256x128x32 sg8x2 pf3 wgs0 be2
    n320 [knob] N=33 score=0.9895 best-subtree=1.0009 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n424 [knob] N=2 score=0.8783 best-subtree=0.8783 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
        n2706 [knob] N=1 score=0.2183 best-subtree=0.2183 knob cache_b on m_rowB: 256x256x32 sg8x8 pf3 wgs56 be2 si g128 -> 256x256x32 sg8x8 pf3 wgs
      n468 [knob] N=22 score=0.9988 best-subtree=1.0009 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb1
        n538 [knob] N=2 score=0.9172 best-subtree=0.9172 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
          n1674 [knob] N=1 score=0.9159 best-subtree=0.9159 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf3 wgs0 ca1 
        n596 [knob] N=9 score=0.9943 best-subtree=0.9970 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf2 wgs0 cb1
          n680 [knob] N=7 score=0.9970 best-subtree=0.9970 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cb1 -> 256x256x16 sg8x4 pf2 wgs0 ca2 
            n781 [knob] N=1 score=0.7897 best-subtree=0.7897 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 64x256x32 sg2x4 pf3 wgs0 be2 
            n873 [knob] N=5 score=0.9875 best-subtree=0.9875 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 ca2 cb1 -> 256x256x16 sg8x4 pf2 wgs224 ca
              n971 [knob] N=2 score=0.9645 best-subtree=0.9645 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
                n2979 [knob] N=1 score=0.9309 best-subtree=0.9309 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs224 ca2 cb1 -> 256x256x16 sg8x4 pf1 wg
              n1032 [knob] N=2 score=0.9798 best-subtree=0.9798 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs224 ca2 cb1 -> 256x256x16 sg8x4 pf3 wg
                n1728 [knob] N=1 score=0.9330 best-subtree=0.9330 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x128x32 sg8x4 pf3 wgs0 be2
          n745 [knob] N=1 score=0.8096 best-subtree=0.8096 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
        n1945 [knob] N=10 score=1.0009 best-subtree=1.0009 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs0 
          n2007 [knob] N=7 score=0.8057 best-subtree=0.8057 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x64 sg8x4 pf2 wgs0 b
            n2162 [knob] N=3 score=0.7497 best-subtree=0.7497 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs0 be2 si
              n2506 [knob] N=1 score=0.6948 best-subtree=0.6948 knob barrier on m_colB: 256x256x64 sg8x4 pf2 wgs0 be1 si cb2 -> 256x256x64 sg8x4 pf2 wgs0 
              n2925 [knob] N=1 score=0.5794 best-subtree=0.5794 knob grf on m_rowB: 256x128x32 sg16x2 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs112 be2 
            n2346 [knob] N=3 score=0.7525 best-subtree=0.7525 knob tile on m_colB: 256x256x64 sg8x4 pf2 wgs0 be1 si cb2 -> 512x128x64 sg16x2 pf2 wgs0 be
              n2400 [knob] N=1 score=0.5867 best-subtree=0.5867 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg1x4 pf3 wgs0 be2 si
              n2813 [knob] N=1 score=0.7257 best-subtree=0.7257 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf2 wgs0 cb1
          n2057 [knob] N=2 score=0.7579 best-subtree=0.7579 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n2874 [knob] N=1 score=0.7545 best-subtree=0.7545 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si cb2 -> 256x256x32 sg4x8 pf3 wgs0 be1 s
      n1136 [knob] N=8 score=0.9758 best-subtree=0.9758 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x256x32 sg8x4 pf3 wgs224 be
        n1226 [knob] N=1 score=0.6570 best-subtree=0.6570 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
        n1327 [knob] N=6 score=0.9328 best-subtree=0.9328 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
          n1375 [knob] N=4 score=0.9309 best-subtree=0.9309 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n1819 [knob] N=2 score=0.8750 best-subtree=0.8794 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si cb2 -> 256x256x32 sg8x4 pf1 wg
              n2620 [knob] N=1 score=0.8794 best-subtree=0.8794 knob prefetch on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf1 wgs0
            n2242 [knob] N=1 score=0.8222 best-subtree=0.8222 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 64x128x16 sg2x2 pf3 wgs0
          n1433 [knob] N=1 score=0.8820 best-subtree=0.8820 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si cb2 -> 128x256x32 sg4x8 pf3 wgs224
    n305 [knob] N=36 score=1.0029 best-subtree=1.0029 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
      n379 [knob] N=1 score=0.7546 best-subtree=0.7546 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n439 [knob] N=23 score=0.9786 best-subtree=1.0003 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n505 [knob] N=5 score=0.9745 best-subtree=0.9745 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n656 [knob] N=3 score=0.6876 best-subtree=0.6934 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
            n1285 [knob] N=1 score=0.6181 best-subtree=0.6181 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x8 pf3 wgs56 be4 si 
            n2442 [knob] N=1 score=0.6934 best-subtree=0.6934 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf2 wgs0 be4
          n975 [knob] N=1 score=0.5447 best-subtree=0.5447 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
        n560 [knob] N=7 score=0.9899 best-subtree=0.9899 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be3 
          n611 [knob] N=2 score=0.9328 best-subtree=0.9613 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n2395 [knob] N=1 score=0.9613 best-subtree=0.9613 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n933 [knob] N=4 score=0.9770 best-subtree=0.9876 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf1 wgs0 be1
            n1082 [knob] N=2 score=0.9876 best-subtree=0.9876 knob prefetch on m_rowB: 256x256x32 sg8x4 pf1 wgs0 be1 si -> 256x256x32 sg8x4 pf4 wgs0 be1
              n1334 [knob] N=1 score=0.9698 best-subtree=0.9698 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
            n1179 [knob] N=1 score=0.9573 best-subtree=0.9573 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
        n1485 [knob] N=10 score=1.0003 best-subtree=1.0003 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1 si
          n1529 [knob] N=8 score=0.9698 best-subtree=0.9726 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
            n1771 [knob] N=4 score=0.9726 best-subtree=0.9726 knob sg on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 si
              n1907 [knob] N=1 score=0.7761 best-subtree=0.7761 knob cache_b on m_colB: 256x256x32 sg4x8 pf4 wgs0 be2 si -> 256x256x32 sg4x8 pf4 wgs0 be2 
              n2214 [knob] N=2 score=0.9464 best-subtree=0.9464 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf2 wgs0 be1
                n2560 [knob] N=1 score=0.9119 best-subtree=0.9119 knob tile on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 128x128x16 sg4x2 pf1 wgs0
            n1868 [knob] N=3 score=0.9721 best-subtree=0.9721 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
              n2116 [knob] N=1 score=0.7193 best-subtree=0.7193 knob cache_b on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 cb3
              n2296 [knob] N=1 score=0.9683 best-subtree=0.9683 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 ca1
          n1718 [knob] N=1 score=0.5247 best-subtree=0.5247 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
      n709 [knob] N=11 score=0.9584 best-subtree=0.9945 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n839 [knob] N=2 score=0.9458 best-subtree=0.9458 knob prefetch on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf2 wgs0
          n1427 [knob] N=1 score=0.9172 best-subtree=0.9172 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
        n880 [knob] N=8 score=0.9578 best-subtree=0.9945 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1141 [knob] N=1 score=0.7723 best-subtree=0.7723 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x64x32 sg8x1 pf3 wgs0 be1 si
          n2610 [knob] N=6 score=0.9875 best-subtree=0.9945 knob sg on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0
            n2655 [knob] N=3 score=0.9861 best-subtree=0.9945 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
              n2822 [knob] N=1 score=0.9945 best-subtree=0.9945 knob sg on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 be2 s
              n2973 [knob] N=1 score=0.9640 best-subtree=0.9640 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf1 wgs0 be1
            n2752 [knob] N=2 score=0.9778 best-subtree=0.9805 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be4
              n2916 [knob] N=1 score=0.9805 best-subtree=0.9805 knob sg on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
    n1575 [knob] N=2 score=0.9013 best-subtree=0.9013 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg2x4 pf3 wgs0
      n1621 [knob] N=1 score=0.8753 best-subtree=0.8753 knob prefetch on k_grouped: 64x256x16 sg2x4 pf3 wgs0 -> 64x256x16 sg2x4 pf2 wgs0
  n006v2 [llm] N=31 score=0.9174 best-subtree=0.9973 The grad_weight mainloop now software-pipelines its loads (a new `kPipeLoads` flag, set on
    n329 [knob] N=28 score=0.8863 best-subtree=0.9973 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
      n337 [knob] N=19 score=0.8758 best-subtree=0.9973 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
        n378 [knob] N=1 score=0.5595 best-subtree=0.5595 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x8 pf3 wgs56 g128
        n763 [knob] N=16 score=0.8170 best-subtree=0.9973 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
          n1038 [knob] N=1 score=0.6630 best-subtree=0.6630 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
          n1191 [knob] N=13 score=0.8741 best-subtree=0.9973 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be3 si -> 256x256x32 sg4x8 pf3 wgs224 be3 s
            n1477 [knob] N=1 score=0.8020 best-subtree=0.8020 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be3 si -> 128x256x32 sg4x4 pf3 wgs224 be3
            n1748 [knob] N=10 score=0.9224 best-subtree=0.9973 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
              n1873 [knob] N=1 score=0.9029 best-subtree=0.9029 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be3 si -> 256x256x32 sg8x4 pf3 wgs224 be3 s
              n2223v1 [llm] N=1 score=0.9200 best-subtree=0.9200 The scheduler now keeps a small group table in registers when there are at most 16 groups,
              n2223v2 [llm] N=1 score=0.9120 best-subtree=0.9120 With 224 work-groups, m_rowB never used the wave-tail split, because its check compares th
              n2223v3 [llm] N=6 score=0.9823 best-subtree=0.9973 grad_weight gets its own `kKTailSplit` path in the K-grouped kernel, a port of the forward
                n2572 [knob] N=1 score=0.7613 best-subtree=0.7613 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
                n2627 [knob] N=4 score=0.9937 best-subtree=0.9973 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
                  n2668 [knob] N=1 score=0.9796 best-subtree=0.9796 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
                  n2731 [knob] N=2 score=0.9973 best-subtree=0.9973 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
                    n2849 [knob] N=1 score=0.9286 best-subtree=0.9286 knob grf on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg16x4 pf4 wgs56 g128
            n2808 [knob] N=1 score=0.8740 best-subtree=0.8740 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be3 si -> 256x256x32 sg4x8 pf2 wgs224
          n2641 [knob] N=1 score=0.8238 best-subtree=0.8238 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n2540 [knob] N=1 score=0.6861 best-subtree=0.6861 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg16x2 pf3 wgs0
      n339 [knob] N=1 score=0.6355 best-subtree=0.6355 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
      n2536v1 [llm] N=3 score=0.9972 best-subtree=0.9972 The grad_weight kernel (`KGroupedKernel`) now uses the same device-side wave-tail split th
        n2896 [knob] N=1 score=0.9965 best-subtree=0.9965 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
        n2961 [knob] N=1 score=0.9720 best-subtree=0.9720 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
      n2536v2 [llm] N=2 score=0.9872 best-subtree=0.9872 The M-grouped kinds get a new `kSgSwizzle` flag that relabels which 32x64 accumulator slab
        n2902 [knob] N=1 score=0.7938 best-subtree=0.7938 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n2536v3 [llm] N=2 score=0.9794 best-subtree=0.9924 The M-grouped kinds get a new `kTailPrefetch` flag. A work-group's tail sub-tile is now lo
        n2958 [knob] N=1 score=0.9924 best-subtree=0.9924 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
    n307 [knob] N=1 score=0.6443 best-subtree=0.6443 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
    n1755 [knob] N=1 score=0.7591 best-subtree=0.7591 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
  n006v3 [llm] N=68 score=0.9951 best-subtree=1.0018 Two prefetch-timing changes in the M-grouped kernel's scheduler. Each work-group now finds
    n306 [knob] N=43 score=0.9558 best-subtree=1.0018 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
      n335 [knob] N=2 score=0.9091 best-subtree=0.9091 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
        n1457 [knob] N=1 score=0.4936 best-subtree=0.4936 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs112 
      n310v1 [llm] N=11 score=0.9891 best-subtree=0.9891 In the M-grouped (forward / dX) mainloop, the prefetch for K tile k+3 (or the next tile's 
        n699 [knob] N=9 score=0.9590 best-subtree=0.9590 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
          n1058 [knob] N=7 score=0.9493 best-subtree=0.9493 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
            n1587 [knob] N=1 score=0.4521 best-subtree=0.4521 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs112 
            n1854 [knob] N=5 score=0.5922 best-subtree=0.7039 knob tile_k on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
              n2111 [knob] N=3 score=0.6106 best-subtree=0.7039 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
                n2660 [knob] N=1 score=0.7039 best-subtree=0.7039 knob cache_pf on k_grouped: 256x256x64 sg8x4 pf2 wgs0 -> 256x256x64 sg8x4 pf2 wgs0 cp1
                n2894 [knob] N=1 score=0.4277 best-subtree=0.4277 knob tile on k_grouped: 256x256x64 sg8x4 pf2 wgs0 -> 256x128x64 sg4x4 pf2 wgs0
              n2340 [knob] N=1 score=0.6106 best-subtree=0.6106 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf1 wgs112
          n1291 [knob] N=1 score=0.6156 best-subtree=0.6156 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 64x256x32 sg2x4 pf3 wgs112 be2 
        n864 [knob] N=1 score=0.7022 best-subtree=0.7022 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb3
      n310v2 [llm] N=18 score=1.0018 best-subtree=1.0018 The K-grouped (grad_weight) kernel now gets the same on-device wave-tail split the M-group
        n562 [knob] N=1 score=0.6896 best-subtree=0.6896 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n721 [knob] N=12 score=0.9981 best-subtree=1.0007 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
          n886 [knob] N=6 score=0.9969 best-subtree=1.0007 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0 be4
            n1139 [knob] N=4 score=1.0007 best-subtree=1.0007 knob barrier on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be4 -> 256x256x32 sg8x4 pf3 wgs0 be3
              n1914 [knob] N=1 score=0.8219 best-subtree=0.8219 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
              n1968 [knob] N=2 score=0.9902 best-subtree=0.9902 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 be3 -> 256x256x32 sg8x4 pf4 wgs0 be3
                n2699 [knob] N=1 score=0.8512 best-subtree=0.8512 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
            n1511 [knob] N=1 score=0.7119 best-subtree=0.7119 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n1009 [knob] N=4 score=0.9874 best-subtree=0.9874 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n1349 [knob] N=1 score=0.8325 best-subtree=0.8325 knob tile on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 128x128x32 sg4x2 pf3 wgs0
            n1637 [knob] N=2 score=0.8344 best-subtree=0.8344 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
              n2568 [knob] N=1 score=0.5412 best-subtree=0.5412 knob grf on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x8 pf3 wgs56 g128
          n2929 [knob] N=1 score=0.9855 best-subtree=0.9855 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n2156 [knob] N=4 score=0.9573 best-subtree=0.9573 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
          n2286 [knob] N=2 score=0.9524 best-subtree=0.9524 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
            n2841 [knob] N=1 score=0.2374 best-subtree=0.2374 knob cache_b on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 
          n2447 [knob] N=1 score=0.2240 best-subtree=0.2240 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n310v3 [llm] N=11 score=0.9899 best-subtree=0.9899 The K-grouped mainloop now picks its barrier span at runtime from the tile's K-tile count.
        n632 [knob] N=1 score=0.5703 best-subtree=0.5703 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
        n783 [knob] N=9 score=0.6922 best-subtree=0.8063 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
          n938 [knob] N=2 score=0.7611 best-subtree=0.7611 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
            n1557 [knob] N=1 score=0.6830 best-subtree=0.6830 knob sg on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg4x8 pf2 wgs0
          n1186 [knob] N=6 score=0.7576 best-subtree=0.8063 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n1818 [knob] N=4 score=0.8063 best-subtree=0.8063 knob sg on m_rowB: 64x256x32 sg2x4 pf3 wgs0 be2 si -> 64x256x32 sg4x8 pf3 wgs0 be2 si
              n2237 [knob] N=2 score=0.7695 best-subtree=0.7981 knob grf on m_rowB: 64x256x32 sg4x8 pf3 wgs0 be2 si -> 64x256x32 sg4x8 pf3 wgs112 be2 si g
                n2743 [knob] N=1 score=0.7981 best-subtree=0.7981 knob skip_idle on m_rowB: 64x256x32 sg4x8 pf3 wgs112 be2 si g128 -> 64x256x32 sg4x8 pf3 wg
              n2516 [knob] N=1 score=0.7443 best-subtree=0.7443 knob cache_pf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n2075 [knob] N=1 score=0.7447 best-subtree=0.7447 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
    n309 [knob] N=1 score=0.8239 best-subtree=0.8239 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x128x16 sg4x2 pf3 wgs0
    n367 [knob] N=20 score=0.9765 best-subtree=0.9866 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
      n410 [knob] N=8 score=0.9834 best-subtree=0.9864 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf1 wgs0
        n530 [knob] N=3 score=0.9855 best-subtree=0.9855 knob barrier on k_grouped: 256x256x32 sg8x4 pf1 wgs0 -> 256x256x32 sg8x4 pf1 wgs0 be2
          n964 [knob] N=1 score=0.9080 best-subtree=0.9080 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
          n1244 [knob] N=1 score=0.6953 best-subtree=0.6953 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n601 [knob] N=4 score=0.9864 best-subtree=0.9864 knob barrier on k_grouped: 256x256x32 sg8x4 pf1 wgs0 -> 256x256x32 sg8x4 pf1 wgs0 be4
          n666 [knob] N=2 score=0.9500 best-subtree=0.9500 knob sg on k_grouped: 256x256x32 sg8x4 pf1 wgs0 be4 -> 256x256x32 sg4x8 pf1 wgs0 be4
            n1394 [knob] N=1 score=0.7879 best-subtree=0.7879 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n1091 [knob] N=1 score=0.7630 best-subtree=0.7630 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n481 [knob] N=3 score=0.9309 best-subtree=0.9309 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
        n826 [knob] N=1 score=0.7239 best-subtree=0.7239 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n2983 [knob] N=1 score=0.6129 best-subtree=0.6129 knob tile_k on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
      n1518 [knob] N=8 score=0.9840 best-subtree=0.9866 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n1689 [knob] N=3 score=0.9853 best-subtree=0.9853 knob skip_idle on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be
          n2206 [knob] N=1 score=0.8962 best-subtree=0.8962 knob cache_pf on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0 cp1
          n2611 [knob] N=1 score=0.8362 best-subtree=0.8362 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
        n1896 [knob] N=4 score=0.9866 best-subtree=0.9866 knob prefetch on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf4 wgs0
          n2105 [knob] N=2 score=0.9841 best-subtree=0.9841 knob prefetch on k_grouped: 256x256x32 sg8x4 pf4 wgs0 -> 256x256x32 sg8x4 pf1 wgs0
            n2798 [knob] N=1 score=0.6919 best-subtree=0.6919 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
          n2387 [knob] N=1 score=0.9792 best-subtree=0.9792 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
    n1727 [knob] N=3 score=0.9100 best-subtree=0.9100 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be2 si
      n1768 [knob] N=1 score=0.8567 best-subtree=0.8567 knob barrier on m_colB: 64x256x32 sg2x8 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be3 si
      n2029 [knob] N=1 score=0.8715 best-subtree=0.8715 knob cache_b on m_colB: 64x256x32 sg2x8 pf3 wgs0 be2 si -> 64x256x32 sg2x8 pf3 wgs0 be2 si
  n003v1 [llm] N=90 score=0.9765 best-subtree=1.0101 In the shared mainloop I split the K loop into two parts. A branch-free part runs whole ba
    n395 [knob] N=17 score=0.9730 best-subtree=0.9968 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
      n423 [knob] N=6 score=0.9957 best-subtree=0.9957 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n737 [knob] N=1 score=0.5146 best-subtree=0.5146 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
        n806 [knob] N=4 score=0.7149 best-subtree=0.7149 knob tile_k on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
          n1415 [knob] N=1 score=0.6330 best-subtree=0.6330 knob prefetch on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf3 wgs0 be2
          n1617 [knob] N=2 score=0.6486 best-subtree=0.6501 knob tile on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x128x64 sg8x2 pf2 wgs0 be2 si
            n2280 [knob] N=1 score=0.6501 best-subtree=0.6501 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 128x256x16 sg4x4 pf2 wgs0
      n480 [knob] N=7 score=0.9968 best-subtree=0.9968 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n529 [knob] N=4 score=0.9842 best-subtree=0.9844 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf2 wgs0 be2
          n1358 [knob] N=1 score=0.9323 best-subtree=0.9323 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg4x4 pf3 wgs0 be2 si
          n2113 [knob] N=2 score=0.9844 best-subtree=0.9844 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
            n2802 [knob] N=1 score=0.8665 best-subtree=0.8665 knob tile on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si -> 64x256x32 sg2x8 pf2 wgs0 be2 si
        n803 [knob] N=2 score=0.9591 best-subtree=0.9591 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs168
          n1562 [knob] N=1 score=0.3589 best-subtree=0.3589 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n1763 [knob] N=3 score=0.9529 best-subtree=0.9529 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
        n1944 [knob] N=1 score=0.6706 best-subtree=0.6706 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n2613 [knob] N=1 score=0.5449 best-subtree=0.5449 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
    n567 [knob] N=10 score=0.9783 best-subtree=0.9783 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb1
      n604 [knob] N=4 score=0.9771 best-subtree=0.9771 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n1305 [knob] N=1 score=0.5861 best-subtree=0.5861 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n1705 [knob] N=2 score=0.9553 best-subtree=0.9553 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg4x8 pf3 wgs0 cb1
          n2365 [knob] N=1 score=0.8826 best-subtree=0.8826 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 256x128x32 sg16x2 pf3 wgs0 be
      n681 [knob] N=5 score=0.9782 best-subtree=0.9782 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
        n777 [knob] N=2 score=0.9720 best-subtree=0.9720 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n2056 [knob] N=1 score=0.7598 best-subtree=0.7598 knob tile on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 64x128x32 sg2x2 pf2 wgs0 be2 si
        n1479 [knob] N=2 score=0.9570 best-subtree=0.9570 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf1 wgs0 cb1
          n2954 [knob] N=1 score=0.9187 best-subtree=0.9187 knob sg on k_grouped: 256x256x16 sg8x4 pf1 wgs0 cb1 -> 256x256x16 sg4x8 pf1 wgs0 cb1
    n392v1 [llm] N=18 score=0.9964 best-subtree=0.9969 Reverted the parent's split steady-state K loop, which regressed M-grouped ops by about 2.
      n853 [knob] N=3 score=0.9490 best-subtree=0.9490 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
        n1192 [knob] N=1 score=0.9376 best-subtree=0.9376 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
        n1678 [knob] N=1 score=0.9424 best-subtree=0.9424 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
      n924 [knob] N=13 score=0.9919 best-subtree=0.9969 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb1
        n977 [knob] N=9 score=0.9819 best-subtree=0.9969 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb1 -> 256x256x16 sg8x4 pf3 wgs0 be3 
          n1202 [knob] N=1 score=0.3972 best-subtree=0.3972 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb1 -> 256x256x16 sg8x4 pf3 wgs0 
          n1362 [knob] N=7 score=0.9898 best-subtree=0.9969 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n1573 [knob] N=3 score=0.9818 best-subtree=0.9855 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
              n2160 [knob] N=1 score=0.9855 best-subtree=0.9855 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb1 -> 256x256x32 sg8x4 pf3 wgs0 b
              n2990 [knob] N=1 score=0.9641 best-subtree=0.9641 knob barrier on m_rowB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be4 
            n2000 [knob] N=3 score=0.9809 best-subtree=0.9969 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf4 wgs0 be1
              n2322 [knob] N=1 score=0.9969 best-subtree=0.9969 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 cb1 -> 256x256x16 sg8x4 pf4 wgs0
              n2502 [knob] N=1 score=0.9866 best-subtree=0.9866 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be1 si -> 256x256x32 sg8x4 pf4 wgs0 be1 
        n1098 [knob] N=2 score=0.9434 best-subtree=0.9434 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg4x4 pf3 wgs0 be2 si
          n1468 [knob] N=1 score=0.6670 best-subtree=0.6670 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
        n2762 [knob] N=1 score=0.6973 best-subtree=0.6973 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
      n1815 [knob] N=1 score=0.6987 best-subtree=0.6987 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n392v2 [llm] N=13 score=0.9829 best-subtree=0.9884 Reverted the parent's split steady-state K loop, and added a row-adaptive MMA to the M-gro
      n858 [knob] N=1 score=0.8554 best-subtree=0.8554 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
      n955 [knob] N=9 score=0.9884 best-subtree=0.9884 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n1025 [knob] N=4 score=0.9794 best-subtree=0.9794 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be3
          n1402 [knob] N=2 score=0.9328 best-subtree=0.9328 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
            n2203 [knob] N=1 score=0.9071 best-subtree=0.9071 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf1 wgs112
          n1716 [knob] N=1 score=0.3764 best-subtree=0.3764 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb4
        n1146 [knob] N=4 score=0.9857 best-subtree=0.9857 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n1242 [knob] N=2 score=0.9520 best-subtree=0.9520 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be4
            n1881 [knob] N=1 score=0.6762 best-subtree=0.6762 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb2 -> 64x128x32 sg2x2 pf3 wgs0 be2 
          n1521 [knob] N=1 score=0.6949 best-subtree=0.6949 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
      n2423 [knob] N=2 score=0.9831 best-subtree=0.9831 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
        n2885 [knob] N=1 score=0.7299 best-subtree=0.7299 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
    n392v3 [llm] N=31 score=0.9990 best-subtree=1.0101 Reverted the parent's split steady-state K loop, and gave the grad_weight (K-grouped) kern
      n815 [knob] N=16 score=1.0084 best-subtree=1.0101 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n930 [knob] N=2 score=0.9406 best-subtree=0.9406 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
          n1260 [knob] N=1 score=0.8502 best-subtree=0.8502 knob tile on k_grouped: 128x128x16 sg4x2 pf3 wgs0 -> 64x128x16 sg4x2 pf3 wgs0
        n1013 [knob] N=9 score=1.0101 best-subtree=1.0101 knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
          n1055 [knob] N=5 score=1.0033 best-subtree=1.0033 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
            n1153 [knob] N=3 score=0.9860 best-subtree=0.9940 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
              n1613 [knob] N=1 score=0.9940 best-subtree=0.9940 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si ca1 -> 256x256x32 sg4x8 pf3 wgs0 
              n1737 [knob] N=1 score=0.9071 best-subtree=0.9071 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 128x128x16 sg2x4 pf2 wgs0
            n1198 [knob] N=1 score=0.5514 best-subtree=0.5514 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
          n1118 [knob] N=3 score=0.9686 best-subtree=0.9713 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n1313 [knob] N=1 score=0.9713 best-subtree=0.9713 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
            n2650 [knob] N=1 score=0.6946 best-subtree=0.6946 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n1804 [knob] N=4 score=0.9730 best-subtree=0.9734 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
          n1853 [knob] N=2 score=0.9734 best-subtree=0.9734 knob cache_a on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs0 ca1
            n2709 [knob] N=1 score=0.9550 best-subtree=0.9550 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
          n2556 [knob] N=1 score=0.8062 best-subtree=0.8062 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n875 [knob] N=2 score=0.8879 best-subtree=0.8879 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
        n2846 [knob] N=1 score=0.7293 best-subtree=0.7293 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
      n1397 [knob] N=12 score=0.9758 best-subtree=1.0015 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
        n1408 [knob] N=3 score=0.9825 best-subtree=0.9825 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n1516 [knob] N=1 score=0.9415 best-subtree=0.9415 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
          n1658 [knob] N=1 score=0.9787 best-subtree=0.9787 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
        n1509 [knob] N=7 score=0.9467 best-subtree=1.0015 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
          n1904v1 [llm] N=4 score=1.0015 best-subtree=1.0015 In the forward/dX kernel, each work-group now finds its first tile and starts prefetching 
            n2230v1 [llm] N=1 score=0.9963 best-subtree=0.9963 In the grad_weight (K-grouped) kernel, I replaced the scan over `offs` used to find each t
            n2230v2 [llm] N=1 score=0.9731 best-subtree=0.9731 In the grad_weight kernel, each work-group now runs one contiguous run of tiles instead of
            n2230v3 [llm] N=1 score=0.6449 best-subtree=0.6449 The forward/dX (M-grouped) kernel now double-buffers its A/B load registers, behind a new 
          n1904v2 [llm] N=1 score=0.9960 best-subtree=0.9960 For grad_weight only, behind a new Cfg member kKEdgeTail set in k_grouped "extra": the mai
          n1904v3 [llm] N=1 score=0.9795 best-subtree=0.9795 For grad_weight only, behind a new Cfg member kLongKRows=1024 in k_grouped "extra": groups
        n2949 [knob] N=1 score=0.9194 best-subtree=0.9194 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
  n003v2 [llm] N=53 score=0.9671 best-subtree=0.9890 The M-grouped persistent loop now picks the row-tile height per tile. It rebases the A and
    n396 [knob] N=4 score=0.8846 best-subtree=0.8846 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
      n420 [knob] N=2 score=0.8759 best-subtree=0.8759 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n496 [knob] N=1 score=0.6405 best-subtree=0.6405 knob cache_a on k_grouped: 256x64x16 sg8x1 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0 ca3
      n466 [knob] N=1 score=0.3760 best-subtree=0.3760 knob cache_b on k_grouped: 256x64x16 sg8x1 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0 cb4
    n393 [knob] N=1 score=0.3517 best-subtree=0.3517 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n522 [knob] N=46 score=0.9842 best-subtree=0.9890 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
      n586 [knob] N=2 score=0.3666 best-subtree=0.3666 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb4
        n678 [knob] N=1 score=0.1560 best-subtree=0.1560 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
      n607 [knob] N=21 score=0.9881 best-subtree=0.9881 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n695 [knob] N=9 score=0.8470 best-subtree=0.8470 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
          n802 [knob] N=7 score=0.6784 best-subtree=0.6838 knob tile_k on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n936 [knob] N=2 score=0.6674 best-subtree=0.6674 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cp1 -> 256x256x16 sg8x4 pf3 wgs0 cb2 
              n1571 [knob] N=1 score=0.6624 best-subtree=0.6624 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cb2 cp1 -> 256x256x16 sg8x4 pf3 wgs0 
            n962 [knob] N=4 score=0.6739 best-subtree=0.6838 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
              n1029 [knob] N=1 score=0.6811 best-subtree=0.6811 knob cache_a on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 
              n1604 [knob] N=2 score=0.6838 best-subtree=0.6838 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 cp1 -> 256x256x16 sg8x4 pf4 wgs0 cp1
                n1635 [knob] N=1 score=0.6689 best-subtree=0.6689 knob wgs on k_grouped: 256x256x16 sg8x4 pf4 wgs0 cp1 -> 256x256x16 sg8x4 pf4 wgs224 cp1
          n865 [knob] N=1 score=0.6126 best-subtree=0.6126 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
        n727 [knob] N=1 score=0.3507 best-subtree=0.3507 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
        n1725 [knob] N=10 score=0.9834 best-subtree=0.9834 knob prefetch on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
          n1870 [knob] N=1 score=0.8663 best-subtree=0.8663 knob cache_pf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2
          n2020 [knob] N=8 score=0.9712 best-subtree=0.9712 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
            n2048 [knob] N=5 score=0.8070 best-subtree=0.8070 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 64x256x32 sg4x8 pf4 wgs0 be2 si
              n2239 [knob] N=3 score=0.7977 best-subtree=0.7977 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
                n2597 [knob] N=1 score=0.7773 best-subtree=0.7773 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
                n2628 [knob] N=1 score=0.5945 best-subtree=0.5945 knob cache_a on m_colB: 64x256x32 sg4x8 pf4 wgs0 be2 si -> 64x256x32 sg4x8 pf4 wgs0 be2 si
              n2390 [knob] N=1 score=0.7731 best-subtree=0.7731 knob prefetch on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf1 wgs0
            n2112 [knob] N=2 score=0.7750 best-subtree=0.7750 knob grf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x8 pf4 wgs56 be2 si 
              n2521 [knob] N=1 score=0.5016 best-subtree=0.5016 knob tile_k on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x64 sg16x2 pf2 wgs0
      n1117 [knob] N=15 score=0.9813 best-subtree=0.9813 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
        n1181 [knob] N=1 score=0.7024 best-subtree=0.7024 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x64 sg8x4 pf2 wgs0 be2 
        n1261 [knob] N=12 score=0.8490 best-subtree=0.9121 knob cache_pf on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n1344 [knob] N=9 score=0.9121 best-subtree=0.9121 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg4x8 pf3 wgs0 be2 si0
            n1498 [knob] N=5 score=0.8672 best-subtree=0.8739 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si0 -> 256x256x32 sg4x8 pf2 wgs0 be
              n1597 [knob] N=3 score=0.8739 best-subtree=0.8739 knob wgs on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si cp1 -> 256x256x32 sg8x4 pf2 wgs224 be
                n1937 [knob] N=1 score=0.7484 best-subtree=0.7484 knob tile_k on m_colB: 256x256x32 sg8x4 pf2 wgs224 be2 si cp1 -> 256x256x64 sg8x4 pf2 wgs2
                n2182 [knob] N=1 score=0.8203 best-subtree=0.8203 knob barrier on m_rowB: 256x256x32 sg4x8 pf2 wgs0 be2 si0 -> 256x256x32 sg4x8 pf2 wgs0 be1
              n1798 [knob] N=1 score=0.7602 best-subtree=0.7602 knob sg on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si cp1 -> 256x256x32 sg4x8 pf2 wgs0 be2 s
            n1565 [knob] N=3 score=0.8495 best-subtree=0.8495 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si cp1 -> 128x256x32 sg4x4 pf2 wgs0 be2
              n1640 [knob] N=1 score=0.7503 best-subtree=0.7503 knob tile_k on m_colB: 128x256x32 sg4x4 pf2 wgs0 be2 si cp1 -> 128x256x64 sg4x4 pf2 wgs0 b
              n2425 [knob] N=1 score=0.8037 best-subtree=0.8037 knob barrier on m_colB: 128x256x32 sg4x4 pf2 wgs0 be2 si cp1 -> 128x256x32 sg4x4 pf2 wgs0 
          n1407 [knob] N=1 score=0.8335 best-subtree=0.8335 knob tile on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si cp1 -> 128x256x32 sg4x4 pf2 wgs0 be2
          n2558 [knob] N=1 score=0.8948 best-subtree=0.8948 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
        n2104 [knob] N=1 score=0.7521 best-subtree=0.7521 knob tile_k on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n2677 [knob] N=7 score=0.9759 best-subtree=0.9890 knob barrier on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be4 
        n2761 [knob] N=1 score=0.8944 best-subtree=0.8944 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n2819 [knob] N=5 score=0.9557 best-subtree=0.9890 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n2895 [knob] N=3 score=0.9890 best-subtree=0.9890 knob barrier on m_colB: 256x256x32 sg8x4 pf2 wgs0 be4 si -> 256x256x32 sg8x4 pf2 wgs0 be2 
            n2938 [knob] N=1 score=0.3779 best-subtree=0.3779 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca4
            n2980 [knob] N=1 score=0.5408 best-subtree=0.5408 knob cache_a on m_colB: 256x256x32 sg8x4 pf2 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2 
          n2907 [knob] N=1 score=0.6879 best-subtree=0.6879 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca3
    n2311 [knob] N=1 score=0.7216 best-subtree=0.7216 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
  n003v3 [llm] N=110 score=1.0025 best-subtree=1.0137 The grad_weight epilogue now sends its 8x32 output stores through 4 separately created 2D 
    n391 [knob] N=57 score=1.0061 best-subtree=1.0137 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n444 [knob] N=7 score=0.9737 best-subtree=0.9737 knob wgs on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs112 be2 si
        n519 [knob] N=4 score=0.9125 best-subtree=0.9125 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
          n754 [knob] N=2 score=0.8642 best-subtree=0.8680 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
            n1126 [knob] N=1 score=0.8680 best-subtree=0.8680 knob cache_a on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs56
          n882 [knob] N=1 score=0.8572 best-subtree=0.8572 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
        n526 [knob] N=2 score=0.8751 best-subtree=0.8751 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
          n1056 [knob] N=1 score=0.7571 best-subtree=0.7571 knob sg on k_grouped: 256x64x16 sg8x1 pf3 wgs0 -> 256x64x16 sg16x2 pf3 wgs0
      n449 [knob] N=3 score=0.9382 best-subtree=0.9382 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
        n558 [knob] N=1 score=0.8116 best-subtree=0.8116 knob tile on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si -> 64x128x32 sg4x4 pf3 wgs0 be2 si
        n922 [knob] N=1 score=0.9382 best-subtree=0.9382 knob cache_b on m_colB: 128x256x32 sg4x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 
      n583 [knob] N=28 score=0.9930 best-subtree=1.0097 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs224
        n606 [knob] N=1 score=0.5938 best-subtree=0.5938 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
        n667 [knob] N=9 score=0.9771 best-subtree=0.9771 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
          n687 [knob] N=7 score=0.9532 best-subtree=0.9532 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
            n785 [knob] N=2 score=0.8898 best-subtree=0.8898 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs224 -> 256x128x16 sg8x2 pf3 wgs224
              n1093 [knob] N=1 score=0.8879 best-subtree=0.8879 knob wgs on k_grouped: 256x128x16 sg8x2 pf3 wgs224 -> 256x128x16 sg8x2 pf3 wgs168
            n808 [knob] N=4 score=0.9326 best-subtree=0.9412 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs224 -> 256x256x16 sg8x4 pf3 wgs224 be3
              n829 [knob] N=2 score=0.9412 best-subtree=0.9412 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf4 wgs112
                n1001 [knob] N=1 score=0.9322 best-subtree=0.9322 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
              n966 [knob] N=1 score=0.9114 best-subtree=0.9114 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs224 be3 -> 256x256x16 sg4x8 pf3 wgs224 be3
          n688 [knob] N=1 score=0.3557 best-subtree=0.3557 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs224 -> 256x256x16 sg8x4 pf3 wgs224 cb4
        n1100 [knob] N=17 score=0.9534 best-subtree=1.0097 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs224 -> 256x256x16 sg8x4 pf1 wgs224
          n1155v1 [llm] N=6 score=1.0097 best-subtree=1.0097 Added the forward kernels' device-side wave-tail split to the grad_weight kernel, so a sma
            n1510 [knob] N=4 score=1.0046 best-subtree=1.0046 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n1813 [knob] N=2 score=0.7095 best-subtree=0.7184 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
                n2084 [knob] N=1 score=0.7184 best-subtree=0.7184 knob cache_b on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
              n2018 [knob] N=1 score=0.6697 best-subtree=0.6697 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
            n1649 [knob] N=1 score=0.7124 best-subtree=0.7124 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n1155v2 [llm] N=5 score=0.9985 best-subtree=0.9985 The scheduler now keeps a per-lane group table (row start, rows, tile counts, scan of tile
            n1594 [knob] N=3 score=0.9961 best-subtree=0.9961 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
              n1974 [knob] N=1 score=0.6260 best-subtree=0.6260 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x64 sg4x8 pf2 wgs0 be2 s
              n2154 [knob] N=1 score=0.9795 best-subtree=0.9795 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs168
            n1723 [knob] N=1 score=0.8395 best-subtree=0.8395 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 128x128x32 sg2x4 pf3 wgs0 be2 si
          n1155v3 [llm] N=5 score=1.0003 best-subtree=1.0003 A new per-kind Cfg flag, kEarlyPrefetch, turned on for m_rowB, m_colB and k_grouped throug
            n1569 [knob] N=1 score=0.9507 best-subtree=0.9507 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n1704 [knob] N=3 score=0.9934 best-subtree=0.9934 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs224
              n1925 [knob] N=1 score=0.7453 best-subtree=0.7453 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
              n2131 [knob] N=1 score=0.9553 best-subtree=0.9553 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs224 -> 256x256x16 sg8x4 pf1 wgs224
      n2173 [knob] N=18 score=0.9999 best-subtree=1.0137 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
        n2208 [knob] N=9 score=1.0137 best-subtree=1.0137 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be1
          n2314 [knob] N=7 score=0.9892 best-subtree=0.9892 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
            n2435 [knob] N=1 score=0.7105 best-subtree=0.7105 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 -> 256x256x16 sg8x4 pf3 wgs0 be1 
            n2472 [knob] N=5 score=0.9860 best-subtree=0.9890 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
              n2579 [knob] N=1 score=0.3776 best-subtree=0.3776 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 -> 256x256x16 sg8x4 pf3 wgs0 be1 
              n2608 [knob] N=3 score=0.9890 best-subtree=0.9890 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 -> 256x256x32 sg8x4 pf3 wgs0 be1
                n2824 [knob] N=1 score=0.7155 best-subtree=0.7155 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
                n2998 [knob] N=1 score=0.9830 best-subtree=0.9830 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n2397 [knob] N=1 score=0.8559 best-subtree=0.8559 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be1 -> 256x256x16 sg8x4 pf3 wgs0 be1
        n2248 [knob] N=4 score=0.9843 best-subtree=0.9843 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2357 [knob] N=1 score=0.6843 best-subtree=0.6843 knob grf on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n2525 [knob] N=2 score=0.7997 best-subtree=0.8445 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
            n2777 [knob] N=1 score=0.8445 best-subtree=0.8445 knob prefetch on m_rowB: 256x64x32 sg8x1 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf1 wgs0 be2 s
        n2646 [knob] N=4 score=0.9770 best-subtree=0.9770 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
          n2701 [knob] N=1 score=0.7122 best-subtree=0.7122 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 64x128x32 sg2x2 pf3 wgs0 be3 si
          n2764 [knob] N=2 score=0.9183 best-subtree=0.9183 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs112 be2
            n2995 [knob] N=1 score=0.7860 best-subtree=0.7860 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
    n406 [knob] N=7 score=0.9447 best-subtree=0.9447 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 128x256x16 sg4x4 pf3 wgs0
      n457 [knob] N=5 score=0.9314 best-subtree=0.9340 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
        n637 [knob] N=2 score=0.9324 best-subtree=0.9324 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1450 [knob] N=1 score=0.9252 best-subtree=0.9252 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
        n1300 [knob] N=2 score=0.9340 best-subtree=0.9340 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 256x256x32 sg8x4 pf3 wgs112 
          n1409 [knob] N=1 score=0.8957 best-subtree=0.8957 knob sg on k_grouped: 128x256x16 sg4x4 pf3 wgs0 -> 128x256x16 sg2x8 pf3 wgs0
      n507 [knob] N=1 score=0.8742 best-subtree=0.8742 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
    n394 [knob] N=6 score=0.9395 best-subtree=0.9409 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
      n461 [knob] N=1 score=0.7598 best-subtree=0.7598 knob tile on m_colB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
      n566 [knob] N=4 score=0.9409 best-subtree=0.9409 knob cache_b on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
        n1247 [knob] N=2 score=0.9372 best-subtree=0.9372 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs0 
          n1445 [knob] N=1 score=0.8046 best-subtree=0.8046 knob tile on m_colB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
        n1357 [knob] N=1 score=0.8112 best-subtree=0.8112 knob tile on m_colB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 si
    n1458 [knob] N=33 score=0.9927 best-subtree=0.9927 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be3 
      n1470 [knob] N=2 score=0.6241 best-subtree=0.6273 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
        n1502 [knob] N=1 score=0.6273 best-subtree=0.6273 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
      n1495 [knob] N=8 score=0.6977 best-subtree=0.7455 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x64 sg8x4 pf2 wgs0 be3 s
        n1553 [knob] N=1 score=0.6368 best-subtree=0.6368 knob tile on m_colB: 256x256x64 sg8x4 pf2 wgs0 be3 si -> 128x128x64 sg4x2 pf2 wgs0 be3 si
        n1601 [knob] N=6 score=0.7455 best-subtree=0.7455 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
          n1631 [knob] N=1 score=0.3392 best-subtree=0.3392 knob cache_a on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg8x4 pf4 wgs0 ca4
          n1665 [knob] N=4 score=0.7209 best-subtree=0.7209 knob grf on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 256x256x16 sg16x4 pf4 wgs56 g128
            n1697 [knob] N=1 score=0.5853 best-subtree=0.5853 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n1760 [knob] N=2 score=0.7141 best-subtree=0.7141 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
              n1765 [knob] N=1 score=0.5072 best-subtree=0.5072 knob sg on m_colB: 256x256x64 sg8x4 pf2 wgs0 be3 si -> 256x256x64 sg4x8 pf2 wgs0 be3 si
      n1829 [knob] N=22 score=0.9563 best-subtree=0.9924 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n1860 [knob] N=4 score=0.9585 best-subtree=0.9585 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n1875 [knob] N=2 score=0.9567 best-subtree=0.9567 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
            n2309 [knob] N=1 score=0.5226 best-subtree=0.5226 knob cache_b on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 
          n1882 [knob] N=1 score=0.6771 best-subtree=0.6771 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg16x4 pf3 wgs56 be3 si
        n1865 [knob] N=6 score=0.9260 best-subtree=0.9690 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs224 be3 si
          n2078 [knob] N=3 score=0.9690 best-subtree=0.9690 knob sg on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0
            n2250 [knob] N=1 score=0.9656 best-subtree=0.9656 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
            n2258 [knob] N=1 score=0.9614 best-subtree=0.9614 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n2163 [knob] N=2 score=0.9254 best-subtree=0.9254 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs224 be3 si -> 256x256x32 sg4x8 pf3 wgs224 be3 s
            n2354 [knob] N=1 score=0.9250 best-subtree=0.9250 knob barrier on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0 be4
        n2380 [knob] N=11 score=0.9530 best-subtree=0.9924 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
          n2432 [knob] N=8 score=0.9888 best-subtree=0.9924 knob sg on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0
            n2446 [knob] N=3 score=0.9924 best-subtree=0.9924 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be3 si
              n2477 [knob] N=1 score=0.7293 best-subtree=0.7293 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg16x4 pf3 wgs56 be1 si
              n2535 [knob] N=1 score=0.9899 best-subtree=0.9899 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be3 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
            n2464 [knob] N=4 score=0.9549 best-subtree=0.9549 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
              n2548v1 [llm] N=1 score=0.9203 best-subtree=0.9203 In the grad_weight mainloop, the 2D block loads for K tile k+1 now start right after tile 
              n2548v2 [llm] N=1 score=0.9339 best-subtree=0.9339 The K-grouped (grad_weight) kernel now gets the same on-device tail split the M-grouped ke
              n2548v3 [llm] N=1 score=0.9289 best-subtree=0.9289 In the forward / grad_input kernel, the first tile's group lookup and its prefetches now c
          n2438 [knob] N=2 score=0.9463 best-subtree=0.9463 knob barrier on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0 be3
            n2469 [knob] N=1 score=0.9212 best-subtree=0.9212 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be3 si -> 256x256x32 sg8x4 pf3 wgs224 be3 si
    n2854 [knob] N=6 score=0.9527 best-subtree=0.9527 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
      n2861 [knob] N=2 score=0.9425 best-subtree=0.9425 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0
        n2897 [knob] N=1 score=0.7828 best-subtree=0.7828 knob cache_pf on k_grouped: 128x128x16 sg4x2 pf3 wgs0 -> 128x128x16 sg4x2 pf3 wgs0 cp1
      n2877 [knob] N=3 score=0.9507 best-subtree=0.9507 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n2887 [knob] N=1 score=0.6789 best-subtree=0.6789 knob grf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
        n2935 [knob] N=1 score=0.6892 best-subtree=0.6892 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
  n002v1 [llm] N=66 score=0.9932 best-subtree=0.9932 Added a per-kind setting `kEdgeSplit` (set to 2 for all three kinds in configs.json "extra
    n419 [knob] N=45 score=0.9738 best-subtree=0.9860 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
      n422 [knob] N=6 score=0.9359 best-subtree=0.9359 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs112 be2 si
        n462 [knob] N=3 score=0.9319 best-subtree=0.9319 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
          n1195 [knob] N=1 score=0.8664 best-subtree=0.8664 knob tile on k_grouped: 256x256x16 sg8x4 pf4 wgs0 -> 128x256x16 sg2x8 pf4 wgs0
          n2945 [knob] N=1 score=0.5996 best-subtree=0.5996 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs112 be2 si -> 64x256x32 sg2x4 pf3 wgs112 be2 
        n657 [knob] N=2 score=0.9246 best-subtree=0.9246 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
          n1591 [knob] N=1 score=0.6864 best-subtree=0.6864 knob grf on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x8 pf3 wgs56 g128
      n429 [knob] N=36 score=0.9797 best-subtree=0.9860 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
        n492 [knob] N=1 score=0.3684 best-subtree=0.3684 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb4
        n525 [knob] N=8 score=0.7143 best-subtree=0.7143 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x64 sg8x4 pf2 wgs224 b
          n608 [knob] N=6 score=0.7039 best-subtree=0.7044 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be4
            n741 [knob] N=1 score=0.6403 best-subtree=0.6403 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x128x16 sg8x4 pf3 wgs0 be4
            n818 [knob] N=4 score=0.7044 best-subtree=0.7044 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf3 wgs0 be2
              n851 [knob] N=2 score=0.6804 best-subtree=0.6804 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg4x8 pf3 wgs0 be2
                n934 [knob] N=1 score=0.6529 best-subtree=0.6529 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x128x32 sg8x2 pf3 wgs0 be1 si
              n885 [knob] N=1 score=0.3337 best-subtree=0.3337 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be2 -> 256x256x16 sg8x4 pf3 wgs0 be2 
          n700 [knob] N=1 score=0.6367 best-subtree=0.6367 knob prefetch on m_rowB: 256x256x64 sg8x4 pf2 wgs224 be2 si -> 256x256x64 sg8x4 pf4 wgs224
        n981 [knob] N=26 score=0.9857 best-subtree=0.9860 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 s
          n1021 [knob] N=1 score=0.7816 best-subtree=0.7816 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x64 sg8x4 pf2 wgs0 be1 s
          n1074 [knob] N=19 score=0.9817 best-subtree=0.9860 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1 si
            n1122 [knob] N=9 score=0.9827 best-subtree=0.9827 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
              n1236 [knob] N=6 score=0.8378 best-subtree=0.9788 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf3 wgs0 ca1
                n1326 [knob] N=1 score=0.7621 best-subtree=0.7621 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 cp1 -> 256x64x16 sg8x1 pf3 wgs0 ca1 
                n1401 [knob] N=4 score=0.7981 best-subtree=0.9788 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 cp1 -> 256x256x16 sg8x4 pf3 wgs0 
                  n1448 [knob] N=2 score=0.9788 best-subtree=0.9788 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 ca1 cp1 -> 256x256x16 sg8x4 pf3 
                    n1720 [knob] N=1 score=0.9497 best-subtree=0.9497 knob prefetch on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf1 wgs224
                  n1627 [knob] N=1 score=0.8451 best-subtree=0.8451 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 
              n1284 [knob] N=2 score=0.8238 best-subtree=0.8238 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 64x128x16 sg2x2 pf3 wgs0 ca1
                n1361 [knob] N=1 score=0.7870 best-subtree=0.7870 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf3 wgs0 be1 
            n1159 [knob] N=1 score=0.5527 best-subtree=0.5527 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x64 sg4x8 pf2 wgs224 b
            n1757 [knob] N=8 score=0.9860 best-subtree=0.9860 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be4
              n1766 [knob] N=3 score=0.9464 best-subtree=0.9464 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf1 wgs0 be4
                n2601 [knob] N=1 score=0.9440 best-subtree=0.9440 knob skip_idle on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs22
                n2805 [knob] N=1 score=0.9409 best-subtree=0.9409 knob barrier on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 
              n2511 [knob] N=4 score=0.9619 best-subtree=0.9619 knob prefetch on m_colB: 256x256x32 sg4x8 pf3 wgs0 be1 si -> 256x256x32 sg4x8 pf1 wgs0 be1
                n2551 [knob] N=1 score=0.7730 best-subtree=0.7730 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 64x128x16 sg2x2 pf3 wgs0 be4
                n2753 [knob] N=2 score=0.9586 best-subtree=0.9586 knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 
                  n2904 [knob] N=1 score=0.9545 best-subtree=0.9545 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be4 -> 256x256x16 sg8x4 pf3 wgs0 be1
          n1493 [knob] N=5 score=0.9450 best-subtree=0.9450 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs112 be1 si
            n1499 [knob] N=3 score=0.8751 best-subtree=0.9152 knob tile on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 128x256x32 sg4x8 pf3 wgs224 be2
              n1669 [knob] N=1 score=0.6769 best-subtree=0.6769 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs112 be1 si -> 128x128x32 sg4x2 pf3 wgs112 be1
              n2792 [knob] N=1 score=0.9152 best-subtree=0.9152 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs112 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 si
            n1541 [knob] N=1 score=0.7432 best-subtree=0.7432 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs112 be1 si -> 256x256x32 sg16x4 pf3 wgs112 be1
      n579 [knob] N=1 score=0.7490 best-subtree=0.7490 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n2638 [knob] N=1 score=0.6652 best-subtree=0.6652 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n417 [knob] N=1 score=0.6782 best-subtree=0.6782 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
    n482 [knob] N=1 score=0.3859 best-subtree=0.3859 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb4
    n1811 [knob] N=18 score=0.9687 best-subtree=0.9687 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
      n1822 [knob] N=13 score=0.9630 best-subtree=0.9630 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
        n1880 [knob] N=9 score=0.8528 best-subtree=0.8528 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 128x128x32 sg8x2 pf3 wgs224 be2
          n1976 [knob] N=4 score=0.8463 best-subtree=0.8463 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
            n2123 [knob] N=1 score=0.8296 best-subtree=0.8296 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf1 wgs0 ca1
            n2211 [knob] N=2 score=0.8344 best-subtree=0.8344 knob cache_a on m_rowB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
              n2443 [knob] N=1 score=0.4493 best-subtree=0.4493 knob cache_a on m_colB: 128x128x32 sg8x2 pf3 wgs224 be2 si -> 128x128x32 sg8x2 pf3 wgs224 
          n2028 [knob] N=4 score=0.8523 best-subtree=0.8523 knob cache_a on m_colB: 128x128x32 sg8x2 pf3 wgs224 be2 si -> 128x128x32 sg8x2 pf3 wgs224 
            n2086 [knob] N=2 score=0.8249 best-subtree=0.8249 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg4x8 pf3 wgs0 ca1
              n2398 [knob] N=1 score=0.8181 best-subtree=0.8181 knob tile on k_grouped: 256x256x16 sg4x8 pf3 wgs0 ca1 -> 128x256x16 sg4x4 pf3 wgs0 ca1
            n2164 [knob] N=1 score=0.7041 best-subtree=0.7041 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x64x32 sg8x1 pf3 wgs0 be2 si
        n1923 [knob] N=1 score=0.7540 best-subtree=0.7540 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
        n2697 [knob] N=2 score=0.9562 best-subtree=0.9562 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
          n2855 [knob] N=1 score=0.9503 best-subtree=0.9503 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 s
      n1827 [knob] N=1 score=0.7008 best-subtree=0.7008 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
      n2257 [knob] N=3 score=0.9108 best-subtree=0.9138 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
        n2299 [knob] N=1 score=0.8756 best-subtree=0.8756 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
        n2351 [knob] N=1 score=0.9138 best-subtree=0.9138 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf2 wgs224
  n002v2 [llm] N=1 score=0.7316 best-subtree=0.7316 Added a register double-buffered mainloop (`kDoubleBuf`) for the forward and grad_input ki
  n002v3 [llm] N=71 score=0.9942 best-subtree=1.0027 The scheduler now reads `offs` once per kernel into one register per lane (lane l holds th
    n418 [knob] N=4 score=0.9433 best-subtree=0.9433 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
      n447 [knob] N=2 score=0.9377 best-subtree=0.9377 knob cache_a on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x16 sg16x4 pf3 wgs56
        n517 [knob] N=1 score=0.9337 best-subtree=0.9337 knob skip_idle on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
      n486 [knob] N=1 score=0.3473 best-subtree=0.3473 knob tile_k on k_grouped: 256x256x16 sg16x4 pf3 wgs56 g128 -> 256x256x64 sg16x4 pf2 wgs56 
    n556 [knob] N=15 score=0.9909 best-subtree=0.9909 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be
      n605 [knob] N=1 score=0.7554 best-subtree=0.7554 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x64 sg8x4 pf2 wgs0 be2 
      n658 [knob] N=12 score=0.8958 best-subtree=0.8961 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n706 [knob] N=9 score=0.8897 best-subtree=0.8961 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
          n1116 [knob] N=7 score=0.8961 best-subtree=0.8961 knob cache_b on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0 cb1
            n1607 [knob] N=5 score=0.8810 best-subtree=0.8810 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be4
              n1803 [knob] N=2 score=0.7995 best-subtree=0.8059 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg4x8 pf3 wgs0 be2 s
                n2358 [knob] N=1 score=0.8059 best-subtree=0.8059 knob prefetch on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si cp1 -> 256x256x32 sg4x8 pf2 wgs0
              n2035 [knob] N=2 score=0.7848 best-subtree=0.7848 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cb1 -> 64x128x16 sg2x2 pf2 wgs0 cb1
                n2550 [knob] N=1 score=0.6515 best-subtree=0.6515 knob grf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg8x8 pf3 wgs56 be2
            n1698 [knob] N=1 score=0.5994 best-subtree=0.5994 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 cb1 -> 256x256x64 sg8x4 pf2 wgs0 cb1
          n1288 [knob] N=1 score=0.8202 best-subtree=0.8202 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg8x4 pf3 wgs0 
        n940 [knob] N=1 score=0.7454 best-subtree=0.7454 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf3 wgs0 be2
        n2795 [knob] N=1 score=0.8929 best-subtree=0.8929 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si0 -> 256x256x32 sg8x4 pf2 wgs0 be
      n2228 [knob] N=1 score=0.7875 best-subtree=0.7875 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
    n416v1 [llm] N=1 score=0.6396 best-subtree=0.6396 For the forward and grad_input kinds, the mainloop now loads K tile k+1 into a second set 
    n416v2 [llm] N=25 score=1.0026 best-subtree=1.0026 grad_weight now gets the wave-tail split the M-grouped kernel already had, turned on only 
      n713 [knob] N=14 score=0.9982 best-subtree=0.9982 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n757 [knob] N=1 score=0.7590 best-subtree=0.7590 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 64x256x32 sg2x4 pf3 wgs0 be4 si
        n842 [knob] N=10 score=0.9780 best-subtree=0.9900 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca1
          n1019 [knob] N=1 score=0.7794 best-subtree=0.7794 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 128x128x32 sg4x2 pf3 wgs0 be4 si
          n1160 [knob] N=8 score=0.9828 best-subtree=0.9900 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
            n1371 [knob] N=3 score=0.9893 best-subtree=0.9894 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf3 wgs0 ca1 
              n1991 [knob] N=1 score=0.9828 best-subtree=0.9828 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be4 si cb2 -> 256x256x32 sg4x8 pf3 wgs0 be4 s
              n2498 [knob] N=1 score=0.9894 best-subtree=0.9894 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n1525 [knob] N=4 score=0.9817 best-subtree=0.9900 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 ca1 -> 256x256x16 sg8x4 pf2 wgs0 ca1
              n2079 [knob] N=2 score=0.9900 best-subtree=0.9900 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs0 ca1 -> 256x256x16 sg8x4 pf2 wgs0
                n2893 [knob] N=1 score=0.9585 best-subtree=0.9585 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x128x16 sg8x2 pf2 wgs0
              n2186 [knob] N=1 score=0.9274 best-subtree=0.9274 knob tile on k_grouped: 256x256x16 sg8x4 pf2 wgs0 ca1 -> 128x128x16 sg4x2 pf2 wgs0 ca1
        n2632 [knob] N=2 score=0.9098 best-subtree=0.9098 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x4 pf3 wgs0 be2 si
          n2741 [knob] N=1 score=0.7622 best-subtree=0.7622 knob tile on m_rowB: 128x256x32 sg4x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
      n753 [knob] N=6 score=0.9679 best-subtree=0.9679 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
        n795 [knob] N=3 score=0.9679 best-subtree=0.9679 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb2
          n1902 [knob] N=1 score=0.9636 best-subtree=0.9636 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 s
          n2950 [knob] N=1 score=0.9591 best-subtree=0.9591 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n1234 [knob] N=2 score=0.9567 best-subtree=0.9567 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf4 wgs224
          n2393 [knob] N=1 score=0.9541 best-subtree=0.9541 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
      n1655 [knob] N=4 score=0.9580 best-subtree=0.9580 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
        n1734 [knob] N=2 score=0.9306 best-subtree=0.9306 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
          n2290 [knob] N=1 score=0.7853 best-subtree=0.7853 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 128x128x32 sg4x2 pf3 wgs0 be2 s
        n1754 [knob] N=1 score=0.5202 best-subtree=0.5202 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
    n416v3 [llm] N=25 score=0.9889 best-subtree=1.0027 For grad_weight with long contractions (groups of at least 1024 rows, i.e. EP8 at ~6k rows
      n733 [knob] N=10 score=0.9981 best-subtree=1.0027 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
        n820 [knob] N=1 score=0.3657 best-subtree=0.3657 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
        n879 [knob] N=8 score=0.9047 best-subtree=1.0027 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf3 wgs0 be1
          n1067v1 [llm] N=2 score=0.9996 best-subtree=0.9996 In the shared `gemm_tile` mainloop, each K step now issues its cooperative prefetch (for s
            n2603 [knob] N=1 score=0.9259 best-subtree=0.9259 knob grf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg16x4 pf3 wgs56 g128
          n1067v2 [llm] N=2 score=0.9997 best-subtree=0.9997 The grad_weight (K-grouped) kernel now gets the same device-side wave-tail split the M-gro
            n2343 [knob] N=1 score=0.9732 best-subtree=0.9732 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
          n1067v3 [llm] N=3 score=1.0027 best-subtree=1.0027 For long contractions in grad_weight (groups of at least 1024 rows, e.g. EP8 at ~6k rows),
            n2255 [knob] N=1 score=0.9849 best-subtree=0.9849 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
            n2682 [knob] N=1 score=0.9663 best-subtree=0.9663 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf1 wgs0 be2
      n791 [knob] N=7 score=0.9605 best-subtree=0.9891 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
        n995 [knob] N=1 score=0.3943 best-subtree=0.3943 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
        n1343 [knob] N=5 score=0.9891 best-subtree=0.9891 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
          n1429v1 [llm] N=2 score=0.9885 best-subtree=0.9885 The grad_weight kernel (`KGroupedKernel`) now gets the same on-device wave-tail split the 
            n2842 [knob] N=1 score=0.5331 best-subtree=0.5331 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
          n1429v2 [llm] N=1 score=0.9780 best-subtree=0.9780 The M-grouped mainloop (fwd/dX) is now unrolled at compile time in spans of `kBarrierEvery
          n1429v3 [llm] N=1 score=0.9883 best-subtree=0.9883 Only for grad_weight (`kStorePayloads = 4` in the `k_grouped` "extra"), the epilogue now u
      n1742 [knob] N=7 score=0.9876 best-subtree=0.9876 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs224
        n1846 [knob] N=5 score=0.9298 best-subtree=0.9298 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
          n2069 [knob] N=2 score=0.9128 best-subtree=0.9128 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs224 -> 256x256x16 sg8x4 pf3 wgs224 be3
            n2942 [knob] N=1 score=0.8458 best-subtree=0.8458 knob wgs on k_grouped: 256x256x16 sg8x4 pf3 wgs224 be3 -> 256x256x16 sg8x4 pf3 wgs112 be3
          n2132 [knob] N=2 score=0.9160 best-subtree=0.9242 knob sg on m_colB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x128x32 sg16x2 pf3 wgs0 be2 si
            n2448 [knob] N=1 score=0.9242 best-subtree=0.9242 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n1940 [knob] N=1 score=0.8320 best-subtree=0.8320 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg2x4 pf3 wgs0 be2 si
  n009v1 [llm] N=68 score=0.9976 best-subtree=0.9976 Rewrote the device-side wave-tail balancing. The split factor is now chosen by a cost mode
    n427 [knob] N=18 score=0.9934 best-subtree=0.9934 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
      n485 [knob] N=12 score=0.9838 best-subtree=0.9838 knob barrier on m_colB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be4 
        n684 [knob] N=9 score=0.9441 best-subtree=0.9441 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
          n1309 [knob] N=1 score=0.7571 best-subtree=0.7571 knob grf on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg8x8 pf3 wgs56 be4 si 
          n1447 [knob] N=7 score=0.9121 best-subtree=0.9164 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs0 be4 si -> 256x256x32 sg4x8 pf3 wgs112 be4 si
            n1595 [knob] N=1 score=0.3500 best-subtree=0.3500 knob cache_a on m_colB: 256x256x32 sg4x8 pf3 wgs112 be4 si -> 256x256x32 sg4x8 pf3 wgs112 
            n1984 [knob] N=5 score=0.9164 best-subtree=0.9164 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs112 be4 si -> 256x256x32 sg4x8 pf3 wgs168 be4 
              n2247 [knob] N=3 score=0.8268 best-subtree=0.8446 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
                n2771 [knob] N=1 score=0.8446 best-subtree=0.8446 knob wgs on m_colB: 256x256x32 sg4x8 pf3 wgs168 be4 si -> 256x256x32 sg4x8 pf3 wgs112 be4 
                n2964 [knob] N=1 score=0.8414 best-subtree=0.8414 knob wgs on m_rowB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs168 be2 si
              n2402 [knob] N=1 score=0.6346 best-subtree=0.6346 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x256x32 sg2x4 pf3 wgs0 be2 si
        n712 [knob] N=1 score=0.8423 best-subtree=0.8423 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
        n2982 [knob] N=1 score=0.8595 best-subtree=0.8595 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x128x32 sg8x2 pf3 wgs0 be2 si
      n572 [knob] N=4 score=0.9381 best-subtree=0.9486 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf3 wgs0 be2 si
        n1045 [knob] N=2 score=0.9486 best-subtree=0.9486 knob prefetch on m_rowB: 256x128x32 sg8x2 pf3 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be2
          n2606 [knob] N=1 score=0.9456 best-subtree=0.9456 knob cache_a on m_rowB: 256x128x32 sg8x2 pf2 wgs0 be2 si -> 256x128x32 sg8x2 pf2 wgs0 be2 
        n1794 [knob] N=1 score=0.9314 best-subtree=0.9314 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca2
      n2100 [knob] N=1 score=0.6570 best-subtree=0.6570 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
    n442 [knob] N=11 score=0.9754 best-subtree=0.9807 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0
      n521 [knob] N=5 score=0.9807 best-subtree=0.9807 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n948 [knob] N=2 score=0.9791 best-subtree=0.9791 knob cache_b on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 
          n2562 [knob] N=1 score=0.5733 best-subtree=0.5733 knob tile_k on m_rowB: 256x256x32 sg4x8 pf3 wgs0 be2 si cb1 -> 256x256x64 sg4x8 pf2 wgs0 b
        n1452 [knob] N=2 score=0.9802 best-subtree=0.9802 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2041 [knob] N=1 score=0.9637 best-subtree=0.9637 knob cache_a on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 ca1
      n633 [knob] N=5 score=0.9801 best-subtree=0.9801 knob cache_a on k_grouped: 512x128x16 sg16x2 pf3 wgs0 -> 512x128x16 sg16x2 pf3 wgs0 ca1
        n1200 [knob] N=1 score=0.9137 best-subtree=0.9137 knob grf on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca1 -> 512x128x16 sg32x2 pf3 wgs56 ca1 g
        n1741 [knob] N=3 score=0.9705 best-subtree=0.9705 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
          n2256 [knob] N=1 score=0.9618 best-subtree=0.9618 knob tile on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca1 -> 128x256x16 sg4x4 pf3 wgs0 ca1
          n2862 [knob] N=1 score=0.6721 best-subtree=0.6721 knob cache_b on k_grouped: 512x128x16 sg16x2 pf3 wgs0 ca1 -> 512x128x16 sg16x2 pf3 wgs0 ca
    n425v1 [llm] N=20 score=0.9965 best-subtree=0.9965 The group table now lives in registers when there are at most 16 groups, which covers ever
      n738v1 [llm] N=5 score=0.9752 best-subtree=0.9785 The grad_weight mainloop now loads the transposed A operand one K tile ahead in registers.
        n1255 [knob] N=3 score=0.9730 best-subtree=0.9785 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
          n2362 [knob] N=1 score=0.9721 best-subtree=0.9721 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
          n2911 [knob] N=1 score=0.9785 best-subtree=0.9785 knob sg on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg4x8 pf3 wgs0 be2 si
        n1638 [knob] N=1 score=0.6903 best-subtree=0.6903 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
      n738v2 [llm] N=7 score=0.9919 best-subtree=0.9919 The wave-tail sub-tiles are now part of the prefetch pipeline that runs across persistent 
        n1109 [knob] N=1 score=0.8587 best-subtree=0.8587 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x8 pf3 wgs56 be2 si 
        n1403 [knob] N=5 score=0.9518 best-subtree=0.9664 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
          n1834 [knob] N=1 score=0.9264 best-subtree=0.9264 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf2 wgs0 be2
          n2044 [knob] N=3 score=0.9664 best-subtree=0.9664 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 
            n2462 [knob] N=1 score=0.8175 best-subtree=0.8175 knob cache_b on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0 cb3
            n2776 [knob] N=1 score=0.9587 best-subtree=0.9587 knob tile_k on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x32 sg4x8 pf3 wgs0
      n738v3 [llm] N=7 score=0.9894 best-subtree=0.9894 The last barrier window of each tile is no longer closed at the end of the mainloop. It st
        n1157 [knob] N=1 score=0.3464 best-subtree=0.3464 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 ca4
        n1550 [knob] N=5 score=0.7101 best-subtree=0.7101 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
          n1932 [knob] N=3 score=0.4654 best-subtree=0.4654 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
            n2657 [knob] N=1 score=0.4651 best-subtree=0.4651 knob cache_b on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 
            n2972 [knob] N=1 score=0.4315 best-subtree=0.4315 knob wgs on m_colB: 256x256x64 sg8x4 pf2 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs112 be2 si
          n2207 [knob] N=1 score=0.3680 best-subtree=0.3680 knob tile on m_rowB: 256x256x32 sg16x4 pf3 wgs56 be2 si g128 -> 64x128x32 sg4x2 pf3 wgs56 
    n425v2 [llm] N=1 score=0.6424 best-subtree=0.6424 The M-grouped kinds (`m_rowB` and `m_colB`, i.e. fwd and dX) get a register double-buffere
    n425v3 [llm] N=17 score=0.9927 best-subtree=0.9927 `k_grouped` (grad_weight) gets its own epilogue through a new `kDualStore` setting: the 8x
      n750 [knob] N=5 score=0.9025 best-subtree=0.9025 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n979 [knob] N=1 score=0.8235 best-subtree=0.8235 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
        n1693 [knob] N=3 score=0.8850 best-subtree=0.8850 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
          n2307 [knob] N=1 score=0.8825 best-subtree=0.8825 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 256x256x32 sg8x4 pf3 wgs0 
          n2968 [knob] N=1 score=0.8596 best-subtree=0.8596 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
      n850 [knob] N=10 score=0.9277 best-subtree=0.9277 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 512x128x32 sg16x2 pf3 wgs0 be2 si
        n897 [knob] N=1 score=0.6946 best-subtree=0.6946 knob tile_k on m_colB: 512x128x32 sg16x2 pf3 wgs0 be2 si -> 512x128x64 sg16x2 pf2 wgs0 be2
        n1197 [knob] N=8 score=0.8799 best-subtree=0.8799 knob cache_pf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
          n1351 [knob] N=6 score=0.8050 best-subtree=0.8185 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si cp1 -> 512x128x32 sg16x2 pf3 wgs0 be
            n1894 [knob] N=4 score=0.8171 best-subtree=0.8185 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
              n2514 [knob] N=2 score=0.8138 best-subtree=0.8185 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be2
                n2814 [knob] N=1 score=0.8185 best-subtree=0.8185 knob cache_b on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be2 si cp1 -> 512x128x32 sg16x2 pf3 wgs
              n2716 [knob] N=1 score=0.6065 best-subtree=0.6065 knob cache_a on k_grouped: 256x256x16 sg8x4 pf3 wgs0 be3 -> 256x256x16 sg8x4 pf3 wgs0 be3 
            n1992 [knob] N=1 score=0.6480 best-subtree=0.6480 knob tile_k on m_rowB: 512x128x32 sg16x2 pf3 wgs0 be2 si cp1 -> 512x128x64 sg16x2 pf2 wgs0
          n1503 [knob] N=1 score=0.7322 best-subtree=0.7322 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg16x1 pf3 wgs0
      n2149 [knob] N=1 score=0.7510 best-subtree=0.7510 knob tile_k on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x64 sg8x4 pf2 wgs0 be2 s
  n009v2 [llm] N=1 score=0.6909 best-subtree=0.6909 Added a register double-buffered M-grouped mainloop (Cfg kRegPipe, set for m_rowB and m_co
  n009v3 [llm] N=79 score=0.9884 best-subtree=0.9895 Added a per-kind Cfg kStoreChains (set via configs.json "extra": 4 for k_grouped, 2 for th
    n428 [knob] N=66 score=0.9770 best-subtree=0.9895 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
      n432 [knob] N=54 score=0.9715 best-subtree=0.9895 knob prefetch on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2
        n532 [knob] N=26 score=0.9769 best-subtree=0.9895 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be4 
          n734 [knob] N=10 score=0.9312 best-subtree=0.9806 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n937 [knob] N=8 score=0.9150 best-subtree=0.9806 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 s
              n1297 [knob] N=5 score=0.9806 best-subtree=0.9806 knob sg on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0
                n1481 [knob] N=1 score=0.6699 best-subtree=0.6699 knob cache_a on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 
                n1530 [knob] N=3 score=0.8575 best-subtree=0.8918 knob cache_pf on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224
                  n1712 [knob] N=1 score=0.8918 best-subtree=0.8918 knob sg on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si cp1 -> 256x256x32 sg8x4 pf3 wgs224 b
                  n2859 [knob] N=1 score=0.7720 best-subtree=0.7720 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x64x16 sg8x1 pf3 wgs0
              n1378 [knob] N=2 score=0.9377 best-subtree=0.9377 knob sg on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 256x256x32 sg4x8 pf4 wgs0 be4 si
                n1620 [knob] N=1 score=0.7955 best-subtree=0.7955 knob tile on m_colB: 256x256x32 sg4x8 pf4 wgs0 be4 si -> 128x256x32 sg4x4 pf4 wgs0 be4 si
            n1123 [knob] N=1 score=0.6701 best-subtree=0.6701 knob grf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 256x256x32 sg16x4 pf4 wgs56 be4 si
          n843 [knob] N=1 score=0.8406 best-subtree=0.8406 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cp1
          n1812 [knob] N=14 score=0.9636 best-subtree=0.9895 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf2 wgs0
            n2127 [knob] N=1 score=0.8696 best-subtree=0.8696 knob cache_pf on m_colB: 256x256x32 sg8x4 pf4 wgs0 be4 si -> 256x256x32 sg8x4 pf4 wgs0 be4
            n2179 [knob] N=9 score=0.9895 best-subtree=0.9895 knob wgs on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2 si
              n2184 [knob] N=1 score=0.7153 best-subtree=0.7153 knob cache_b on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0 cb3
              n2212 [knob] N=7 score=0.9872 best-subtree=0.9886 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be1 
                n2254 [knob] N=1 score=0.9224 best-subtree=0.9224 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs112
                n2261 [knob] N=5 score=0.9886 best-subtree=0.9886 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be1 si -> 256x256x32 sg8x4 pf4 wgs0 be1
                  n2320 [knob] N=1 score=0.8484 best-subtree=0.8484 knob cache_pf on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs0 cp1
                  n2350 [knob] N=3 score=0.9188 best-subtree=0.9188 knob wgs on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x16 sg8x4 pf2 wgs112
                    n2587 [knob] N=1 score=0.3357 best-subtree=0.3357 knob cache_a on k_grouped: 256x256x16 sg8x4 pf2 wgs112 -> 256x256x16 sg8x4 pf2 wgs112 ca4
                    n2664 [knob] N=1 score=0.9004 best-subtree=0.9004 knob prefetch on k_grouped: 256x256x16 sg8x4 pf2 wgs112 -> 256x256x16 sg8x4 pf4 wgs112
            n2669 [knob] N=3 score=0.9794 best-subtree=0.9794 knob tile_k on k_grouped: 256x256x16 sg8x4 pf2 wgs0 -> 256x256x32 sg8x4 pf2 wgs0
              n2794 [knob] N=1 score=0.9112 best-subtree=0.9112 knob tile on k_grouped: 256x256x32 sg8x4 pf2 wgs0 -> 128x128x32 sg4x2 pf2 wgs0
              n2932 [knob] N=1 score=0.9535 best-subtree=0.9535 knob skip_idle on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs22
        n670 [knob] N=22 score=0.9856 best-subtree=0.9863 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 256x256x32 sg8x4 pf4 wgs0 be2 
          n704 [knob] N=4 score=0.9404 best-subtree=0.9468 knob sg on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg4x8 pf3 wgs0
            n1054 [knob] N=2 score=0.9468 best-subtree=0.9468 knob prefetch on k_grouped: 256x256x16 sg4x8 pf3 wgs0 -> 256x256x16 sg4x8 pf2 wgs0
              n2530 [knob] N=1 score=0.9459 best-subtree=0.9459 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf2 wgs224
            n1422 [knob] N=1 score=0.7620 best-subtree=0.7620 knob cache_a on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
          n817 [knob] N=16 score=0.9816 best-subtree=0.9863 knob tile_k on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0
            n891 [knob] N=11 score=0.9684 best-subtree=0.9863 knob prefetch on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs0
              n1171 [knob] N=5 score=0.9513 best-subtree=0.9863 knob cache_b on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs0 cb1
                n1706 [knob] N=3 score=0.9863 best-subtree=0.9863 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 s
                  n2823 [knob] N=1 score=0.7040 best-subtree=0.7040 knob cache_b on k_grouped: 256x256x32 sg8x4 pf3 wgs0 cb1 -> 256x256x32 sg8x4 pf3 wgs0 cb3
                  n2923 [knob] N=1 score=0.8470 best-subtree=0.8470 knob cache_pf on m_rowB: 256x256x32 sg4x8 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224
                n1758 [knob] N=1 score=0.7037 best-subtree=0.7037 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg16x4 pf3 wgs224 be2
              n1520 [knob] N=5 score=0.9705 best-subtree=0.9770 knob wgs on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x32 sg8x4 pf3 wgs224
                n1568 [knob] N=1 score=0.9751 best-subtree=0.9751 knob barrier on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf3 wgs0 
                n1849v1 [llm] N=1 score=0.9710 best-subtree=0.9710 Work-groups that run at once are now counted through a new Cfg member `kResidentWgs` (56, 
                n1849v2 [llm] N=1 score=0.9631 best-subtree=0.9631 In the forward and grad_input mainloop (barrier span 2), the K loop now runs pairs of K ti
                n1849v3 [llm] N=1 score=0.9770 best-subtree=0.9770 The grad_weight kernel now finds each tile's group with a closed-form `Scheduler::locate_f
            n1008 [knob] N=3 score=0.9382 best-subtree=0.9382 knob wgs on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf4 wgs168 be
              n1302 [knob] N=1 score=0.6198 best-subtree=0.6198 knob tile_k on k_grouped: 256x256x32 sg8x4 pf3 wgs0 -> 256x256x64 sg8x4 pf2 wgs0
              n2708 [knob] N=1 score=0.9380 best-subtree=0.9380 knob barrier on m_colB: 256x256x32 sg8x4 pf4 wgs168 be2 si ca1 -> 256x256x32 sg8x4 pf4 wgs
            n2618 [knob] N=1 score=0.5276 best-subtree=0.5276 knob cache_a on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si ca1 -> 256x256x32 sg8x4 pf4 wgs0 
          n1675 [knob] N=1 score=0.3573 best-subtree=0.3573 knob cache_b on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 cb4
        n1090 [knob] N=1 score=0.8332 best-subtree=0.8332 knob tile on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 64x256x16 sg2x8 pf3 wgs0
        n2361 [knob] N=4 score=0.9220 best-subtree=0.9307 knob tile on m_colB: 256x256x32 sg8x4 pf4 wgs0 be2 si -> 512x128x32 sg16x2 pf4 wgs0 be2 si
          n2405 [knob] N=1 score=0.8802 best-subtree=0.8802 knob skip_idle on m_colB: 512x128x32 sg16x2 pf4 wgs0 be2 si -> 512x128x32 sg16x2 pf4 wgs0 
          n2466 [knob] N=2 score=0.9100 best-subtree=0.9307 knob sg on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg4x8 pf3 wgs224 be2 s
            n2889 [knob] N=1 score=0.9307 best-subtree=0.9307 knob sg on m_colB: 512x128x32 sg16x2 pf4 wgs0 be2 si -> 512x128x32 sg8x4 pf4 wgs0 be2 si
      n501 [knob] N=9 score=0.9480 best-subtree=0.9480 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf1 wgs0
        n612 [knob] N=1 score=0.6871 best-subtree=0.6871 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg16x4 pf3 wgs224 be2
        n840 [knob] N=7 score=0.9187 best-subtree=0.9273 knob wgs on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs224 be2 si
          n1011 [knob] N=5 score=0.9273 best-subtree=0.9273 knob cache_b on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf3 wgs224 
            n1523 [knob] N=3 score=0.8451 best-subtree=0.8463 knob wgs on k_grouped: 256x256x16 sg8x4 pf1 wgs0 -> 256x256x16 sg8x4 pf1 wgs112
              n2471 [knob] N=1 score=0.8453 best-subtree=0.8453 knob cache_a on m_colB: 256x256x32 sg8x4 pf3 wgs224 be2 si cb1 -> 256x256x32 sg8x4 pf3 wgs
              n2975 [knob] N=1 score=0.8463 best-subtree=0.8463 knob barrier on k_grouped: 256x256x16 sg8x4 pf1 wgs112 -> 256x256x16 sg8x4 pf1 wgs112 be3
            n1844 [knob] N=1 score=0.7080 best-subtree=0.7080 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x64 sg8x4 pf2 wgs224 b
          n1194 [knob] N=1 score=0.8534 best-subtree=0.8534 knob prefetch on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x32 sg8x4 pf1 wgs224
      n740 [knob] N=1 score=0.7406 best-subtree=0.7406 knob tile_k on m_rowB: 256x256x32 sg8x4 pf3 wgs224 be2 si -> 256x256x64 sg8x4 pf2 wgs224 b
      n2080 [knob] N=1 score=0.6832 best-subtree=0.6832 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
    n426 [knob] N=7 score=0.9334 best-subtree=0.9363 knob tile on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 128x256x32 sg4x8 pf3 wgs0 be2 si
      n476 [knob] N=3 score=0.9272 best-subtree=0.9272 knob barrier on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be4 
        n1341 [knob] N=1 score=0.9248 best-subtree=0.9248 knob tile_k on m_colB: 128x256x32 sg4x8 pf3 wgs0 be2 si -> 128x256x64 sg4x8 pf2 wgs0 be2 s
        n2770 [knob] N=1 score=0.9153 best-subtree=0.9153 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be3
      n774 [knob] N=3 score=0.9363 best-subtree=0.9363 knob prefetch on m_colB: 128x256x32 sg4x8 pf3 wgs0 be2 si -> 128x256x32 sg4x8 pf4 wgs0 be2
        n968 [knob] N=1 score=0.6396 best-subtree=0.6396 knob cache_b on m_colB: 128x256x32 sg4x8 pf4 wgs0 be2 si -> 128x256x32 sg4x8 pf4 wgs0 be2 
        n1773 [knob] N=1 score=0.9313 best-subtree=0.9313 knob prefetch on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf4 wgs0
    n514 [knob] N=4 score=0.9061 best-subtree=0.9068 knob cache_pf on m_colB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg8x4 pf3 wgs0 be2
      n578 [knob] N=2 score=0.9068 best-subtree=0.9068 knob barrier on k_grouped: 256x256x16 sg8x4 pf3 wgs0 -> 256x256x16 sg8x4 pf3 wgs0 be2
        n2760 [knob] N=1 score=0.6590 best-subtree=0.6590 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
      n1248 [knob] N=1 score=0.6588 best-subtree=0.6588 knob tile on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 64x128x32 sg2x2 pf3 wgs0 be2 si
    n1614 [knob] N=1 score=0.7200 best-subtree=0.7200 knob grf on m_rowB: 256x256x32 sg8x4 pf3 wgs0 be2 si -> 256x256x32 sg16x4 pf3 wgs56 be2 si
```

Widening at the end: alpha = 0.300 (root visits 3123).

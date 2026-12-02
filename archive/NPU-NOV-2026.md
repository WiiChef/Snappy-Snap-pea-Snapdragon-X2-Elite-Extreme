# Hexagon NPU: Qwen3.6-35B-A3B on the X2 Elite Extreme NPU

November 2026 work on the **Hexagon v81 NPU** backend of upstream llama.cpp (`ggml-hexagon`). The model is
Qwen3.6-35B-A3B with all weights in **Q4_0**. That is the NPU's fastest type: its int8 HMX path handles Q4_0 directly.

The NPU now beats the GPU on this model, for both decode and prefill.

## Results

| | Upstream (918fe468) | Patched | GPU (qc-latest, same model) |
|---|---|---|---|
| Decode tg128 | 41.8 tok/s | **59.3 tok/s** (+42%) | 51.7 tok/s |
| Prefill pp2048 @ -ub 512 | 986 | **1384** | 808 (pp512) |
| Prefill pp2048 @ -ub 1024 | 1239 | **1685** | |
| Prefill pp2048 @ -ub 2048 | 975 | **1867** (+91%) | |

**Accuracy.** Measured as KLD against the CPU backend with `llama-perplexity --kl-divergence`, 20 × 128 tokens
([scripts/npu/kl.ps1](../scripts/npu/kl.ps1)).

- Decode path (`-ub 1`): 0.0135, with top-1 agreement at 96.9%. The unfused upstream build scores 0.0119, so the fusions are within noise.
- Prefill path (`-ub 128`, all fusions): 0.0454, the same with each fusion turned on or off.

Greedy text is deterministic from run to run.

The Q4_0 model's greedy output has a near-tie around token 10, so a rounding change (f32 vs f16 accumulation) can flip
that token. Check accuracy with KLD and run-to-run determinism, not by diffing text.

**Op tests** (`test-backend-ops`, our op shapes included): MUL_MAT 1965/1965, MUL_MAT_ID 1036/1036, and the new
MMID_REDUCE cases 10/10.

### Running the GPU and NPU at the same time

Two separate processes, one decode stream on the GPU and one on the NPU, give **~105 tok/s in aggregate**: GPU 54.8
plus NPU ~53. The GPU even runs faster than it does alone (44 → 55). We don't know the mechanism; only a full,
concurrent NPU decode triggers it, so it is probably a governor or interconnect effect.

Splitting one model across both devices is slower than the GPU alone:

- By layers: 37 tok/s.
- Experts on the NPU: 24 tok/s.

Each GPU↔NPU handoff costs about 0.17 ms.

## Hardware facts we measured

- **One NPU.** "cdsp1" resolves to the same domain as cdsp0. The DSP reports 10 threads, 8 HVX contexts, 1 HMX unit
  and 8 MB of VTCM.
- **Read bandwidth:** at least **152 GB/s** with contiguous DMA (lm_head). The GPU's best matvec reaches about 140 GB/s.
- **Decode budget:** about 1.75 GB of weights per token. At 59.3 tok/s that averages ~103 GB/s, against ~150 GB/s when
  streaming. The rest of the time goes to:
  - ~1000 ops per token, each with a 1–2 µs floor (DMA in/out latency, independent of the HVX thread count);
  - GDN state traffic, 4 MB per layer;
  - attention.

  The pure-bandwidth ceiling is ~88 tok/s; a realistic one is ~62.
- **MoE gate/up decode:** a trace shows tiles landing every ~1.9 µs per thread across 8 threads, ~150 GB/s while
  streaming, with HVX 63% busy. The kernel is DMA-bound at the DRAM rate.

## The patch series

The patches are in [patches/npu/](../patches/npu/), 22 of them. They apply with `git am` on upstream llama.cpp
**918fe468** (2026-11-28).

Build with [scripts/npu/build-npu-latest.cmd](../scripts/npu/build-npu-latest.cmd). It needs Hexagon SDK 6.7 and a
self-signed test certificate to sign `libggml-htp.cat`; put your cert's SHA1 in the script.

### Decode (tok/s along the way)

| Patch | What | tg |
|---|---|---|
| 0001 | Cross-expert pipelined small-batch MoE matvec (≤32 routed rows). Upstream used one buffer, no prefetch and a flush after every tile, and drained the pipeline at every expert. | |
| 0002 | Contiguous Q4_0 weight DMA. Tiles are 576 B in DDR but were padded to 640 B in VTCM, which made every weight load a 2D DMA of 576-byte rows; a packed-stride vec_dot reads them unpadded. | 41.8 → 53.9 |
| 0003 | Fuse the MoE router chain (softmax, argsort, get_rows, sum, div) into one op | |
| 0004 | Fuse the expert weighting and sum (MUL + ADD_NX) into MUL_MAT_ID | |
| 0005 | Fuse SWIGLU into the MoE gate/up MUL_MAT_ID_NX | 56.2 |
| 0006 | Dense NX decode matmul pipelined across weights | 56.9 |
| 0007, 0008 | Fix: the allocator aliased the fused output over the freed routing-weights buffer, so greedy output varied from run to run. The weights are now staged in VTCM first. The fused router is made safe for multi-row batches. | 57.2 |
| 0009 | Persistent MUL_MAT_ID expert row map | |
| 0014 | L2-prefetch the op descriptors and the tensor table at batch start. They were read cold after the batch cache invalidate. | 57.85 |
| 0015 | Table lookup for the n_hvx fastdiv values | 57.9 |
| 0016 | matmul-nx decode issues the activation DMA asynchronously | 58.1 |
| 0017 | Fused act quant plus async act DMA for decode MUL_MAT GEMVs | 58.6 |
| 0018 | K-split DMA/compute pipeline for f16 decode GEMVs (router 14.2 → 10.2 µs) | 58.9 |
| 0019, 0020 | GDN decode streams the head state in 32-row blocks (37.1 → 33.6 µs) | 59.3 |
| 0021 | Dense MUL_MAT_NX + SWIGLU fusion for decode (shared expert, HVX epilogue on the VTCM-resident gate/up slots). Opt out with `GGML_HEXAGON_NX_GLU_DECODE=0`. | 59.3 (+0.4%) |

### Prefill (pp2048 at ub 512/1024/2048)

| Patch | What | pp |
|---|---|---|
| 0010–0012 | Int-HMX MUL_MAT_ID pipeline: cross-expert weight DMA, row-chunked jobs, HMX/HVX overlap, and a job order (expert, weight chunk, rows) that rescales each Q4_0 chunk to int8 once | 986/1239/975 → 1300/1515/1645 |
| 0013 | test-backend-ops: MMID_REDUCE prefill sizes | |
| 0022 | Prefill MoE output weighted sum fused into the HMX MUL_MAT_ID (a DSP post-pass, f32 accumulation, weights staged in VTCM, skipped when `out` overlaps `down`), plus a per-job async output scatter. Opt out with `GGML_HEXAGON_HMX_MOE_REDUCE=0`. | → **1384/1685/1867** |

Profile per MoE layer at ub 2048, after the patches (ms):

| MMID gate/up | MMID down (fused) | GDN | qkv | RMS_NORM+MUL | ARGSORT | SWIGLU |
|---|---|---|---|---|---|---|
| 6.79 | 6.39 | 3.02 | 1.90 | 0.74 | 0.62 | 0.39 |

The Q4_0 → int8 weight rescale (HVX) is ~74% of MoE op time. HMX does not start until the HVX workers finish, so the
two don't overlap within a chunk.

## What didn't help (measured and reverted)

- **Knobs:** the defaults are best.
  - Worse: `NHVX` 4/6, `OPFUSION=0`, `MM_SELECT=1`, `POWER_MODE=high_performance`, `DMA64=0`.
  - Neutral: `OPLOWER=0`, `MM_SELECT=2`, `OPPOLL=1`, `OPBATCH=4096`.
- **Rowscale fusion** (folding the routing MUL into the activation scales of MUL_MAT_ID): slower (1200/1429/1442), and
  the model's output was wrong (KLD 0.253) even though the op tests passed.
- **Q4_0 rescale with 2 vrmpy instead of 4:** 4–5% slower. The rescale isn't multiply-bound.
- **HMX thread priority; rescaling on n_hvx-1 threads; the output scatter on the HMX DMA queue** (that one hung the DSP).
- **Chained-descriptor batching** of the output scatter (one dmlink per job instead of one per row): slower.
- **ub 3072/4096:** exceeds the HTP's 3.3 GB vmem per op.
- **Fused act quant + early weight prefetch in decode MUL_MAT_ID_NX:** 77.7 → 77.6 µs. DMA was already saturated.
- **Fused act quant + async act DMA for the MoE down projection:** neutral, measured twice.
- **Folding the GDN gate prep** (ADD + SOFTPLUS + MUL + SIGMOID) into GATED_DELTA_NET: 120 fewer ops per token, but GDN
  grew 37 → 42 µs, a net zero. Op merging only pays when the inputs are already in flight.
- **Register-tree GDN decode step:** correct but slower, because GDN decode is DMA-paced. 16-row state blocks were no
  better than 32.
- **GDN prefill chunk 128:** the chunked kernel is bound by its HVX phase (~26 µs HVX vs ~4 µs HMX per 8-head chunk),
  and per-token work grows with chunk size.
- **Dropping the Q4_0 −8 nibble offset:** at most +0.6% even with wrong output, and it would need a new activation layout.
- **Mixed-type NX fusion** (router f16 + shared-expert gate/up Q4_0 sharing one activation) and **Q4_0 K-split tails**:
  each has ≤2 op floors per layer to gain, and independent DSP ops already overlap.

## Ideas not done

- Fuse SWIGLU into the prefill MMID_NX epilogue (0.39 ms per layer at ub 2048).
- Replace ARGSORT with a top-k (0.62 ms per layer at ub 2048).

## Tools

The scripts are in [scripts/npu/](../scripts/npu/).

| Script | Purpose |
|---|---|
| `npu-sweep.ps1` | llama-bench sweep over tg/pp and env knobs |
| `kl.ps1` | KLD against the CPU backend (decode `-ub 1` or prefill path) |
| `greedy-cmp.ps1` | Greedy-text determinism across runs |
| `pf-prof.ps1`, `hexprof_pf.py`, `hexprof_byname.py` | Per-op DSP profile (`GGML_HEXAGON_PROFILE`), grouped by token count or op name |
| `hextrace_win.py`, `hextrace_phase.py`, `hexops_overlap.py` | Per-thread trace events: phase breakdown (W_DEQUANT / HMX / A_QUANT / O_PROC) and op overlap |

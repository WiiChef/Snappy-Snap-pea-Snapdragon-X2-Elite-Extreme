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

The patches are in [patches/npu/](../patches/npu/), 24 of them. They apply with `git am` on upstream llama.cpp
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
| 0023 | IQ3_XXS/IQ3_S/IQ4_XS/IQ2_S via LUT4 tiles; packed DMA for LUT4 and Q8_0 (for Flash-Next, below; no effect on this Q4_0 model) | |
| 0024 | MoE NX decode: size the per-thread VTCM output region for the pipelined path (Flash-Next; this Q4_0 model already fit) | |
| 0025 | Long-context flash-attention decode: merged KV heads, per-worker K/V DMA (below) | 59.3 (d0), **45.7 at 32k, 26.2 at 131k** |
| 0026, 0027 | KV cache mapped extended (64-bit) so a 262k context no longer splits each graph into 5 batches; q8_0 KV decode on the FP16 HMX kernel (below) | server at `-c 262144`: **58.1 at d512** (was 49.7) |
| 0028 | Prefill accuracy: the GDN (linear-attention) chunked HMX kernel kept the cumulative log-gate in f16, so the decay between tokens lost small gates once it reached the hundreds; it is now stored as f16 hi + lo. Also an HMX store/load sync in the GDN solve, a softplus fix for x < -5, and no W8A8 flash attention with ALiBi | GDN test error max **2.2e-6** over 25 random runs (was up to 1e-2, failing ~1 run in 3); pp2048 1777 → 1823 tok/s |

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

## Long context: Qwen3.6 to 262k (patch 0025)

Decode on one llama-server at growing depth (`-c 262144 -ub 2048`, f16 KV cache, 64 tokens per depth,
[scripts/npu/ctx-sweep.ps1](../scripts/npu/ctx-sweep.ps1); greedy A/B: [greedy-ab.ps1](../scripts/npu/greedy-ab.ps1)):

| Depth | 512 | 4k | 16k | 32k | 64k | 128k | 192k | 262k |
|---|---|---|---|---|---|---|---|---|
| Before 0025 (tok/s) | 49.4 | 46.5 | 38.9 | 32.0 | 23.5 | 15.4 | 11.4 | 9.2 |
| 0025 | 49.7 | 48.1 | 44.2 | 40.0 | 33.8 | 25.7 | 20.7 | 17.4 |
| **0025–0027** | **58.1** | | | **45.7** | | **27.8** | | **18.0** |

Prefill also got faster with 0026: the last 98k-token chunk to 131k ran at 543 tok/s (was 479), and the last 131k-token chunk to 262k at 276 tok/s (was 242).

llama-bench tg32: 38.2 → 45.7 tok/s at 32k and 17.8 → 26.2 at 131k; no change at depth 0.

The model has 10 attention layers with 2 KV heads of 256. llama's KV cache stores both heads in each row, so the FA op
read every head as 512 B rows at a 1024 B stride. That strided DMA ran at half the speed of contiguous rows (930 vs ~490 µs
per layer at 32k), and spreading it over more DMA queues didn't help.

- **Merged KV heads** (`HTP_FA_FLAG_MERGE_KV`): in decode, the kernel reads the two heads as one head of 512 with
  contiguous 1024 B rows. Q is staged block-diagonally (each query head fills its own KV head's 256 columns, zeros
  elsewhere), so one QK product gives every head its own scores. The O store keeps each row's own 256 columns. The
  extra HMX work is free at decode sizes. The FA op at 32k goes from 892 to 488 µs. Opt out with `GGML_HEXAGON_FA_MERGE=0`.
- **Decode-fused step:** softmax (one thread) runs in the same pass as the V and next-K re-layout (the other threads),
  and each worker DMAs its own row slice of K and V two blocks ahead on its own DMA queue.
- The HVX FA path is limited to 1024 KV blocks; longer ops fall back instead of failing on the DSP.

Accuracy: error against the CPU reference stays tiny (NMSE 3.4e-6 at 131k merged vs 2.0e-6 unmerged; the limit is 5e-4).
Greedy text with merge on and off diverges after ~40 tokens of a 25k-token prompt; both are coherent. The merged path
uses smaller KV blocks, so the online softmax rounds differently. `test-backend-ops` with `TBO_FA=1` adds the model's
shapes at 4k–262k (18/18 pass; `TBO_ERR=1` prints the error of passing tests). The full FA suite fails 15–17 of 3437
cases, all q8_0 KV with ALiBi (max_bias 8) on the W8A8 prefill path; the count varies run to run and the cases don't use
these paths.

**Why the server was slower than llama-bench (0026).** At `-c 8192` the server matched llama-bench; at `-c 262144` it
lost ~15% even at depth 512. The DSP maps non-weight buffers into a 32-bit address space, and each op batch may reference
at most 3.2 GB of them. The 5 GB f16 KV cache didn't fit, so every decode graph was split into 5 batches and the KV
buffers were remapped each token (~3 ms per token). Weights were already mapped "extended" (64-bit, reached via DMA).
0026 maps every non-weight buffer of 256 MiB or more the same way, read-write. With that, the whole graph is one batch
again. The full `test-backend-ops` suite with *every* test buffer mapped extended (`GGML_HEXAGON_EXT_ANY=1`) shows no new
failures. Greedy output with it on and off is identical. Opt out with `GGML_HEXAGON_EXT_ANY=0`.

**q8_0 KV cache (0026).** q8_0 KV decode used the HVX kernel (dequantization-bound, 20 tok/s at 32k). It now runs on the
FP16 HMX kernel, which dequantizes the rows in VTCM and also merges the heads: tg32 51.7 / 33.2 / 14.3 tok/s at
4k / 32k / 131k. That is still slower than f16 (the dequantize costs more than the halved reads save), so f16 stays the
default here; q8_0 halves the KV memory (2.7 GB at 262k). `GGML_HEXAGON_FA_Q8_HMX=0` restores the HVX path.

## Second model: Qwen3.8-Flash-Next IQ1_M

Patch 0023 runs a second model on the NPU: Qwen3.8-Flash-Next at IQ1_M. Its experts are IQ2_S, IQ3_XXS and IQ3_S, and
some tensors are IQ4_XS. Upstream's Hexagon backend supports none of these types, so they fell back to the CPU.

| | Decode (192 tokens, greedy) |
|---|---|
| Before 0023 (those types on the CPU) | 6.9 tok/s |
| 0023, LUT4 tiles | 18.7 tok/s |
| 0023, plus packed weight DMA | 19.5 tok/s (code prompt), 19.3 (prose) |
| 0024, MoE output region sized for the pipelined path | **20.5 tok/s** first run, **21.3** warm (code and prose) |
| GPU (OpenCL), for comparison | 13.96 tok/s |
| CPU only | ~10–14 tok/s |

What 0023 does:

- **LUT4 tiles:** the repack re-encodes IQ3_XXS, IQ3_S and IQ4_XS into 32×32 tiles of 4-bit indices into a per-type
  16-entry table. The kernel is the IQ4_NL one with a different table. IQ2_S gets a 4-bit-index tile with signed-16 scales.
- **Packed (contiguous) weight DMA** for the LUT4 types and Q8_0. Tiles are 576 B (LUT4) or 1088 B (Q8_0) but were
  padded to 640/1152 B slots in VTCM, so every load was a 2D DMA. That DMA caps at ~107–115 GB/s; a contiguous one
  reaches ~150 GB/s. The packed kernels read the tiles at their natural stride with unaligned HVX loads. Patch 0002 did
  the same for Q4_0.
- **Tests:** `test-backend-ops` with `TBO_SK=1` (34/34) and `TBO_LUT=1` (72/72) adds these types at the model's shapes;
  the full MUL_MAT suite passes (2161/2161). `TBO_BW=1` adds large GEMVs for measuring DMA bandwidth.

**0024:** the pipelined MoE gate/up kernel keeps all 10 experts' outputs for both weights in VTCM (5 KB per thread here), but
the layout gave each thread 4 KB, so the op silently ran the unpipelined fallback. Sizing the region for it cut gate/up from
12.9 to 10.3 ms per token.

Per-token profile after 0023 (DSP-measured): expert gate/up ~13 ms, MoE down ~4 ms, the q8_0 layers ~6.3 ms, and the
q6_K output head 3.65 ms. The LUT4 re-encode doubles IQ2_S (2.5 → 5 bpw) and inflates IQ3 to 4.5 bpw, so tiles at the
native width are the next big lever.

Load-balancing the MoE partition across threads and split-K were both tried and gave nothing: decode is bound by DMA.
Retried after 0024, the balanced (expert, tile) partition gained ~0.5% (21.4 vs 21.3), not worth the code.

## Memory bandwidth: how much of the 228 GB/s can each unit read?

The X2 Elite Extreme's LPDDR5X-9523 on a 192-bit bus is rated at **228 GB/s**. We measured with
[scripts/membw/](../scripts/membw/): `membw.c` (CPU, NEON, threads) and `gpubw.c` (OpenCL).

| Reader | Read GB/s |
|---|---|
| CPU, 1 thread | 81 |
| CPU, 8 threads | 150 |
| CPU, 12–18 threads | ~183 |
| CPU write, 18 threads | 77 |
| NPU (contiguous DMA, any thread count) | ~150 |
| GPU, OpenCL buffer reads | ~103–108 average, 121–130 best run |
| GPU, image1d_buffer (texture) | 35–72 |
| CPU + NPU at the same time | ~64 + ~137 ≈ **200** |
| GPU + CPU at the same time | 74.5 + 119 ≈ **194** |

The whole SoC tops out at ~195–200 GB/s, 85–88% of the rated figure, which is normal for LPDDR. No single unit gets
there alone. The NPU's ~150 GB/s is its own port limit: a DDR bandwidth vote through the HAP power API changed nothing.

Build: `membw.c` with clang (`clang -O2 membw.c -o membw.exe`, ARM64), `gpubw.c` with any OpenCL 3.0 headers plus
`OpenCL.lib`. Usage is in each file's first lines.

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


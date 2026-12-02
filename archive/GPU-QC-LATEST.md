# Adreno GPU on Qualcomm's latest fork: IQ experts and Q4_0 decode

November 2026 work on Qualcomm's llama.cpp fork, **main `opencl/x2-unified-everything` @ 8d032b7b6** (2026-11-27),
with `hq/qwen4exp-qsa-select-all-skip` merged in. This is separate from the Q6_K + MTP setup in the [README](../README.md),
which stays on the older 8085b4e base. Two models:

- **Flash-Next IQ1_M** (`qwen4exp` architecture: n-gram table, QSA, hyper-connections, GDN, MTP), with experts in iq2_s, iq3_xxs, iq3_s, iq4_nl and q2_0.
- **Qwen3.6-35B-A3B Q4_0**, the same file as the [NPU work](NPU-NOV-2026.md).

## Results

| Model | Before | After |
|---|---|---|
| Flash-Next IQ1_M, decode tg128 | 8.45 tok/s (experts fall back to CPU) / 10.75 (plain IQ kernels) | **13.96 tok/s** |
| Qwen3.6-35B-A3B Q4_0, decode tg128 | 44.1 tok/s | **51.7 tok/s** (+17%) |

The IQ1_M figure matches the Mac mini reference (13.9 tok/s) and beats the CPU-only build (13.0). Settings:
`-ngl 99 -fa 1 -lm mmap -fit off`, with `GGML_OPENCL_MOE_EXPERIMENTAL_BATCH=1` for the IQ experts.

`-fit off` matters: OpenCL reports only 24,379 MB of global memory, so auto-fit puts the experts on the CPU.

## The patch series

The patches are in [patches/gpu-qc-latest/](../patches/gpu-qc-latest/), 11 of them. They apply with `git am` on top of
Qualcomm's `8d032b7b6` after merging `hq/qwen4exp-qsa-select-all-skip` (our merge commit was 2303d12a2). Build with
[scripts/gpu-qc-latest/build-qc-latest.cmd](../scripts/gpu-qc-latest/build-qc-latest.cmd); set your vcpkg path in it.

| Patch | What | Effect |
|---|---|---|
| 0001 | Build: skip the duplicate Adreno bin-kernel fetch block | builds on Windows ARM64 |
| 0002–0004 | IQ expert MUL_MAT_ID kernels (iq2_s, iq3_xxs, iq3_s, iq4_xs, iq4_nl), broadcast routing fix, 4 subgroups for iq3_xxs | experts on the GPU instead of the CPU |
| 0005 | Keep 3D q2_0 experts in the plain block layout. Main stores q2_0 split (scales, then quants), which turned the output into "3333…". | correct output, 10.75 tok/s |
| 0006, 0007 | Transposed-layout expert GEMVs for iq3_xxs, iq2_s, iq3_s and iq4_nl. See below. | 10.75 → 13.16 tok/s |
| 0008 | Skip the Q4_0 GLU fusion for narrow FFNs (M < 4096). The shared expert (M 512) ran the fused gate+up GEMV on only 4 workgroups: 91 µs vs ~25 µs unfused. | Q4_0: 44.4 → 50.4 |
| 0009 | Fuse the shared-expert gate tail (gate dot + sigmoid + mul + add), 4 kernels → 1 | +0.5%, bit-identical |
| 0010 | Q4_0 split-K gate/up GEMVs defer their reduce into one reduce+swiglu | +0.4%, bit-identical |
| 0011 | Fuse the GDN prelude (q/k l2 norm 4 → 1; gate add+softplus+mul 3 → 1) | +0.4%, KLD equal to unfused |

### Transposed IQ expert kernels (0006, 0007)

A profile showed expert MUL_MAT_ID at only 17–40 GB/s. The dense Q6_K GEMV reached ~105 GB/s on the same run. Two causes:

- divergent codebook grid lookups in constant and local memory;
- per-lane f32 activation reads.

The fix follows the style of Qualcomm's `gemv_moe_*_ns` kernels:

- repack the 3D IQ experts at upload into row-interleaved words;
- one lane per row, with 4 subgroups splitting K;
- grid tables read through `image1d_buffer` (texture cache);
- activations staged in local memory;
- the iq4_nl codebook kept in registers.

`GGML_OPENCL_IQ_TRANS=0` reverts to the plain layout.

| Kernel (10 of 256 experts) | Before | After |
|---|---|---|
| iq3_xxs | 298 µs | 81 µs |
| iq2_s | 155 µs | 85 µs |
| iq3_s | 204 µs | 91 µs |
| iq4_nl | 230 µs | 98 µs |
| q2_0 | 116 µs | 61 µs |

### Hyper-connection matrices to Q8_0 (model-side)

The remaining large cost was the bf16 hyper-connection matmuls: ~17 ms per token, reading 1.26 GB per token as f16.
[scripts/gpu-qc-latest/gguf_hc_q8.py](../scripts/gpu-qc-latest/gguf_hc_q8.py) converts `hc_{attn,ffn}_{up,down}` and
`output_hc_*` to Q8_0 in the GGUF.

- Decode: 12.71 → **13.96 tok/s**, measured in the same session.
- Perplexity: 2.7165 → 2.7170.
- Greedy output: unchanged.

## Where Q4_0 decode time goes now

~19.0 ms of GPU time per 19.8 ms token, across ~1600 kernels per token.

- **GEMVs** run at 116–143 GB/s. The MoE gate, up and down GEMVs sit at ~119 GB/s, against 143 on lm_head. That gap is the biggest remaining lever.
- **About 876 kernels** take under 5 µs each, 2.2 ms in total. Each dispatch we remove saves only ~1 µs.
- **GDN** takes 35 µs × 30 layers, close to the floor set by its 4 MB state.

## What didn't help

- **Split-K M ceiling** 4096/8192/16384, **F16_PL_RB** 2/3 (router), and every `FUSE_*` / `MOE_*` env switch: neutral (50.1–50.6).
- **MoE GEMV with 2 blocks per iteration:** worse (49.3).
- **Deferring all 8 GDN prelude ops into the GDN node:** broke the output (KLD 0.15), because the allocator reuses alpha's buffer for the beta matmul. Patch 0011 fuses only the safe groups.
- **One graph split across GPU and NPU:** see [NPU.md](NPU-NOV-2026.md#running-the-gpu-and-npu-at-the-same-time). Two separate processes are the way to use both.

## Tools

| Script | Purpose |
|---|---|
| `build-qc-latest.cmd` | Configure and build the fork for Windows ARM64 (OpenCL + CPU) |
| `clprof_ops.py`, `clprof_tok.py` | Summarise the OpenCL profiler CSV per kernel and per token |
| `gguf_hc_q8.py` | Convert the hyper-connection matrices of a GGUF to Q8_0 |

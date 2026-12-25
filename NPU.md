# Hexagon NPU: Qwen3.6-35B-A3B with MTP

Patch series for the **Hexagon v81 NPU** backend (`ggml-hexagon`) of upstream llama.cpp, and the MTP speculative
decoding work on top of it. The model is Qwen3.6-35B-A3B, all weights **Q4_0**.

The patches are in [patches/npu/](patches/npu/), 45 of them, for upstream llama.cpp **918fe468** (2026-11-28).
The Qwen4 work continues the series in [patches/qwen4/](patches/qwen4/) (38 patches on top of these); see
[QWEN4.md](QWEN4.md#patches).
Apply them with `git am`.

## Results

| | Upstream 918fe468 | Patched |
|---|---|---|
| Decode, no MTP | 41.8 tok/s | 59.0-59.3 tok/s |
| Decode, gated MTP-4, code / prose | | **74-76 / 64-65 tok/s** |
| Decode at ~16k context, no MTP, code / prose | | 51.5 / 51.7 tok/s |
| Decode at ~16k context, gated MTP-4, code / prose | | **62.9 / 55.1 tok/s** |
| Prefill pp2048 @ ub 512 / 1024 / 2048 | 986 / 1239 / 975 | 1384 / 1685 / 1867 |

The prefill numbers were measured after patch 0022 and not re-run on the full series.

**Op tests** after the MTP patches: MUL_MAT_ID 1073/1073, GATED_DELTA_NET 98/98, SSM_CONV 75/75.

## The patch series

### 0001-0022: decode and prefill kernels

MoE matvec pipelining, contiguous Q4_0 weight DMA, the fused MoE router, expert weighting and SWIGLU, the int-HMX
prefill MUL_MAT_ID pipeline, GDN decode streaming and more. Decode went from 41.8 to 59.3 tok/s and prefill gained up
to +91%. The patch-by-patch table, the profiles and the list of what didn't help are in
[archive/NPU-NOV-2026.md](archive/NPU-NOV-2026.md).

### 0023-0028: more types, long context, precision

| Patch | What |
|---|---|
| 0023 | IQ3_XXS / IQ3_S / IQ4_XS / IQ2_S on the NPU via LUT4 tiles; packed weight DMA for LUT4 and Q8_0 |
| 0024 | Size the MoE NX decode VTCM output region for the pipelined path |
| 0025 | Long-context flash-attention decode: merged KV heads and per-worker K/V DMA |
| 0026, 0027 | Map the KV cache extended; Q8_0 KV decode on the FP16 HMX kernel |
| 0028 | GDN chunked prefill precision; softplus and ALiBi W8A8 fixes |

Details, long-context tables and the Flash-Next numbers: [archive/NPU-LONGCTX-FLASHNEXT.md](archive/NPU-LONGCTX-FLASHNEXT.md).

### 0029-0042: MTP speculative decoding

Speculative decoding verifies 2-5 tokens per step. Upstream's NPU kernels were tuned for 1 token (decode) or hundreds
(prefill), so small verify batches fell onto slow generic paths.

| Patch | What |
|---|---|
| 0029 | Prefetched small-batch paths for MUL_MAT_NX and MUL_MAT_ID_NX (verify batches) |
| 0030 | LRU plan cache, small-batch GDN and 2D matmul paths; `LLAMA_STEP_TIMING` |
| 0031 | Reduced-vocab MTP draft head (`LLAMA_MTP_DRAFT_VOCAB`), greedy verify on the backend, 3/4-column Q4_0 kernels, VTCM output slots for small batches |
| 0032 | GDN small-batch fast path handles the recurrent-state replay after a partial accept |
| 0033 | Fuse CONT(transpose) into SSM_CONV prefill for the replay |
| 0034 | Small-batch MUL_MAT_ID streams packed tiles for single-route experts |
| 0035 | Fuse MoE SWIGLU into small-batch MUL_MAT_ID_NX |
| 0036, 0037 | GDN aux plane: save the state after each verify token so a fully accepted round skips the replay (`GGML_HEXAGON_GDN_AUX`, `=2` checks it against the replay: max diff 3.8e-6) |
| 0038 | Plan cache keyed by graph structure, 16 entries: llama keeps only one graph, so every verify-size change rebuilt it and missed the plan |
| 0039, 0040 | Adaptive draft length (`LLAMA_MTP_ADAPT`, threshold rising with context) for runs without a confidence gate |
| 0041 | MoE verify batches up to 8 rows stay on the HVX small path. A 5-row verify (MTP-4) is 40 routed slots; it used to switch to HMX w8a8 and the small path and fused reduce were capped at 32 slots. MTP-4: 60.6/58.3 → 67.1/62.8 tok/s |
| 0042 | Skip adaptive length when `--spec-draft-p-min` gates drafts: the gate alone is faster |

## Q6_K: Tiel-Coder-35B-A3B (patch 0043)

The accuracy-first model: Tiel-Coder-35B-A3B (a Qwen3.6-35B-A3B fine-tune via Ornith-1.5) with routed experts in
**Q6_K** and everything else in **Q8_0**, 29.8 GB. The same quant class as the GPU's accuracy-first config.

| Tiel Q6_K, short prompts | Code | Prose |
|---|---|---|
| GPU, plain (Q6_K experts, old fork, agent prompts) | 31.9 | |
| GPU, MTP (same) | ≈47.8 | |
| NPU, plain | 36.6 | 36.5 |
| NPU, MTP-2 | 45.1 | 39.5 |
| NPU, MTP-3, gate 0.7, 64k draft vocab, before 0043 | 53.2 | 42.3 |
| **NPU, MTP-3, gate 0.7, 64k draft vocab, 0043** | **55.3** | **44.4** |
| NPU, MTP-4, gate 0.7, 64k draft vocab, 0043 | 53.0 | 42.8 |

Patch 0043:
- **2 GiB weight buffers** (was 1 GiB). The DSP has 64 mapping slots and extended mappings are never evicted; the
  30 GB model at 1 GiB per buffer left too few for the MTP draft context (`fastrpc_mmap failed`, a 4 MB buffer).
- **3/4-column Q6_K kernels** for verify batches: each tile's 8 k-groups are unpacked once for all columns.
  Bit-identical to the 1/2-column kernels; `test-backend-ops` q6_K MUL_MAT 55/55, MUL_MAT_ID 5/5.
- **Q4_0 draft head** when the output head is Q8_0/F16: the 64k-row draft projection was 0.82 of 1.69 ms per draft
  step. Only drafts use it; verify keeps the Q8_0 head. Opt out with `LLAMA_MTP_DRAFT_HEAD_Q4=0`.

Where the time goes (1 token): the Q8_0 dense layers (attn_qkv, output head, ssm_out) cost about as much as the Q6_K
experts, and both run near the DRAM rate. Tiel's acceptance is lower than stock Qwen's (code 162/180 at MTP-3 vs
178/183 on Qwen at MTP-4): its MTP head came from Ornith, not trained on Tiel's own outputs, so self-distilling it is
the next lever. Run with `-lm mmap`; the model must sit on internal storage.

Verify cost by rows (Tiel, profiled, ms per target graph, 1 → 4 rows): routed gate/up experts 4.9 → 13.5,
down experts 2.6 → 7.1, attn_qkv (Q8_0) 5.5 → 7.6, output head (Q8_0) 3.6 → 4.5, GDN 2.5 → 4.2; total 28.5 → 50.7.
At 1 row the experts read at about 112 GB/s and at 4 rows about 120 GB/s (more distinct experts): both are DRAM-bound,
so the Q6_K kernels are no longer the limit. The remaining lever is bytes: the Q8_0 dense layers (attn_qkv, output,
ssm_out: 11 of 28.5 ms) in Q6_K would read about 23% less.

### Long context (patch 0044)

Tiel Q6_K, gated MTP-3, decode on code filler ([ctx-sweep.ps1](scripts/npu/ctx-sweep.ps1)), F16 KV cache:

| Context | 4k | 16k | 32k | 64k | 131k | 196k | 262k |
|---|---|---|---|---|---|---|---|
| Decode tok/s | 65.3 | 54.9 | **39.2** (36.1 before 0044) | 27.7 | 21.6 | 20.8 | 15.7 |
| Prefill tok/s | 820 | 708 | 602 | 477 | 337 | 250 | 195 |

- **Verify rows make attention compute-bound.** Attention over a 32k cache, 10 layers: 5.1 / 6.3 / 11.5 ms for a
  1 / 2 / 4-row batch. One and two rows run near the DRAM rate; four rows do not. So past
  `LLAMA_MTP_LONG_CTX` (default 24576 tokens) patch 0044 drafts at most 2 tokens. By 131k, plain decode and every
  draft length land at about 21.5 tok/s.
- **Q8_0 KV cache is slower:** 27.4 / 12.3 / 7.7 tok/s at 32k / 131k / 262k vs 36.1 / 21.6 / 15.7 with F16.
- **Merging both KV heads for 4-row verify** (`GGML_HEXAGON_FA_MERGE_ROWS=128`): 11.6 vs 11.3 ms, no gain.

### Long-prompt correctness (patch 0045)

Patch 0045 makes `graph_compute` wait for the NPU's queued op batches before returning. llama.cpp writes some graph
inputs (KV-cache slot indices, attention masks) straight into the NPU's host-visible buffer for the next ubatch,
bypassing the backend's sync. Without the wait, the last layers of a ubatch could read the next ubatch's inputs and
store K/V in the wrong cache slots.
- Only prompts longer than one ubatch are affected.
- It costs no measurable speed.
- `GGML_HEXAGON_GRAPH_SYNC=0` restores the old behaviour.

On Qwen4 it was severe: KLD 0.234 instead of 0.048 on a 12k-token test, and long prompts lost content. Details are in
[QWEN4.md](QWEN4.md#long-prompts-input-race-fixed-in-patch-0045). Qwen3.6 was not visibly affected: KLD 0.017 on
the same test, against a run with attention on the CPU.

Current upstream master (f7c9e791, 2026-12-09) is not affected. On the same Qwen4 test, upstream with and
without the sync gives bit-identical results (KLD 0.070; the higher number is upstream's own kernels, not the race).
Upstream has since reworked how the scheduler copies split inputs. The race shows up in this series, which is based
on 918fe468.

## Where the time goes in gated MTP-4

- **Draft step:** about 1.0-1.3 ms on the NPU per drafted token. Host-side sampling and batch setup are about 2 µs.
  - Output projection over the 64k draft vocab: 0.31 ms, 32%. Already Q4_0 and bandwidth-bound.
  - MoE gate and down: 0.22 ms.
  - Attention: 0.17 ms.
- **Verify (NPU time per graph, before patch 0041):** about 34 / 40 / 55 ms for 3 / 4 / 5 rows, against 18 ms for
  1 row. The 5-row step was the outlier: the MoE expert matmuls cost about 10 ms more than at 4 rows, which 0041 fixes.
- **Verify after 0041 (DSP cycles, 1 → 4 / 5 rows):** a 5-row verify graph costs about 2.5× a 1-row decode graph.
  - The routed experts grow 3.8×: more distinct experts get read, so it is bandwidth.
  - GDN grows 2×: the recurrence runs token by token.
  - The dense Q4_0 matmuls grow 2.7× (output head 2.95M → 8.1M cycles, fused attn_qkv 160k → 435k). At 1 row
    they are DMA-bound; at 4 rows they are bound by HVX `vrmpy`. The 4-column kernel already unpacks each weight tile
    once, and 8 `vrmpy` per tile per column is the minimum. HMX w8a8 takes over at 5 rows, about where it breaks even.
  - None of these has a cheap fix left; the remaining lever is acceptance.
- **Prose limit:** prose rounds commit about 2.3 tokens against 3.3 on code, because the draft head is less sure on
  prose and the gate stops it. That is draft-head accuracy, not engine cost.

## What didn't help (MTP)

| Tried | Result |
|---|---|
| Full 248k draft vocabulary | Same acceptance as 64k, slower drafts (code 66.7 vs 71.9 tok/s, MTP-2) |
| 32k draft vocabulary | Loses acceptance: 73.0 / 63.0 vs 74.4 / 64.1 tok/s (gated MTP-4) |
| Looser gate (0.3-0.5) on the first draft only | Prose 60.0-61.3 vs 64.1: rejected rows still cost a verify row |
| Gate 0.5 / 0.85 | 71.5 / 58.8 and 68.6 / 61.0 vs 74.5 / 63.9 at 0.7 |
| Adaptive length together with the gate | About 1.5 tok/s slower than the gate alone |
| MTP-5 / MTP-6 with gates 0.75-0.9 | No better than MTP-4 at 0.7 |
| Raising the GDN replay cap 8 → 10 tokens | No change |
| Keeping MoE verify on HVX above 4 rows without raising the 32-slot cap | Slower (falls to the generic loop) |
| NPU + CPU expert split (Tiel Q6_K): 2 of the 8 routed experts per layer on 12 host threads, NEON kernel reading the NPU's own tiled Q6_K weights, shared-memory handoff | Plain decode +3-4% (37.9 vs 36.2-36.8 tok/s), but gated MTP-3 is slower (49.0 / 40.7 vs 53.3 / 42.5): verify batches stay on the NPU and the spinning host threads cost more than the 1-row steps gain. The CPU share has ~100 µs of fixed cost per layer, and its int8 activations change the greedy text after a few dozen tokens. Kept off. |
| Batching the expert-path DMA (paired 2-tile reads; one output DMA per gate/up op) | Paired reads slower; batched output 36.9 vs 36.6 tok/s (noise). The 120 vs 148 GB/s gap is fixed per-op cost (~15-20 µs), not DMA shape |
| Tiel gated MTP-3, gate 0.6 / 0.8, MTP-4 at 0.8 (code / prose / file-rewrite prompt) | 0.6: 54.1 / 40.2 / 55.1; 0.8: 50.3 / 39.7 / 55.5; MTP-4 0.8: 46.5 / 38.6 / 47.7, vs 0.7: 52.0-52.3 / 41.8-42.2 / 55.3-55.8. Gate 0.6 helps code only, so 0.7 stays |
| MTP plus n-gram drafting (`--spec-type draft-mtp,ngram-mod`) | Code 47.6 vs 52.3 (n-gram drafts 51 more tokens, most rejected), prose 41.8 vs 42.2, file rewrite 54.9 vs 55.3. Same text as MTP alone |

## Ideas not done

- **Fine-tune the MTP head** on the target's own outputs (EAGLE-style self-distillation). Prose is limited by draft
  accuracy; our estimate is prose ~68-71 tok/s if it works.
- **Tree verify** (top-2 at the first uncertain position): the server verifier checks a single draft chain, so it
  needs verifier changes. Estimated ~2%.

## Tools

The scripts are in [scripts/npu/](scripts/npu/).

| Script | Purpose |
|---|---|
| `start-npu-mtp.ps1` | Start llama-server with the fastest config |
| `mtp-bench.ps1` | Decode tok/s and draft acceptance on a code and a prose prompt; `-Long` for long context |
| `draft-vocab.ps1`, `draft-vocab-64k.txt` | Build the frequency-ranked draft vocabulary; the 64k list we use |
| `build-npu-latest.cmd` | Build with the Hexagon SDK 6.7 and sign `libggml-htp.cat` |
| `npu-sweep.ps1` | llama-bench sweep over tg/pp and env knobs |
| `kl.ps1`, `greedy-cmp.ps1` | KLD against the CPU backend; greedy-text determinism |
| `pf-prof.ps1`, `hexprof_*.py`, `hextrace_*.py`, `hexops_overlap.py` | Per-op DSP profiles and per-thread traces (`GGML_HEXAGON_PROFILE`) |

# Qwen4-35B-A3B on Snapdragon X2 Elite Extreme (Hexagon NPU): journal

Running notes, newest last. Machine: Zenbook A16, X2 Elite Extreme, 48 GB RAM, Hexagon v81 NPU (8 HVX, 1 HMX,
8 MB VTCM). Engine: our llama.cpp NPU tree (patches in [NPU.md](../NPU.md)) on branch `qwen4`.

## 2026-12-04

### The model

Qwen4-35B-A3B came out on 2026-12-03 (`Qwen/Qwen4-35B-A3B`). Tested here: `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`
(abliterated, same recipe as ggml-org's GGUFs: hyper-connection, `ssm_alpha/beta` and `ple_conv1d` tensors in BF16,
the n-gram table at Q8_0, or Q5_0 in Q4_K_M). Checksums of the downloaded Q4_K_M and MTP Q8_0 match the repo.

Architecture, from the model card and `src/models/qwen4exp.cpp`:

| Part | Qwen4 | vs Qwen3.6-35B-A3B |
|---|---|---|
| Layers | 40 = 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention), each with MoE | same layout, QSA replaces full attention |
| MoE | 256 experts x 512, 8 routed + 1 shared, hidden 2048 | same |
| Gated DeltaNet | 32 V / 16 QK heads x 128 | same |
| Attention | 16 Q / 2 KV x 256; QSA indexer (4 heads x 128) keeps the top 512 blocks of 4 tokens (2048 tokens) | new indexer |
| Residual | 4-branch hyper-connections, rank 256: residual stream is 4 x 2048; per layer two `hc_*_down_inject` (8192 -> 260) and two `hc_*_up` matmuls, BF16 | new |
| N-gram embedding | `per_layer_token_embd`: 160M rows x 128 (16 heads of 10M bigram/trigram hashes), injected at layer 1 | new, 20B params |
| MTP | 1 layer, "trained with multi-steps", shipped as a separate `mtp-*.gguf` | Tiel's MTP head was borrowed |

Where the bytes are (Q4_K_M, 36.0 GB file): n-gram table 14.1 GB (Q5_0), routed experts 19.5 GB, everything else
~2.4 GB. The table is a `LAYER_INPUT` tensor, so llama keeps it in a CPU_Mapped buffer read from disk on demand
(load log: HTP0 22.65 GB, CPU_Mapped 13.4 GB). Per token it reads 16 rows x 88 B = 1.4 KB of it.
So the NPU side is ~22.6 GB at Q4_K_M; at Q6_K it should be about the size of Tiel Q6_K (28 GB), which ran fine.

### Porting

Upstream added Qwen4 as one commit (`add qwen4`, PR 33626: 451 lines, template/parser/vocab changes); it reuses the
`qwen4exp` architecture our tree already had, so it cherry-picked cleanly onto our NPU branch.

### First run: 2.5 tok/s

Q4_K_M, `-ngl 99 -fa on -lm mmap`, plain decode: **2.52 tok/s**. `GGML_SCHED_DEBUG=2`: ~170 graph splits per token,
almost all `[blk.N.hc_attn_down_inject]` / `[hc_ffn_down_inject]` / `[output_hc_down]` running on the CPU. A weight in
the NPU buffer used by a CPU op is copied (and untiled) every token, 80 times per token.

`GGML_HEXAGON_UNSUPLIST=1` listed the rejected ops: BF16 `MUL_MAT` 8192 -> 260 and 8192 -> 256 (the HC projections),
Q5_0 `GET_ROWS` from the n-gram table (expected, CPU), and the BF16 `ple_conv1d` `SSM_CONV` with its `CONT`/`CPY`.
Codex (gpt-6.2-sol, read-only) read the support path in parallel and pointed at the per-token weight copy.

Cause: float weights with >= 32 rows are repacked as F16 tiles, and the tiled HVX kernel stages a strip covering all
of K per HVX thread. At K = 8192 that is 32 x 8192 x 2 B = 512 KB per strip, which with double buffering over 8
threads does not fit the 8 MB VTCM, so the solver rejected the op. At K = 2048 (indexer, `ssm_beta_alpha`) it fits.

Fix (`c9343345`): float weights wider than 4096 stay untiled and use the streaming BF16 HVX kernel.
**Q4_K_M plain decode 2.52 -> 29.10 tok/s** (llama-bench tg64).

Still on the CPU, once per token: the n-gram gather (cheap) and the BF16 `ple_conv1d` with its `CONT`/`CPY`.

### Where the time goes after the fix (Q4_K_M, 1 token)

NPU profile (`GGML_HEXAGON_PROFILE=1`, llama-cli, ~29 ms of NPU ops per token; the rest is CPU work and handoffs):

| ms/token | What |
|---|---|
| 4.4 | `attn_qkv_gate` (30 GDN layers, Q4_K/Q6_K) |
| 4.4 | routed experts gate+up (`MUL_MAT_ID_NX`) |
| 2.9 | output head (Q6_K, 248k rows) |
| 2.7 | routed experts down |
| 5.9 | the four hyper-connection matmuls x 40 layers (BF16, ~680 MB/token at ~116 GB/s) |
| 1.5 | `ssm_out` |

The HC matmuls now run at about the DRAM rate, so they cost bytes, not kernel time: Q8_0 HC weights would save
~2.9 ms/token (~10%), at some precision cost (the earlier Qwen3.8-Flash-Next work had a `hcq8` variant).
Each token runs as 4 NPU batches: the 1782-op main graph, a 60-op one, and two 2-3 op ones between the CPU
n-gram gather and `ple_conv1d`.

### Higher quants: does keeping the n-gram table off the NPU make Q6_K fit?

Q6_K file: 51.0 GB, of which the n-gram table is 21.8 GB (Q8_0) and the routed experts 26.4 GB. Load log:
**HTP0 29.27 GB, CPU_Mapped 20.75 GB** (the table, paged from disk). The NPU side is about Tiel Q6_K's size.
Made room on C: by moving Tiel Q6_K to D: and deleting the Qwen3.8-Flash-Next files (user's call).

**Yes: Q6_K runs.** llama-bench tg64 25.9 tok/s; through llama-server (256 tokens, greedy) 28.2 / 28.5 tok/s
(code / prose) against 29.9 / 29.8 for Q4_K_M. Q6_K costs only ~5% because the routed experts are a small part of a
Qwen4 token; the BF16 hyper-connections, the dense layers and the output head dominate. Free RAM during the run:
1.6-4.6 GB (the table's touched pages fill the rest as cache); commit 43-45 of 67.6 GB.

The first request after loading pays for the table's page faults from disk: 49 s for a 46-token prompt on the first
Q6_K run, then normal (60-100 tok/s prefill). Bench scripts now send a warmup request first.

Q8_0 (59.4 GB file) is not tried: its NPU side would be ~37.6 GB, above what this 48 GB machine can hold safely.

### Quality: Q4_K_M vs Q6_K

`llama-perplexity` on the NPU, 6 KB English text, 256-token chunks, Q6_K as the reference (no BF16 reference here):
PPL 3.96 (Q6_K) vs 3.98 (Q4_K_M), ratio 1.005 +/- 0.021; **mean KLD 0.131, 99th percentile 1.56, same top token
88.9%**. Short text, so rough, but Q4_K_M visibly diverges from Q6_K; Q6_K is the quality pick.

### MTP

The MTP head ships as a separate sidecar (`mtp-*.gguf`, 2.0 GB at Q8_0), loaded with
`--spec-type draft-mtp -md mtp-Q8_0.gguf`. Its own output head is a full 248k-row Q8_0 copy, read on every draft step
(0.54 GB, ~4.6 ms at DRAM rate). Our reduced-vocab draft head (patch 0031) was only wired into the Qwen3.6 graph;
`661f7211` adds it to the qwen4exp MTP graph. New 64k list from Qwen4's tokenizer
([qwen4-draft-vocab-64k.txt](../scripts/npu/qwen4-draft-vocab-64k.txt); 94% overlap with the Qwen3.6 list).

| tok/s, code / prose (256 tokens, greedy) | Q4_K_M | Q6_K |
|---|---|---|
| Plain | 29.9 / 29.8 | 28.2 / 28.5 |
| Gated MTP-3 (p-min 0.7), full draft head | 30.0 / 27.7 | |
| Gated MTP-3 + 64k draft head | **33.9 / 32.5** | 30.2 / 29.7 |
| Gated MTP-2 + 64k draft head | | **30.4 / 30.9** |

Acceptance is high (Q4_K_M code 139/166 = 84%, prose 126/144 = 88%; Tiel's prose was 83%), but MTP gains much less
than on Qwen3.6 (+25-30% there). Profile by row count: the untiled BF16 HC kernel costs ~35 us per op at 1 row,
~60 at 2, ~80 at 3, so a 4-row verify pays for the 80 HC matmuls almost once per row. In `hvx_mm_2d_flat` the
weight DMA for the next row pair is only queued after the compute (the dst DMA shares the queue, so it cannot simply
be pushed earlier), and each activation-row pair redoes the BF16->F32 conversion.

MTP text is not identical to plain greedy (different batch shapes in verify); not yet measured how far.

A side bug worth recording: my bench script used `$n` as the loop counter and `$N` as max_tokens; PowerShell
variables are case-insensitive, so the first requests asked for 1 and 2 tokens. That was the "server stops after one
token" seen early on, not the model.

### Next levers (not done yet)

1. HC verify cost: double-buffer the weight DMA in `hvx_mm_2d_flat` (separate queue for dst), and a 2x4 BF16 vec-dot
   so each weight pair is converted once for four rows. Or convert HC weights to Q8_0 (half the bytes, fast
   multi-row quant kernels) after a KLD check.
2. QSA: below 2048 tokens the indexer selects everything; skip it there (exact).
3. `ple_conv1d` BF16 conv and the n-gram gather still bounce to the CPU once per token (3 extra NPU batches).

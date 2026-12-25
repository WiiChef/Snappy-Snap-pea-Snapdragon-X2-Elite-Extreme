# Qwen4-35B-A3B on the Hexagon NPU

**76-83 tok/s on code and 66-69 on prose at full Q6_K accuracy, on the NPU alone** (short prompts, greedy). In agent
chats with tools, thinking and normal sampling: **~63 tok/s at 3.5k tokens of context, 56-62 at 29k**. The model's own MTP
head drafts up to three tokens per step and the full model checks them.

Model: [WarCollarIndustries/Qwen4-35B-A3B-Chiseled-GGUF](https://huggingface.co/WarCollarIndustries/Qwen4-35B-A3B-Chiseled-GGUF)
at Q6_K, with its built-in MTP head. The earlier measurements used
[OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF)
`Q6_K.gguf` (47.5 GB, of which 21.8 GB is the Q8_0 per-layer embedding table that is read a few rows at a time),
with the repo's `mtp` sidecar requantized to Q4_0. Full notes: [journal/qwen4-snapdragon.md](journal/qwen4-snapdragon.md).

## Numbers

Agent chats: tools, thinking, the model's default sampling (temp 1.0, top_k 20, top_p 0.95, min_p 0.05), 128k context, the same
model file on both builds, one round per cell:

| Context | 1 greedy draft | Up to 3 sampled drafts | **Now: + merged NPU ops (patches 0058-0069)** |
|---|---|---|---|
| 3.5k | 37.3 tok/s | 50.8 tok/s | **60.9 tok/s** |
| 29k | 33.4 | 45.8 | **56.0** |
| 48k | 28.2 | 47.2 | **57.9** |

The last two columns wrote the same text. Eight other texts: 50.2 -> 62.8 at 3.5k, 51.0 -> 62.5 at 29k. The new 3.5k numbers were measured
with `LLAMA_KV_PAD_SMALL=256`, because the new default (1024) rounds a little differently there and writes other text.

A 29k-token prompt is read in ~39 s (46 s before).

Short prompts: greedy decode, 256 tokens, one code prompt and one prose prompt
([scripts/npu/mtp-bench.ps1](scripts/npu/mtp-bench.ps1)), two rounds per row:

| Setup | Code | Prose |
|---|---|---|
| No MTP | 28.2-29.5 | 28.5-29.6 |
| 1 draft, full draft head | 37.7-38.1 | 34.2-34.4 |
| 1 draft, 64k draft vocab | 38.3-39.5 | 34.9-36.3 |
| Same + [NPU + CPU split](#npu--cpu-split-qwen4-patches-0014-0025) | 44.5-44.7 | 42.4-42.6 |
| Up to 3 drafts, NPU only | 57.8-60.2 | 55.2-57.8 |
| Same, on the 128k server below | 64.0-67.2 | 52.1-54.9 |
| **128k server + patches 0058-0069 (this config)** | **75.7-83.2** | **65.6-68.6** |
| Thinking `high`, 400 tokens, before -> with 0058-0069 | 54.0-56.7 -> 61.0-67.1 | 47.4-50.1 -> 54.4-60.0 |

The last four rows are the Chiseled model, the others earlier builds with the OpenUncensored model. The last three were measured on the server of
[Run it](#run-it) with a 128k context, the others with 8k. The prompts are the same.

- **Output:** the full model checks every draft, so drafting doesn't change what it says beyond the rounding between
  batch sizes: 98.2% of 654 greedy choices were the same without drafts, the rest were near-ties. Sampled drafts go
  through rejection sampling, which keeps the model's own distribution.
- **Accuracy:** mean KLD against exact math (same Q6_K weights, 32-bit activations) is **0.021 for replies and 0.035 for
  prompts**. llama.cpp's own CPU path scores 0.033. The KLD numbers further down are against that CPU path.
  Measured before patches 0058-0069 and not repeated since: their kernels give the same results bit for bit.

## Run it

1. Apply both patch folders to upstream llama.cpp 918fe468, in this order, and build it as in the
   [README](README.md#run-it-qwen36):

   ```powershell
   git am (Get-Item path\to\this-repo\patches\npu\*.patch).FullName
   git am (Get-Item path\to\this-repo\patches\qwen4\*.patch).FullName
   ```

2. Start the server:

   ```powershell
   $env:LLAMA_MTP_DRAFT_VOCAB = "scripts\npu\qwen4-draft-vocab-64k.txt"
   $env:LLAMA_MTP_GATE = "0.4"
   $env:LLAMA_PREFETCH_SYNC = "all"
   llama-server -m Qwen4-35B-A3B-Chiseled-Q6_K.gguf -ngl 99 -t 1 -tb 8 -fa on -lm mmap --jinja `
     -c 131072 -b 4096 -ub 1024 -np 3 -kvu --no-cache-idle-slots --cache-ram 0 -ctxcp 16 `
     --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic --spec-draft-p-min 0.0 `
     --spec-draft-n-ubatch 512
   ```

| Setting | Why |
|---|---|
| `--spec-draft-n-max 3`, `LLAMA_MTP_GATE=0.4` | Up to 3 drafts per step; the 2nd and 3rd only while the draft's own cumulative probability stays at or above 0.4. Before patches 0032-0037, 2-4 drafts were slower than 1 |
| `--spec-draft-sampling probabilistic` | Samples the drafts like the model samples its tokens. Greedy drafts throw many good ones away at temp 1.0 |
| `LLAMA_MTP_DRAFT_VOCAB` | The draft head scores only the 64k listed tokens (built by [draft-vocab.ps1](scripts/npu/draft-vocab.ps1)), +4-6%. A 32k list was as fast but lost prose acceptance |
| `LLAMA_PREFETCH_SYNC=all` | Waits for the per-layer embedding rows of each batch: new text reads at ~700-780 tok/s instead of 108-158, and replies lose ~0.6 ms per step to the drive instead of 1.6 (with patch 0067). `1` waits for prompt batches only |
| no `--backend-sampling` | A token sampled on the NPU comes without the probabilities that rejection sampling needs: 40 instead of 48 tok/s |
| `-ub 1024` | Smaller compute buffers than with 4096, for 128k context in 48 GB of RAM |
| `-np 3 -kvu --no-cache-idle-slots` | Three slots sharing one context: the chat, a side request (title, memory) and the keepalive |

- **Keepalive:** Qualcomm's `libcdsprpc` takes an idle process's weights out of NPU memory after 8-150 s, and the next
  request then starts 30-60 s late. A one-token request every 2 s to the emptiest slot prevents it.
- **Images:** add `--mmproj` with a Qwen4-35B-A3B projector ([Vision](#vision)).
- **Patch 0045 matters:** without it, prompts longer than one ubatch lose content
  ([details](#long-prompts-input-race-fixed-in-patch-0045)).

## Patches

[patches/qwen4](patches/qwen4/) continues [patches/npu](patches/npu/) 0001-0045:

| Patches | What |
|---|---|
| 0001, 0011, 0012 | Upstream llama.cpp's Qwen4 support and two MTP fixes (PRs 33626, 33702, 33778), by their authors |
| 0002-0010, 0013 | Qwen4 on the NPU: hyper-connection weights on the NPU instead of the CPU (2.5 -> 29.1 tok/s), 64k draft vocab, per-layer embedding prefetch, faster 2-row checks, dense prompt matmuls on FP16 HMX |
| 0014-0025 | [NPU + CPU split](#npu--cpu-split-qwen4-patches-0014-0025); these were `patches/npu` 0046-0057 until 2026-12-24 |
| 0026 | Short convolution fused again with the merged qkv+gate matmul: 4.1k-token prompt 768 -> 836 tok/s |
| 0027 | Sparse attention (QSA) reads only the K/V cells the model picked: 33.4 -> 34.5 tok/s at 30k, 19.9 -> 24.6 at 253k |
| 0028, 0029 | CPU split workers sleep when idle |
| 0030, 0031 | `LLAMA_PREFETCH_SYNC` for prompt batches; top_k taken straight from the logits |
| 0032-0034 | Kernels for 1-4 row batches; faster short convolution and Q6_K unpacking for prompts; no LTO for HVX v79+ (it corrupted zeros and tiny values) |
| 0035-0037 | One graph per small batch size; sparse attention from 4k context on; draft length by confidence, sampled drafts with the model's top_p and min_p |
| 0038 | Op tests |
| 0039-0050, 0053-0055, 0057 | Fixes from newer upstream llama.cpp, by their authors: tool calls (an empty text value swallowed the next parameter), grammar, server, scheduler, DFlash2 input ([which and why](journal/qwen4-snapdragon.md)) |
| 0051 | NPU: integers cast to F32 are no longer rounded to F16 (port of the open upstream PR 35591) |
| 0052, 0056 | DFlash2 drafts: stop level `LLAMA_DFLASH_GATE`, sampled with the model's cuts, 64k-row head. 44 tok/s in tool chats against 51 with MTP, level on short code at temperature 0 |
| 0058-0061 | Less waiting between host and NPU: data cache kept between batches, first ops sent early, decode threads for small batches (~5%) |
| 0062-0065, 0068, 0069 | A hyper-connection block, a layer's experts and a linear attention layer each run as one op for up to 4 tokens, same results bit for bit |
| 0066, 0067 | Fewer graph rebuilds (context sizes of small batches rounded up to 1024 cells, `LLAMA_KV_PAD_SMALL=256` for the old rounding); the drive is woken before rows of the per-layer table are read |

*The sections from here on were measured on earlier builds with one greedy draft per step.*

## Thinking on

Thinking defaults to `high` (`reasoning_effort`: `low`, `high`, `xhigh`, or `off`; pass it as
`chat_template_kwargs` in the request or `--chat-template-kwargs` on the server; the Chiseled template wants
`enable_thinking: false` together with `off`). Same config, 512 tokens, two
alternating rounds:

| Setup | Code | Prose | Draft acceptance (code / prose) |
|---|---|---|---|
| Thinking off | 38.4-39.2 | 35.9-37.1 | 92% / 81% |
| **Thinking high** | **37.5-37.9** | **33.2-33.5** | 88% / 69% |
| Thinking high, full draft head (no 64k vocab) | 36.9 | 32.7 | 88% / 71% |

Reasoning text is harder for the MTP head to predict, which costs 2-3% on code and about 8% on prose. The 64k draft
vocab is not the cause: the full head accepts the same share and is slower.

## Vision

The model takes images through the repo's `mmproj` file (`mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf`, 903 MB,
projector `qwen3vl_merger`). The vision encoder runs on the NPU. A 640x400 test image (240 image tokens) was described
correctly: shapes, colors and the text in it.

| | Time |
|---|---|
| Image encode (NPU) | 1.25 s |
| Whole request (275-token prompt incl. image + answer) | 7.7-8.1 s |
| Encoder on the CPU (`--no-mmproj-offload`) | about 2x slower |

- Don't start the server with `--no-warmup` when using images: the first image then pays a one-time ~50 s setup.
- Text generation after the image runs at the usual speed.
- An F16 copy of the projector was no faster than the BF16 original.

## Where the remaining KLD comes from

KLD of the NPU against the same file on the CPU (the CPU against its own baseline gives 0.000):

| Path | KLD |
|---|---|
| Prompt processing, all int8 activations (old default) | 0.051 |
| **Prompt processing, dense matmuls FP16 (new default)** | **0.041** |
| Prompt processing, `GGML_HEXAGON_MM_SELECT=2` (FP16 activations) | **0.031** |
| Decode (HVX, one token at a time) | 0.053 |
| Decode, router on the CPU (31% slower decode) | 0.034 |

- **Prompt processing:** int8 activations are ~40% of the error, mostly in the dense attention, `ssm_out` and
  shared-expert matmuls. Those now run on FP16 HMX by default (KLD 0.051 -> 0.041, same speed). The rest sits in
  the routed experts: `GGML_HEXAGON_MM_SELECT=2` moves everything to FP16 (0.031) at 37% less prefill speed.
- **Decode:** int8 activations are not the cause (a ~15-bit activation kernel changed nothing). About 0.02 comes
  from the MoE router choosing 8 of 256 experts: near-ties flip whenever the sum is computed in a different order,
  even with an exact F32 kernel. A CPU router is bit-identical to the CPU reference, which is why it scores better;
  that is a match to one arithmetic order, not extra precision.
- Moving other op groups (norms, HC mixers, attention, GDN, routing softmax/top-k, elementwise) to the CPU does not
  lower it: the rest is spread across the NPU's F16 arithmetic.

## Long prompts: input race, fixed in patch 0045

Before patch 0045, prompts that span more than one ubatch lost content. With 20 tools in a 3k-token prompt at `-ub 512`, the model could
not list them all. The cause was a race, not precision:
- llama.cpp writes some graph inputs (KV-cache slot indices, attention masks, the indexer and pool inputs) straight into the
  NPU's host-visible buffer for the next ubatch.
- Those writes bypass the backend's `set_tensor` sync, while the NPU may still be running the previous ubatch's queued
  op batches.
- The last layers then read the next ubatch's indices and store K/V into the wrong cache slots.
- Patch 0045 waits for the queue at the end of each graph. `GGML_HEXAGON_GRAPH_SYNC=0` turns it off.

12k tokens of text in 4096-token chunks, `-b 2048 -ub 2048`, KLD against the same file run fully on the CPU:

| Setup | KLD | Prompt pp2048 (@ 8k) | Decode (@ 8k) |
|---|---|---|---|
| NPU, before 0045 | 0.234 | 831 (753) | 26.5 (25.2) |
| NPU, attention on the CPU (old workaround) | 0.049 | 640 (255) | 25.9 (20.0) |
| **NPU, patch 0045** | **0.048** | **842 (759)** | **26.7 (25.2)** |

- The KLD numbers above this section come from 512-token chunks (one ubatch, logits read in between), which never
  hit the race, so they still hold.
- **What looked like fixes:**
  - `-ub 4096`: a short prompt then fits in one ubatch.
  - Attention on the CPU: the CPU splits drain the NPU queue ten times per graph.
- The flash-attention kernel itself is accurate: replaying real attention inputs gives NMSE ~6e-7 against the CPU.
- Current upstream master (f7c9e791) is not affected. There, the sync changes nothing (KLD 0.070 with and without).
  Upstream has since changed how the scheduler copies split inputs.
- Diagnosis tip: `GGML_HEXAGON_BREAK_AFTER='.*'` ends the op batch after every op. If that fixes an accuracy
  problem, look for a batching or ordering bug rather than a kernel bug.

## NPU + CPU split (qwen4 patches 0014-0025)

Not part of the config above: in the server config it added 2-6 tok/s for 12 busy CPU cores, and it hasn't been measured
with three drafts.

The NPU can't read DRAM much faster than ~145 GB/s, and the SoC's limit is ~228 GB/s
(LPDDR5X-9523, 192-bit). The split adds the host CPU's spare bandwidth during decode: the NPU runs as before, and 12 CPU
cores compute part of each big matmul from the NPU's own tiled weights, through a shared mailbox. No weight copy, no
extra RAM.

```powershell
$env:LLAMA_PLE_LATE = "1"; $env:LLAMA_LOCK_TOK_EMBD = "1"
$env:GGML_HEXAGON_CPU_EXPERTS = "2"; $env:GGML_HEXAGON_CPU_THREADS = "12"
$env:GGML_HEXAGON_CPU_DENSE = "28"; $env:GGML_HEXAGON_CPU_PF = "12"
llama-server ... -t 1 -tb 8 --spec-draft-n-max 1 --spec-draft-p-min 0.0 --backend-sampling    # one greedy draft
```

| Variable | What it does |
|---|---|
| `GGML_HEXAGON_CPU_EXPERTS=2` | CPU computes 2 of the 8 routed experts per token (per verify row) |
| `GGML_HEXAGON_CPU_DENSE=28` | CPU computes the last 28% of the output rows of Q6_K matmuls with at least 8192 rows (`attn_qkv_gate`, output head, ...) |
| `GGML_HEXAGON_CPU_THREADS=12` | spinning CPU pool, one thread per Prime core |
| `GGML_HEXAGON_CPU_PF=12` | NEON kernel prefetch distance in tiles (default 4) |
| `LLAMA_PLE_LATE=1` | gathers the per-layer n-gram embedding rows late, so the gather overlaps NPU work |
| `LLAMA_LOCK_TOK_EMBD=1` | locks the 417 MB token embedding in RAM; it was being paged out between tokens |
| `-t 1 -tb 8` | decode's remaining CPU graph ops are tiny, so 1 thread; prefill keeps 8. Plain `-t 1` halves long-prompt prefill (279 -> 125 tok/s on 3.3k tokens) |

Both splits cover 1-3 activation rows, so MTP-1's 2-row verify pass is split too.

Results: greedy, 256 tokens, alternating A/B runs.
- **Plain decode:** 27.0 -> 32.7 tok/s (+21%).
- **MTP-1:** 42.8 / 39.0 -> 44.6 / 42.6 tok/s on code / prose.
- **MTP-2:** 41.8 / 39.4. Slower than MTP-1 even with the split.
- **Server config with 64k context and `-b 4096 -ub 4096`**, two rounds:

| Prompt | NPU only | With split |
|---|---|---|
| 3.3k-token summary: decode | 32.6-34.1 | 35.2-35.5 |
| 3.3k-token summary: prefill | 275-279 | 267-271 |
| Code: decode | 37.6-38.5 | 39.9-40.3 |
| Prose: decode | 28.0-28.6 | 33.9-34.3 |

| KLD vs CPU Q6_K, 8 chunks | NPU only | With split |
|---|---|---|
| `-ub 1` (decode path) | 0.0406 | 0.0361 |
| `-ub 2` (MTP verify path) | 0.0375 | 0.0371 |

The CPU computes in fp32 from int8-quantized activations, which is slightly more accurate than the NPU's path.

### How far the bandwidth goes

Clean probes, nothing else running:

| Reader | GB/s |
|---|---|
| NPU, read-only (SUM_ROWS over 1 GB) | 145 |
| NPU, read + write (CPY / ADD) | 151-164 |
| CPU alone, Q6_K kernel, 12 threads | 187-207 |
| CPU alone, plain read stream | 199-230 |
| NPU + CPU at the same instant | ~185-190 |

When both read at once, the memory controller gives the CPU only ~50 GB/s. That rate holds for both small (126 us)
and large (2.5 ms) CPU shares, so the CPU's share can't grow past ~28% of the dense rows before the NPU waits on it.
Averaged over a whole token, which includes non-matmul ops and host gaps, decode reads ~105 GB/s with the split and
~86 GB/s without.

### Split settings that didn't help

| Tried | Result |
|---|---|
| Splitting the BF16 HC matmuls too (`GGML_HEXAGON_CPU_DENSE_F16`) | 31.1 vs 31.7 tok/s |
| Pinning the pool to Prime cores (`GGML_HEXAGON_CPU_PIN=1`) | 30.0-30.9 vs 31.1 |
| Dense share 25 / 31 / 34 / 40% | flat from 25 to 34% (32.05-32.07 tok/s), worse above |
| Smaller dense threshold (2048 / 4096 rows) | same as 8192 |
| 3 or 4 CPU experts | slower; the CPU runs out of bandwidth |
| Synchronous token-row prefetch (`LLAMA_TOK_PREFETCH=1`) | no gain; the lock fixes the same misses |

## What limits the speed

Decode reads about **3.2 GB of weights per token**, and the NPU already reads at **120-140 GB/s**, close to its
~145 GB/s read limit (the SoC allows ~228 GB/s; see the split above). Single-token profile: 28.4 ms of NPU ops in a ~34 ms token, no gaps between ops.

| Per token | GB | Op bandwidth |
|---|---|---|
| 8 routed experts | 0.83 | 122 GB/s |
| HC projections (4 per layer, BF16) | 0.68 | 135 GB/s |
| `attn_qkv_gate` | 0.62 | 137 GB/s |
| Output head | 0.42 | 142 GB/s |
| `ssm_out` | 0.21 | 125 GB/s |
| Everything else | ~0.4 | |

**Versus Qwen3.6 (~48-55 tok/s at the same Q6_K class):** same shape (40 layers, 2048 hidden, 8 of 256 experts), but
Qwen4 adds the hyper-connection (HC) weights, ~0.68 GB more per token: about 3.2 GB against 2.5 GB. That ratio
predicts ~38 tok/s, which matches what we measure.

Drafting gets past this because the tokens of one step share a single read of the dense weights.
With one draft, a step costs ~45 ms of NPU time against ~31 ms for a plain token. The 2-row dense matmuls cost only +10%
(Q6_K: 148 us at 1 row, 163 at 2), so most of the extra is the second token's own experts.

## What didn't help (at Q6 accuracy)

| Tried | Result |
|---|---|
| HC weights Q8_0, Hadamard-32 rotation (one `MUL_MAT_HADAMARD` op) | KLD 0.058, +1-4% |
| HC weights Q6_K, no rotation | KLD 0.075, +5-9% |
| HC weights Q6_K + Hadamard-32 rotation | KLD 0.069, +5-15%. Fastest, but loses accuracy |
| `attn_qkv_gate` + output head Q5_K | KLD 0.068 |
| Fused split-layout Q8_0 HC kernel | slower than the tiled W8A8 path |
| HMX for 2-row matmuls (`GGML_HEXAGON_HMX_DENSE_MIN=2`) | about half the speed |
| Upstream PLE conv simplification (7dca4a8d) | 5-10% slower on the NPU |
| Unsloth UD-Q6_K (base Qwen4, built-in MTP) | 35.7 / 35.1 with MTP; KLD 0.081 vs its own CPU run |
| Router on the CPU (`GGML_HEXAGON_NAMEFILTER=MUL_MAT:ffn_moe_logits.*`) | decode KLD 0.034, but 26.7 / 24.9 tok/s (-31%); prompt KLD 0.045 |

Requantizing with `llama-quantize ... Q6_K` silently converts the BF16 HC, `ssm_beta_alpha` and `ple_conv1d`
tensors. Pin them with `--tensor-type` or the control alone loses ~0.027 KLD.

## Accuracy settings that cost speed

The default keeps dense prompt matmuls on FP16 HMX (KLD against the CPU: 0.041 for prompts, 0.053 for decode). Every
remaining accuracy gain costs speed:
- `GGML_HEXAGON_MM_SELECT=2`: prompt KLD 0.031, 37% slower prompt processing.
- Router on the CPU: decode KLD 0.034, 31% slower decode.

Known debug-only issue: forcing every `SIGMOID` op to the CPU (`GGML_HEXAGON_OPFILTER=SIGMOID`) breaks the model
(KLD 3.7), while each sigmoid group alone is fine. The NPU config never takes this path.

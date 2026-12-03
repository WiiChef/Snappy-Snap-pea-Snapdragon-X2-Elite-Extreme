# Fastest config: Qwen3.6-35B-A3B Q4_0 on the Hexagon NPU with gated MTP-4 and a 64k draft vocab.
# Measured 74-76 tok/s on code, 64-65 on prose (plain decode 59.0); 62.9 / 55.1 at ~16k context.
# Accuracy-first: -Model Tiel-Coder-35B-A3B-MTP-q6kexp.gguf -NMax 3 (Q6_K experts + Q8_0): 55.3 / 44.4 tok/s.
# Past LLAMA_MTP_LONG_CTX tokens (default 24576) drafts are capped at 2 (patch 0044).
param([string]$Model = 'Qwen3.6-35B-A3B-Q4_0-pure.gguf', [string]$Bin = '.\build\bin', [int]$Ctx = 32768, [int]$Port = 8080,
      [int]$NMax = 4, [string]$DraftVocab = "$PSScriptRoot\draft-vocab-64k.txt")
$env:LLAMA_MTP_DRAFT_VOCAB = (Resolve-Path $DraftVocab).Path
& "$Bin\llama-server.exe" -m $Model -ngl 99 -t 8 -fa on -lm mmap -c $Ctx -np 1 --port $Port `
  --spec-type draft-mtp --spec-draft-n-max $NMax --spec-draft-p-min 0.7 --backend-sampling

# Decode tok/s and draft acceptance on two greedy prompts (code, prose), 256 tokens each.
# Example: mtp-bench.ps1 -Extra "--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.7 --backend-sampling"
# -Long <file> prepends a long document (e.g. ~16k tokens) to both prompts.
param([string]$Model = 'Qwen3.6-35B-A3B-Q4_0-pure.gguf', [string]$Bin = '.\build\bin', [string]$Extra = '',
      [int]$N = 256, [int]$Ctx = 8192, [int]$Port = 8097, [string]$Long = '')
$log = Join-Path $env:TEMP 'mtp-bench-server.log'
$a = "-m $Model -ngl 99 -t 8 -fa on -lm mmap -c $Ctx -np 1 --port $Port --reasoning off --no-warmup $Extra"
$p = Start-Process "$Bin\llama-server.exe" -ArgumentList $a -PassThru -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput "$log.out"
try {
  for ($i = 0; $i -lt 300; $i++) { if ($p.HasExited) { throw "server exited, see $log" }; try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health").status -eq 'ok') { break } } catch {}; Start-Sleep 1 }
  foreach ($prompt in @('Write a Python function that parses an ISO 8601 date string and returns a datetime, with tests.',
                        'Explain how a hash map handles collisions, in detail.')) {
    $content = if ($Long) { (Get-Content -Raw $Long) + "`n`n" + $prompt } else { $prompt }
    $body = @{ messages = @(@{ role = 'user'; content = $content }); max_tokens = $N; temperature = 0; ignore_eos = $true } | ConvertTo-Json -Depth 5
    $t = (Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $body -ContentType 'application/json').timings
    "{0,6:N1} tok/s  draft {1}/{2} accepted  [{3}]" -f $t.predicted_per_second, $t.draft_n_accepted, $t.draft_n, $prompt.Substring(0,30)
  }
} finally { Stop-Process -Id $p.Id -Force -EA 0 }

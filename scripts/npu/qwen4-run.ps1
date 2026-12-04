# One llama-server run on a Qwen4 GGUF: load log summary + code/prose decode. Usage: q4-run.ps1 -Model F -Tag T [-Extra "..."] [-N 256]
param([string]$Model, [string]$Tag, [string]$Extra = '', [int]$MaxTok = 256, [string]$Bin = 'D:\llm\build\qwen4\bin', [int]$Port = 8096, [int]$Ctx = 8192)
$log = "C:\NInfer\sweep\$Tag.err"
$a = "-m $Model -ngl 99 -t 8 -fa on -lm mmap -c $Ctx -np 1 --port $Port --reasoning off --no-warmup $Extra"
$p = Start-Process "$Bin\llama-server.exe" -ArgumentList $a -PassThru -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput "C:\NInfer\sweep\$Tag.out"
$peak = 0
try {
  $ok = $false; for ($i = 0; $i -lt 600; $i++) { if ($p.HasExited) { break }; try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health").status -eq 'ok') { $ok = $true; break } } catch {}; Start-Sleep 1 }
  if (-not $ok) { "$Tag FAILED to start"; Get-Content $log -Tail 15; return }
  Select-String -Path $log -Pattern 'buffer size|graph splits|n_nodes|failed|error|fallback' | select -First 25 | % { $_.Line.Trim() }
  $wb = @{ messages = @(@{ role = 'user'; content = 'Hi' }); max_tokens = 8; temperature = 0 } | ConvertTo-Json -Depth 5
  $null = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $wb -ContentType 'application/json' -TimeoutSec 600
  $pi = 0
  foreach ($prompt in @('Write a Python function that parses an ISO 8601 date string and returns a datetime, with tests.',
                        'Explain how a hash map handles collisions, in detail.')) {
    $pi++
    $body = @{ messages = @(@{ role = 'user'; content = $prompt }); max_tokens = $MaxTok; temperature = 0; ignore_eos = $true } | ConvertTo-Json -Depth 5
    $r = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 600
    Set-Content "C:\NInfer\sweep\$Tag-$pi.txt" $r.choices[0].message.content
    $ws = (Get-Process -Id $p.Id).WorkingSet64 / 1GB; $peak = [math]::Max($peak, $ws)
    "{0} p{1}: {2,6:N1} tok/s  draft {3}/{4}  pp {5:N0} tok/s  ws {6:N1} GB" -f $Tag, $pi, $r.timings.predicted_per_second, $r.timings.draft_n_accepted, $r.timings.draft_n, $r.timings.prompt_per_second, $ws
  }
  $os = Get-CimInstance Win32_OperatingSystem; "free RAM {0:N1} GB, commit used {1:N1}/{2:N1} GB" -f ($os.FreePhysicalMemory/1MB), (($os.TotalVirtualMemorySize-$os.FreeVirtualMemory)/1MB), ($os.TotalVirtualMemorySize/1MB)
} finally { Stop-Process -Id $p.Id -Force -EA 0; Start-Sleep 3 }

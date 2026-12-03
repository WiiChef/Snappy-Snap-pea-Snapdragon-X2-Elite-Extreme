# Power/thermal during one long greedy generation. Samples the Snapdragon energy meters (mW) and thermal zones every second.
# Usage: power-bench.ps1 -Label x -Bin dir -Model gguf [-Extra '...'] [-N 1024]
param([Parameter(Mandatory)][string]$Label, [Parameter(Mandatory)][string]$Bin, [Parameter(Mandatory)][string]$Model,
      [string]$Extra = '', [int]$N = 1024, [int]$Port = 8099, [string]$Load = '-lm mmap', [int]$Cool = 15)
Get-Process llama-* -EA 0 | Stop-Process -Force; Start-Sleep 5
$a = "-m $Model -ngl 99 -t 8 -fa on $Load -c 8192 -np 1 --port $Port --reasoning off --no-warmup $Extra"
$p = Start-Process "$Bin\llama-server.exe" -ArgumentList $a -WorkingDirectory $Bin -PassThru -WindowStyle Hidden `
     -RedirectStandardError "C:\NInfer\logs\pw-$Label.err" -RedirectStandardOutput "C:\NInfer\logs\pw-$Label.out"
function Sample {
  $s = (Get-Counter '\Energy Meter(*)\Power', '\Thermal Zone Information(*)\High Precision Temperature' -EA 0).CounterSamples
  $h = @{}
  foreach ($x in $s) { if ($x.Path -match 'energy meter') { $h[$x.InstanceName] = $x.CookedValue / 1000 } }
  # tz37 reads a constant 89.1 C (not a live sensor); unpopulated zones read 0 K
  $h['tmax'] = (($s | ? { $_.Path -match 'thermal' -and $_.InstanceName -notmatch 'tz37$' -and $_.CookedValue -gt 0 } | % CookedValue | Measure -Max).Maximum / 10) - 273.15
  $h }
function Avg($rows, $k) { ($rows | % { $_[$k] } | Measure -Average).Average }
try {
  for ($i = 0; $i -lt 600; $i++) { if ($p.HasExited) { throw 'server exited' }; try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health").status -eq 'ok') { break } } catch {}; Start-Sleep 1 }
  # warm-up so weights are resident, then let it settle
  $w = @{ messages = @(@{ role = 'user'; content = 'Say hi.' }); max_tokens = 16; temperature = 0 } | ConvertTo-Json -Depth 5
  Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $w -ContentType 'application/json' | Out-Null
  Start-Sleep $Cool
  $idle = 1..5 | % { Sample }
  $body = @{ messages = @(@{ role = 'user'; content = 'Write a Python module implementing an LRU cache, a trie, and a min-heap, each with docstrings and unit tests.' });
             max_tokens = $N; temperature = 0; ignore_eos = $true } | ConvertTo-Json -Depth 5
  $job = Start-ThreadJob { param($u, $b) Invoke-RestMethod $u -Method Post -Body $b -ContentType 'application/json' } -ArgumentList "http://127.0.0.1:$Port/v1/chat/completions", $body
  $rows = @(); while ($job.State -in 'NotStarted', 'Running') { $rows += Sample }
  $r = Receive-Job $job; $t = $r.timings
  $rows = $rows | Select -Skip 1   # drop the prefill second
  $soc = Avg $rows 'soc'; $tps = $t.predicted_per_second
  [pscustomobject]@{
    label = $Label; tok_s = [math]::Round($tps, 1); secs = $rows.Count
    soc_W = [math]::Round($soc, 1); npu_W = [math]::Round((Avg $rows 'npu'), 1); gpu_W = [math]::Round((Avg $rows 'gpu'), 1)
    mem_W = [math]::Round((Avg $rows 'memory'), 1)
    cpu_W = [math]::Round((Avg $rows 'cpu_cluster_0') + (Avg $rows 'cpu_cluster_1') + (Avg $rows 'cpu_cluster_2'), 1)
    system_W = [math]::Round((Avg $rows 'system'), 1); idle_soc_W = [math]::Round((Avg $idle 'soc'), 1); idle_system_W = [math]::Round((Avg $idle 'system'), 1)
    J_per_tok_soc = [math]::Round($soc / $tps, 3); tok_per_J_soc = [math]::Round($tps / $soc, 2)
    t_idle_C = [math]::Round((Avg $idle 'tmax'), 1); t_max_C = [math]::Round(($rows | % { $_['tmax'] } | Measure -Max).Maximum, 1)
    t_end_C = [math]::Round($rows[-1]['tmax'], 1)
  }
} finally { Stop-Process -Id $p.Id -Force -EA 0 }

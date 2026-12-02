# Greedy decode of a long prompt with env A/B (e.g. GGML_HEXAGON_FA_MERGE=0 vs 1); prints the texts and whether they match.
# Usage: greedy-ab.ps1 [-Prompt file] [-Var GGML_HEXAGON_FA_MERGE] [-Vals 0,1] [-N 128] [-Ctx 65536]
param([string]$Prompt = 'C:\NInfer\logs\longprompt.txt', [string]$Var = 'GGML_HEXAGON_FA_MERGE', [string[]]$Vals = @('0', '1'),
      [int]$N = 128, [int]$Ctx = 65536, [int]$Port = 8096,
      [string]$Model = 'C:\llm-models\Qwen3.6-35B-A3B-Q4_0-pure.gguf', [string]$Bin = 'D:\llm\build\npu-latest\bin')
$text = Get-Content $Prompt -Raw
$out = @{}
foreach ($val in $Vals) {
    Set-Item "env:$Var" $val
    $a = "-m $Model -ngl 99 -t 8 -fa on -lm mmap -c $Ctx -np 1 -ub 2048 -b 2048 --port $Port --reasoning off --no-warmup"
    $p = Start-Process "$Bin\llama-server.exe" -ArgumentList $a -WorkingDirectory $Bin -PassThru -WindowStyle Hidden `
         -RedirectStandardOutput "C:\NInfer\logs\greedy-$val.out" -RedirectStandardError "C:\NInfer\logs\greedy-$val.err"
    Remove-Item "env:$Var"
    try {
        $t0 = Get-Date
        while ($true) {
            Start-Sleep 5
            if ($p.HasExited) { "server exited: $($p.ExitCode)"; Get-Content "C:\NInfer\logs\greedy-$val.err" -Tail 8; exit 1 }
            try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3).status -eq 'ok') { break } } catch {}
            if (((Get-Date) - $t0).TotalMinutes -gt 25) { 'load timeout'; exit 1 }
        }
        $body = @{ prompt = $text; n_predict = $N; temperature = 0; cache_prompt = $false; ignore_eos = $true } | ConvertTo-Json -Compress
        $r = Invoke-RestMethod "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 7200
        $out[$val] = $r.content
        '{0}={1}: prompt {2} tok, decode {3:N1} tok/s' -f $Var, $val, $r.timings.prompt_n, $r.timings.predicted_per_second
        ($r.content -replace '\s+', ' ')
    } finally {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        while (Get-Process -Id $p.Id -ErrorAction SilentlyContinue) { Start-Sleep 2 }
    }
}
if ($out[$Vals[0]] -eq $out[$Vals[1]]) { 'MATCH' } else {
    $x = $out[$Vals[0]]; $y = $out[$Vals[1]]; $i = 0
    while ($i -lt [Math]::Min($x.Length, $y.Length) -and $x[$i] -eq $y[$i]) { $i++ }
    "DIFFER at char $i of $($x.Length)/$($y.Length)"
}

# Decode speed vs. context depth on one server: fills the KV cache step by step (prompt = growing token prefix of a
# code filler, so the server's prompt cache reuses everything already processed) and times a 64-token decode at each depth.
# Usage: ctx-sweep.ps1 -Model X.gguf -Label name [-Ctx 262144] [-Depths 512,4096,...] [-Ub 512] [-HostBuf0] [-Extra '...']
param([Parameter(Mandatory)][string]$Model, [Parameter(Mandatory)][string]$Label, [int]$Ctx = 262144,
      [int[]]$Depths = @(512, 4096, 16384, 32768, 65536, 131072, 196608, 262000), [int]$Ub = 512, [int]$N = 64,
      [switch]$HostBuf0, [string]$Extra = '', [int]$Port = 8095, [string]$Bin = 'D:\llm\build\npu-latest\bin')
$log = "C:\NInfer\logs\ctx-$Label"
if ($HostBuf0) { $env:GGML_HEXAGON_HOSTBUF = '0' }
$a = "-m $Model -ngl 99 -t 8 -fa on -lm mmap -c $Ctx -np 1 -ub $Ub -b $([Math]::Max($Ub, 2048)) --port $Port --reasoning off --no-warmup $Extra"
$p = Start-Process "$Bin\llama-server.exe" -ArgumentList $a -WorkingDirectory $Bin -PassThru -WindowStyle Hidden `
     -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
Remove-Item env:GGML_HEXAGON_HOSTBUF -ErrorAction SilentlyContinue
function Mem { $os = Get-CimInstance Win32_OperatingSystem
  'ram_free {0:N1} GB, commit_free {1:N1} GB, C_free {2:N0} GB' -f ($os.FreePhysicalMemory / 1MB), ($os.FreeVirtualMemory / 1MB), ((Get-PSDrive C).Free / 1GB) }
try {
    $t0 = Get-Date
    while ($true) {
        Start-Sleep 5
        if ($p.HasExited) { "server exited: $($p.ExitCode)"; Get-Content "$log.err" -Tail 8; exit 1 }
        try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3).status -eq 'ok') { break } } catch {}
        if (((Get-Date) - $t0).TotalMinutes -gt 25) { 'load timeout'; exit 1 }
    }
    "[$Label] loaded in {0:N0} s, c=$Ctx ub=$Ub; $(Mem)" -f ((Get-Date) - $t0).TotalSeconds
    # filler: llama.cpp sources, repeated until long enough
    $files = Get-ChildItem D:\llm\src\llama-npu-latest\src\*.cpp, D:\llm\src\llama-npu-latest\ggml\src\*.c, D:\llm\src\llama-npu-latest\ggml\src\ggml-hexagon\htp\*.c |
             Sort-Object Length -Descending
    $sb = [System.Text.StringBuilder]::new()
    foreach ($f in $files) { [void]$sb.Append([IO.File]::ReadAllText($f.FullName)); if ($sb.Length -gt 1500000) { break } }
    $text = $sb.ToString(); while ($text.Length -lt 1500000) { $text += "`n" + $text }
    $tok = (Invoke-RestMethod "http://127.0.0.1:$Port/tokenize" -Method Post -ContentType 'application/json' `
            -Body (@{ content = $text } | ConvertTo-Json -Compress)).tokens
    "filler tokens: $($tok.Count)"
    foreach ($d in $Depths) {
        if ($d + $N -gt $Ctx) { $d = $Ctx - $N - 8 }
        if ($d -gt $tok.Count) { "not enough filler for $d"; break }
        $body = @{ prompt = @($tok[0..($d - 1)]); n_predict = $N; temperature = 0; cache_prompt = $true; ignore_eos = $true } | ConvertTo-Json -Compress
        $ts = Get-Date
        try { $r = Invoke-RestMethod "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 21600 }
        catch { "depth $d FAILED after {0:N0} s: $($_.Exception.Message)" -f ((Get-Date) - $ts).TotalSeconds; Get-Content "$log.err" -Tail 6; break }
        $t = $r.timings
        'depth {0,7}  decode {1,5:N1} tok/s  | prefilled {2,6} new tok in {3,7:N1} s ({4,6:N1} tok/s)  | {5}' -f `
            $d, $t.predicted_per_second, $t.prompt_n, ($t.prompt_ms / 1000), $t.prompt_per_second, (Mem)
    }
} finally {
    if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
}

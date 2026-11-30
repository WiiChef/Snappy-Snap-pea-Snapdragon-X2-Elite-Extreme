# NPU decode knob sweep on Qwen3.6-35B-A3B Q4_0: one llama-bench tg run per GGML_HEXAGON_* setting.
# Usage: npu-sweep.ps1 -Sets @('', 'NHVX=4', 'OPFUSION=0;MM_SELECT=1') [-BenchArgs '-p 0 -n 128 -r 1']
param([string[]]$Sets, [string]$BenchArgs = '-p 0 -n 128 -r 1', [string]$Model = 'C:\llm-models\Qwen3.6-35B-A3B-Q4_0-pure.gguf')
Set-Location D:\llm\build\npu-latest\bin
foreach ($s in $Sets) {
    $kv = @($s -split ';' | ? { $_ })
    foreach ($e in $kv) { $k, $v = $e -split '=', 2; Set-Item "env:GGML_HEXAGON_$k" $v }
    $r = & .\llama-bench.exe -m $Model -ngl 99 -t 4 -fa 1 $BenchArgs.Split(' ') 2>&1 | Select-String '\|\s+(tg|pp)\d+\s+\|' | % { (($_.Line -split '\|')[-2]).Trim() }
    $lbl = if ($s) { $s } else { '(default)' }
    '{0,-40} {1}' -f $lbl, ($r -join ' / ')
    foreach ($e in $kv) { $k = ($e -split '=')[0]; Remove-Item "env:GGML_HEXAGON_$k" -ErrorAction SilentlyContinue }
}

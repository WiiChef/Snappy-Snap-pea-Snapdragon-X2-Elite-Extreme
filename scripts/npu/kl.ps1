param([string]$Fusion='', [switch]$Base, [int]$Ub=1)
Push-Location D:\llm\build\npu-latest\bin
$env:GGML_HEXAGON_OPFUSION=$Fusion
$a = @('-m','C:\llm-models\Qwen3.6-35B-A3B-Q4_0-pure.gguf','-ngl','99','-t','4','-fa','on','-f','C:\NInfer\logs\kl-text.txt','-c','128','-b','128','-ub',"$Ub",'--chunks','20')
if ($Base) { $a += @('--kl-divergence-base','C:\NInfer\logs\kl-base.bin') } else { $a += @('--kl-divergence-base','C:\NInfer\logs\kl-base.bin','--kl-divergence') }
.\llama-perplexity.exe @a 2>&1 | Select-String -Pattern 'Mean    KLD|Maximum KLD|Same top p|Final estimate|error' | ForEach-Object { $_.Line.Trim() }
$env:GGML_HEXAGON_OPFUSION=''
Pop-Location

param([string]$Tag='x', [string]$Prompt='C:\NInfer\logs\pf-prompt.txt', [string]$Extra='')
Push-Location D:\llm\build\npu-latest\bin
$env:GGML_HEXAGON_PROFILE='1'
.\llama-cli.exe -m C:\llm-models\Qwen3.6-35B-A3B-Q4_0-pure.gguf -ngl 99 -t 4 -fa on -n 1 --temp 0 -st --reasoning off --chat-template chatml -f $Prompt -v $($Extra.Split(' ',[StringSplitOptions]::RemoveEmptyEntries)) > "C:\NInfer\logs\pf-prof-$Tag.txt" 2>&1
$env:GGML_HEXAGON_PROFILE=''
Pop-Location
python C:\NInfer\src\hexprof_pf.py "C:\NInfer\logs\pf-prof-$Tag.txt" 8


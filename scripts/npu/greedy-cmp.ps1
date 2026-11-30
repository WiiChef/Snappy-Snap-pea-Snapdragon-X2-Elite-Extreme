param([string]$Tag='x')
Push-Location D:\llm\build\npu-latest\bin
.\llama-cli.exe -m C:\llm-models\Qwen3.6-35B-A3B-Q4_0-pure.gguf -ngl 99 -t 4 -fa on -n 60 --temp 0 -st --reasoning off -p 'Write a Python function that returns the n-th Fibonacci number iteratively.' 2>$null > "C:\NInfer\logs\cmp-$Tag.txt"
Pop-Location
python -c "import sys;a=open(sys.argv[1],encoding='utf-8',errors='replace').read();b=open(r'C:\NInfer\logs\cmp-qc-latest.txt',encoding='utf-8',errors='replace').read();f=lambda t:t[t.find('```'):t.find('```')+140];print('same=',f(a)==f(b),len(f(a)))" "C:\NInfer\logs\cmp-$Tag.txt"

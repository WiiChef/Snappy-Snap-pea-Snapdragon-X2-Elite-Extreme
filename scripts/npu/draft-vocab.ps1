# Build a frequency-ranked draft vocab for LLAMA_MTP_DRAFT_VOCAB: tokenize a corpus through llama-server /tokenize,
# keep the $K most frequent ids, fill with the lowest ids up to $K. Output: one id per line, sorted.
param([string[]]$Corpus, [int]$K = 65536, [string]$Out = 'draft-vocab-64k.txt',
      [string]$Model = 'Qwen3.6-35B-A3B-Q4_0-pure.gguf', [string]$Bin = '.\build\bin', [int]$Port = 8098)
$p = Start-Process "$Bin\llama-server.exe" -ArgumentList "-m $Model -ngl 0 -c 512 --port $Port --no-warmup -lm mmap" -PassThru -WindowStyle Hidden
try {
  for ($i = 0; $i -lt 300; $i++) { try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health").status -eq 'ok') { break } } catch {}; Start-Sleep 1 }
  $files = Get-ChildItem $Corpus -Recurse -File -Include *.cpp,*.c,*.h,*.py,*.md,*.js,*.ts,*.json,*.cs,*.ps1,*.txt -EA 0 | ? { $_.Length -lt 400kb }
  $cnt = @{}
  foreach ($f in $files) {
    $t = Get-Content -Raw $f.FullName -EA 0; if (-not $t) { continue }
    if ($t.Length -gt 60000) { $t = $t.Substring(0, 60000) }
    $r = Invoke-RestMethod "http://127.0.0.1:$Port/tokenize" -Method Post -ContentType 'application/json' -Body (@{ content = $t } | ConvertTo-Json)
    foreach ($id in $r.tokens) { $cnt[$id] = 1 + [int]$cnt[$id] }
  }
  $set = [System.Collections.Generic.HashSet[int]]::new(); $list = [System.Collections.Generic.List[int]]::new()
  foreach ($id in ($cnt.GetEnumerator() | Sort-Object Value -Descending | % { [int]$_.Key })) { if ($list.Count -ge $K) { break }; if ($set.Add($id)) { $list.Add($id) } }
  for ($id = 0; $list.Count -lt $K; $id++) { if ($set.Add($id)) { $list.Add($id) } }
  $list.Sort(); $list | Set-Content $Out
  "corpus files $($files.Count), distinct tokens seen $($cnt.Count), wrote $($list.Count) ids"
} finally { Stop-Process -Id $p.Id -Force -EA 0 }

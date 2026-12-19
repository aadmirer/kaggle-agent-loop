# Refresh HANDOFF.md and copy it to clipboard.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
git pull --rebase 2>$null | Out-Null
python tools/update_handoff.py
Get-Content (Join-Path $root "HANDOFF.md") -Raw -Encoding UTF8 | Set-Clipboard
Write-Host "HANDOFF.md copied to clipboard. Paste into the new Claude chat." -ForegroundColor Green
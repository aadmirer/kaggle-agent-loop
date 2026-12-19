# Usage: .\tools\new_project.ps1 <name> [-Activate]
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [switch]$Activate
)
$utf8 = New-Object System.Text.UTF8Encoding($false)
$root = Split-Path -Parent $PSScriptRoot
if ($Name -notmatch '^[A-Za-z0-9._-]+$' -or $Name.StartsWith('_')) { Write-Host "Name: letters, digits, . _ - only; not starting with _" -ForegroundColor Red; return }
$tpl = Join-Path $root "projects\_template"
$dst = Join-Path $root ("projects\" + $Name)
if (Test-Path $dst) { Write-Host "projects\$Name already exists" -ForegroundColor Red; return }
Copy-Item $tpl $dst -Recurse
$rd = Join-Path $dst "README.md"
[IO.File]::WriteAllText($rd, (Get-Content $rd -Raw).Replace("<project name>", $Name), $utf8)

# per-project Kaggle kernel (id must be unique)
$meta = Get-Content (Join-Path $root "kaggle\kernel-metadata.json") -Raw | ConvertFrom-Json
$user = ($meta.id -split '/')[0]
$slug = "agent-" + (($Name.ToLower() -replace '[^a-z0-9]+', '-').Trim('-'))
$meta.id = "$user/$slug"
$meta.title = $slug
New-Item -ItemType Directory -Path (Join-Path $dst "kaggle") -Force | Out-Null
[IO.File]::WriteAllText((Join-Path $dst "kaggle\kernel-metadata.json"), ($meta | ConvertTo-Json -Depth 5), $utf8)
[IO.File]::WriteAllText((Join-Path $dst "kaggle\main.py"), "print('RESULT: FAIL')`nprint('stub - agent will overwrite')`n", $utf8)

if ($Activate) { [IO.File]::WriteAllText((Join-Path $root "projects\ACTIVE"), "$Name`n", $utf8) }
Write-Host "Created projects\$Name  (kaggle id $($meta.id))" -ForegroundColor Green
Write-Host "Edit projects\$Name\goal.md, then git add/commit/push." -ForegroundColor Green
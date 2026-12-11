# Täglicher Lauf des KI-Hedgefonds (wird von der Windows-Aufgabenplanung gestartet).
# Ausgabe landet in data\logs\JJJJ-MM-TT.log
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# Claude Code (für das Pro-Abo-Backend) muss gefunden werden
$env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"
$env:PYTHONIOENCODING = "utf-8"

$logDir = Join-Path $root "data\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ((Get-Date -Format "yyyy-MM-dd") + ".log")

"===== Start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') =====" | Out-File $log -Append -Encoding utf8
& "$root\.venv\Scripts\python.exe" -m hedgefund run *>&1 | Out-File $log -Append -Encoding utf8
"===== Ende $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), Exit-Code $LASTEXITCODE =====" | Out-File $log -Append -Encoding utf8

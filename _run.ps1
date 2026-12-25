param([string]$Script, [string]$Log)
Set-Location "d:\cardio check"
$env:PYTHONIOENCODING = "utf-8"
& ".\.venv\Scripts\python.exe" $Script *> $Log
"EXIT $LASTEXITCODE" | Out-File -Append $Log

Set-Location "d:\cardio check"
$log = "clean_run.log"
"clean start $(Get-Date)" | Out-File $log
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "D:\cardio check*" } | Stop-Process -Force
Start-Sleep 2
Remove-Item -Recurse -Force figures, tables, models, screenshots, __pycache__, results.json, CardioCheck_Report.docx, CardioCheck_Report.pdf -ErrorAction SilentlyContinue
"removed outputs; exists after delete: $(Test-Path models), $(Test-Path figures), $(Test-Path results.json)" | Out-File -Append $log
& ".\.venv\Scripts\python.exe" train.py *>> $log
"TRAIN EXIT $LASTEXITCODE" | Out-File -Append $log
$app = Start-Process ".\.venv\Scripts\python.exe" -ArgumentList "-m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false" -PassThru -WindowStyle Hidden -RedirectStandardOutput streamlit.log -RedirectStandardError streamlit_err.log
Start-Sleep 15
& ".\.venv\Scripts\python.exe" shoot.py *>> $log
"SHOOT EXIT $LASTEXITCODE" | Out-File -Append $log
& ".\.venv\Scripts\python.exe" make_report.py *>> $log
"REPORT EXIT $LASTEXITCODE" | Out-File -Append $log
& ".\.venv\Scripts\python.exe" _dump.py *>> $log
Get-ChildItem -Recurse figures, tables, models, screenshots, results.json, CardioCheck_Report.* | Select-Object FullName, Length | Out-File -Append $log
"ALL DONE $(Get-Date)" | Out-File -Append $log

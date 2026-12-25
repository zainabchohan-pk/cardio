Set-Location "d:\cardio check"
& ".\.venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false *> streamlit.log

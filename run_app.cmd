@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    where python >nul 2>nul
    if errorlevel 1 (
        py -3 -m venv .venv || goto failed
    ) else (
        python -m venv .venv || goto failed
    )
)
if not exist ".venv\ecg-app-dependencies-v1" (
    echo Installing the ECG app dependencies. This can take a few minutes.
    ".venv\Scripts\python.exe" -m pip install -r requirements-app.txt || goto failed
    type nul > ".venv\ecg-app-dependencies-v1"
)
echo If the browser does not open automatically, open the URL printed below.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 0 --server.headless false --browser.gatherUsageStats false || goto failed
popd
exit /b 0

:failed
echo The ECG app could not start. Keep the error above for troubleshooting.
pause
popd
exit /b 1

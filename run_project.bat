@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 goto :error

if not exist ".venv\Scripts\python.exe" (
    echo Creating a Python 3.14 virtual environment...
    where py >nul 2>nul
    if errorlevel 1 (
        echo Python Launcher "py" was not found. Install Python 3.14 with the launcher enabled.
        goto :error
    )
    py -3.14 -m venv .venv
    if errorlevel 1 (
        echo Could not create the virtual environment. Check that Python 3.14 is installed.
        goto :error
    )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :error

echo Installing or verifying project dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo Starting the Streamlit app. Close this window or press Ctrl+C to stop it.
python -m streamlit run app.py --server.headless=false
if errorlevel 1 goto :error
exit /b 0

:error
set "EXIT_CODE=%ERRORLEVEL%"
if "%EXIT_CODE%"=="0" set "EXIT_CODE=1"
echo.
echo Startup failed. Review the error above.
pause
exit /b %EXIT_CODE%

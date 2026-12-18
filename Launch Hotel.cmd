@echo off
cd /d "%~dp0"
set "HOTEL_PY=python"
if exist ".venv\Scripts\python.exe" set "HOTEL_PY=.venv\Scripts\python.exe"
if exist ".python-runtime\env\Scripts\python.exe" set "HOTEL_PY=.python-runtime\env\Scripts\python.exe"
if /i "%~1"=="--desktop" goto desktop
if /i "%~1"=="--check-desktop" goto check
if /i "%~1"=="--check-browser" goto browsercheck
"%HOTEL_PY%" main.py
if errorlevel 1 pause
exit /b

:desktop
set "HOTEL_WINDOW=%HOTEL_PY:python.exe=pythonw.exe%"
if "%HOTEL_WINDOW%"=="python" set "HOTEL_WINDOW=pythonw.exe"
where "%HOTEL_WINDOW%" >nul 2>nul
if exist "%HOTEL_WINDOW%" goto window
if errorlevel 1 goto console
:window
start "" "%HOTEL_WINDOW%" "desktop\open_hotel.pyw"
if errorlevel 1 goto console
exit /b

:browsercheck
"%HOTEL_PY%" main.py --help
exit /b %errorlevel%

:check
"%HOTEL_PY%" desktop\open_hotel.pyw --check
exit /b %errorlevel%

:console
"%HOTEL_PY%" desktop\open_hotel.pyw
if errorlevel 1 pause

@echo off
cd /d "%~dp0"
rem --- Choose the project Python ---
rem We start with the default Python and use a project copy if we find one
set "HOTEL_PY=python"
if exist ".venv\Scripts\python.exe" set "HOTEL_PY=.venv\Scripts\python.exe"
if exist ".python-runtime\env\Scripts\python.exe" set "HOTEL_PY=.python-runtime\env\Scripts\python.exe"
rem --- Choose how to open the app ---
rem We use the first argument to choose the desktop window or a check
if /i "%~1"=="--desktop" goto desktop
if /i "%~1"=="--check-desktop" goto check
if /i "%~1"=="--check-browser" goto browsercheck
rem --- Start the browser version ---
rem With no extra options we start the browser version
"%HOTEL_PY%" main.py
if errorlevel 1 pause
exit /b

:desktop
rem --- Start the desktop version ---
rem We use pythonw for the desktop window so we can run it without a console
set "HOTEL_WINDOW=%HOTEL_PY:python.exe=pythonw.exe%"
if "%HOTEL_WINDOW%"=="python" set "HOTEL_WINDOW=pythonw.exe"
where "%HOTEL_WINDOW%" >nul 2>nul
if exist "%HOTEL_WINDOW%" goto window
if errorlevel 1 goto console
:window
start "" "%HOTEL_WINDOW%" "desktop\open_hotel.pyw"
if errorlevel 1 goto console
exit /b

rem --- Check the browser launcher ---
:browsercheck
"%HOTEL_PY%" main.py --help
exit /b %errorlevel%

rem --- Check the desktop launcher ---
:check
"%HOTEL_PY%" desktop\open_hotel.pyw --check
exit /b %errorlevel%

rem --- Use the console if the window launcher fails ---
:console
"%HOTEL_PY%" desktop\open_hotel.pyw
if errorlevel 1 pause

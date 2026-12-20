@echo off
rem --- Open or check the browser version ---
rem We pass the browser check to the launcher or start the normal browser version
if /i "%~1"=="--check" (
    call "%~dp0Launch Hotel.cmd" --check-browser
) else (
    call "%~dp0Launch Hotel.cmd"
)

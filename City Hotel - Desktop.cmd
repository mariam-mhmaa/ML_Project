@echo off
rem --- Open or check the desktop version ---
rem We ask the same launcher to use the desktop window
if /i "%~1"=="--check" (
    call "%~dp0Launch Hotel.cmd" --check-desktop
) else (
    call "%~dp0Launch Hotel.cmd" --desktop
)

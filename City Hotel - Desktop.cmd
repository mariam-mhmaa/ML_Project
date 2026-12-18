@echo off
if /i "%~1"=="--check" (
    call "%~dp0Launch Hotel.cmd" --check-desktop
) else (
    call "%~dp0Launch Hotel.cmd" --desktop
)

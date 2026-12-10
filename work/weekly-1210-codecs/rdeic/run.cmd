@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "PATH=%~dp0deps\ninja\data\bin;%PATH%"
set "MAX_JOBS=2"
if "%1"=="build" (
    python -B "%~dp0build_torchac.py"
) else (
    python -B "%~dp0codec.py" %*
)
exit /b %errorlevel%

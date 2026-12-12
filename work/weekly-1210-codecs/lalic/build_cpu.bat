@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /LD /O2 /openmp /std:c++17 /fp:precise biwkv_cpu.cpp /link /OUT:biwkv_cpu.dll

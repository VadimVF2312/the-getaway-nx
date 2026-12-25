@echo off
rem Builds the Windows test runner used to check the translated game before the Switch build.
setlocal
set "PORT=%~dp0.."
for %%I in ("%PORT%") do set "PORT=%%~fI"
set "PORTF=%PORT:\=/%"
set "VS=C:\Program Files\Microsoft Visual Studio\2022\Community"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CMAKE=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
set "CLANG=%VS%\VC\Tools\Llvm\x64\bin\clang-cl.exe"
"%CMAKE%" -S "%PORT%" -B "%PORT%\build\pc" -G Ninja -DCMAKE_MAKE_PROGRAM="%NINJA%" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="%CLANG%" -DPS2_GENERATED="%PORTF%/generated/getaway" || exit /b 1
"%CMAKE%" --build "%PORT%\build\pc" || exit /b 1

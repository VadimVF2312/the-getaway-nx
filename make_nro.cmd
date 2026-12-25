@echo off
rem Drop the ISO of the game on this file, or run: make_nro.cmd "The Getaway.iso" [--sd]
setlocal
set "MSYS=C:\devkitPro\msys2"
if defined DEVKITPRO_WIN set "MSYS=%DEVKITPRO_WIN%\msys2"
if not exist "%MSYS%\usr\bin\bash.exe" (
  echo devkitPro was not found in %MSYS%.
  echo Install it from https://devkitpro.org/wiki/Getting_Started and choose Switch Development.
  echo If it is in another folder: set DEVKITPRO_WIN=D:\devkitPro
  pause
  exit /b 1
)
set MSYSTEM=MSYS
set CHERE_INVOKING=1
"%MSYS%\usr\bin\bash.exe" -l "%~dp0scripts/make_nro.sh" %*
set RESULT=%ERRORLEVEL%
if not defined NO_PAUSE pause
exit /b %RESULT%

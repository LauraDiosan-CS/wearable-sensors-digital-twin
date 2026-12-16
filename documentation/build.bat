@echo off
rem Build the report (main.pdf) and the slides (presentation\slides.pdf) in place.
rem
rem usage: build.bat [report ^| slides]      (no argument: both)
rem
rem Needs pdflatex and bibtex (MiKTeX or TeX Live) on PATH, or set MIKTEX_BIN to the folder that holds them, e.g.
rem     set MIKTEX_BIN=C:\path\to\MiKTeX\texmfs\install\miktex\bin\x64
rem Close the PDFs before building: an open PDF cannot be overwritten.
setlocal

if defined MIKTEX_BIN set "PATH=%MIKTEX_BIN%;%PATH%"
where pdflatex >nul 2>nul || (echo pdflatex not found: add it to PATH or set MIKTEX_BIN & exit /b 1)

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=all"
set "FAILED="

if /i "%TARGET%"=="all" goto all
if /i "%TARGET%"=="report" (call :build "%~dp0" main & goto done)
if /i "%TARGET%"=="slides" (call :build "%~dp0presentation" slides & goto done)
echo unknown target "%TARGET%": use report, slides or nothing
exit /b 1

:all
call :build "%~dp0" main
call :build "%~dp0presentation" slides

:done
if defined FAILED (echo. & echo Build failed: %FAILED% & exit /b 1)
exit /b 0


rem :build <folder> <name>  runs pdflatex, bibtex, pdflatex, pdflatex on <name>.tex in <folder>
:build
pushd "%~1"
echo Building %~2.pdf ...
pdflatex -interaction=nonstopmode %~2.tex >nul 2>nul
bibtex %~2 >nul 2>nul
pdflatex -interaction=nonstopmode %~2.tex >nul 2>nul
pdflatex -interaction=nonstopmode %~2.tex >nul 2>nul
findstr /b /c:"!" %~2.log >nul && (
    echo   errors in %~2.log:
    findstr /b /c:"!" %~2.log
    set "FAILED=%FAILED% %~2"
)
findstr /c:"undefined" %~2.log
rem build files other than the log (beamer's .nav, .snm and .vrb are not in .gitignore)
for %%e in (aux bbl blg idx out toc nav snm vrb lof lot loa fls synctex.gz) do if exist %~2.%%e del %~2.%%e
popd
exit /b 0

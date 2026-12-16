@echo off
rem Build the slides (slides.pdf) in place; same as ..\build.bat slides.
rem Needs pdflatex and bibtex on PATH, or MIKTEX_BIN set (see ..\build.bat). Close slides.pdf first.
call "%~dp0..\build.bat" slides
exit /b %errorlevel%

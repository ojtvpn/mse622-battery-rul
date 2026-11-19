@echo off
REM ---------------------------------------------------------------
REM  Live preview for main.tex
REM  Opens main.pdf in SumatraPDF and rebuilds it on every save.
REM  Sumatra reloads by itself - nothing to click.
REM  Leave this window open while editing. Press Ctrl+C to stop.
REM ---------------------------------------------------------------
cd /d "%~dp0"

set "SUMATRA=%LOCALAPPDATA%\SumatraPDF\SumatraPDF.exe"
if not exist "%SUMATRA%" set "SUMATRA=%ProgramFiles%\SumatraPDF\SumatraPDF.exe"

if exist "main.pdf" if exist "%SUMATRA%" (
  start "" "%SUMATRA%" -reuse-instance "main.pdf"
)

echo ================================================
echo   Watching main.tex + references.bib
echo   Save a change and the PDF refreshes itself.
echo   Press Ctrl+C to stop.
echo ================================================
echo.

latexmk -pdf -pvc -view=none -interaction=nonstopmode main.tex

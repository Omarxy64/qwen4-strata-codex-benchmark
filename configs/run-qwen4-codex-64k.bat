@echo off
setlocal
title Strata qwen4-35b-a3b-compact (64K Codex Local)

REM Ensure Strata does not lock itself behind an inherited API key
set "STRATA_API_KEY="

REM Launch Strata bound strictly to localhost (127.0.0.1:8080)
"%LOCALAPPDATA%\Strata\terminal\current\bin\strata.cmd" serve --profile "%LOCALAPPDATA%\Strata\launch\qwen4-codex-64k.json" --host 127.0.0.1 --port 8080
if errorlevel 1 pause

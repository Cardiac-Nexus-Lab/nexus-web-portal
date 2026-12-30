@echo off
cd /d D:\MainProject\MajorProject\nexus-ai-engine
set PY=D:\MainProject\MajorProject\nexus-web-portal\backend\.venv\Scripts\python.exe
set SUMS=data\ecg_arrhythmia\SHA256SUMS.txt
del /q %SUMS% 2>nul
curl.exe -sS -L -C - --retry 30 --retry-delay 10 --retry-all-errors -o %SUMS% https://physionet.org/files/ecg-arrhythmia/1.0.0/SHA256SUMS.txt || goto failed
for %%A in (%SUMS%) do echo checksum list: %%~zA bytes
%PY% -u scripts\validate_ecg_external.py --verify-mirror || goto failed
%PY% -u scripts\validate_ecg_external.py || goto failed
echo RUN_FINISHED_OK
goto :eof
:failed
echo RUN_FAILED

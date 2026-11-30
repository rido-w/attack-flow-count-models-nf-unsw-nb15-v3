@echo off
REM Menjalankan ulang semua notebook reproduksi naskah.
REM Klik dua kali file ini, atau jalankan dari Anaconda Prompt:  JALANKAN_SEMUA.bat [nomor notebook]
REM Contoh: JALANKAN_SEMUA.bat 02 04     atau     JALANKAN_SEMUA.bat --cek
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
    echo Python tidak ditemukan. Buka "Anaconda Prompt", pindah ke folder ini, lalu jalankan:
    echo     python jalankan_semua.py
    pause
    exit /b 1
)
python jalankan_semua.py %*
pause

@echo off
cd /d "%~dp0"
start "" "http://localhost:8765/Simulador_Interativo_Arborizacao_Curitiba.html"
python -m http.server 8765

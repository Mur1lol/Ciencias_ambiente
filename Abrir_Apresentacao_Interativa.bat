@echo off
cd /d "%~dp0"
start "" "http://localhost:8765/Apresentacao_Ilhas_de_Calor_Curitiba.html"
python -m http.server 8765

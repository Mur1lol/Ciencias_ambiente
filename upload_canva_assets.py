import json
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
GRAFICOS_DIR = BASE_DIR / "resultados" / "graficos"

UPLOADS = [
    (
        "01_heatmap_correlacao",
        GRAFICOS_DIR / "01_heatmap_correlacao.png",
        "https://www.canva.com/_blob/upload/ingress/upload/file/agent-tool?_sat=eyJhbGciOiJFZERTQSIsImtpZCI6IjEifQ.eyJqdGkiOiJsS3MwT3dlYkhPT2FwbS0wYndIQktBIiwic3ViIjoiVUFGSFJzMUxGRk06QkFGSFJ1bmx5U1UiLCJpYXQiOjE3OTU5MTg4MDIsImV4cCI6MTc5NTkyMDYwMiwidXNnIjoxLCJhY3QiOiIvX2Jsb2IvdXBsb2FkL2luZ3Jlc3MvdXBsb2FkL2ZpbGUvYWdlbnQtdG9vbCIsIm1vZGUiOiJTSU5HTEVfUkVRVUVTVCJ9.NmYpDL2UFo1Vzk5B4MzDuMrc9D7V432i7PpF1tRlUnQFzclAZyC0ZR5XTavVFroAGtddJWHrUuDuThR6JASyAw",
    ),
    (
        "02_dispersao_regressao_lst",
        GRAFICOS_DIR / "02_dispersao_regressao_lst.png",
        "https://www.canva.com/_blob/upload/ingress/upload/file/agent-tool?_sat=eyJhbGciOiJFZERTQSIsImtpZCI6IjEifQ.eyJqdGkiOiIxOWsyNFdmZngxU3FCTEJEMUlEdFhRIiwic3ViIjoiVUFGSFJzMUxGRk06QkFGSFJ1bmx5U1UiLCJpYXQiOjE3OTU5MTg4MDcsImV4cCI6MTc5NTkyMDYwNywidXNnIjoxLCJhY3QiOiIvX2Jsb2IvdXBsb2FkL2luZ3Jlc3MvdXBsb2FkL2ZpbGUvYWdlbnQtdG9vbCIsIm1vZGUiOiJTSU5HTEVfUkVRVUVTVCJ9.hL5GyiY7hs3jJBcgaiZC0895Dh0WP0ce5_v9QpvurWYj79yNL-yqPqSTlGnLJtRY1xg78LLO3Og7D9qC67azCg",
    ),
    (
        "05_painel_espacial_as_is",
        GRAFICOS_DIR / "05_painel_espacial_as_is.png",
        "https://www.canva.com/_blob/upload/ingress/upload/file/agent-tool?_sat=eyJhbGciOiJFZERTQSIsImtpZCI6IjEifQ.eyJqdGkiOiJxdTZxUVVHR1dJbTdMLXYwLURhR3RnIiwic3ViIjoiVUFGSFJzMUxGRk06QkFGSFJ1bmx5U1UiLCJpYXQiOjE3OTU5MTg4MTEsImV4cCI6MTc5NTkyMDYxMSwidXNnIjoxLCJhY3QiOiIvX2Jsb2IvdXBsb2FkL2luZ3Jlc3MvdXBsb2FkL2ZpbGUvYWdlbnQtdG9vbCIsIm1vZGUiOiJTSU5HTEVfUkVRVUVTVCJ9.aicMK9rA99wfatnqLUoW2F2JyvrTEmy8XwtdxPr-e-87yjUxxZMOrDVQ0vR78IsS-FaXN_pvnP3FpbJtdN4vCg",
    ),
    (
        "06_validacao_espacial_modelos",
        GRAFICOS_DIR / "06_validacao_espacial_modelos.png",
        "https://www.canva.com/_blob/upload/ingress/upload/file/agent-tool?_sat=eyJhbGciOiJFZERTQSIsImtpZCI6IjEifQ.eyJqdGkiOiJUSE0xSms0VEo5WTk2ZUR4NkRmVTl3Iiwic3ViIjoiVUFGSFJzMUxGRk06QkFGSFJ1bmx5U1UiLCJpYXQiOjE3OTU5MTg4MTQsImV4cCI6MTc5NTkyMDYxNCwidXNnIjoxLCJhY3QiOiIvX2Jsb2IvdXBsb2FkL2luZ3Jlc3MvdXBsb2FkL2ZpbGUvYWdlbnQtdG9vbCIsIm1vZGUiOiJTSU5HTEVfUkVRVUVTVCJ9.oGd-AooIfdwKmTDqH5mfIuwvg3XRJvwYVbFRYrCncv1j3iqfkCTHrXYa-Jgx6eIYXYtea8lMMA2qoSf8mAHPAQ",
    ),
    (
        "07_simulacao_cenarios_to_be",
        GRAFICOS_DIR / "07_simulacao_cenarios_to_be.png",
        "https://www.canva.com/_blob/upload/ingress/upload/file/agent-tool?_sat=eyJhbGciOiJFZERTQSIsImtpZCI6IjEifQ.eyJqdGkiOiIxc3lUNGk4UEF4bXA4bXZST3Q5bUVRIiwic3ViIjoiVUFGSFJzMUxGRk06QkFGSFJ1bmx5U1UiLCJpYXQiOjE3OTU5MTg4MTYsImV4cCI6MTc5NTkyMDYxNiwidXNnIjoxLCJhY3QiOiIvX2Jsb2IvdXBsb2FkL2luZ3Jlc3MvdXBsb2FkL2ZpbGUvYWdlbnQtdG9vbCIsIm1vZGUiOiJTSU5HTEVfUkVRVUVTVCJ9.jO5jGQqrb8OQv1TdxIPtJ8lxZNpFO79Tq4NYE_57InTe3GgdNYoW76Vq30BuAbQr7Xm2QNGeHe516DLyu8MFAA",
    ),
    (
        "09_hipotese_a_supressao_vegetal",
        GRAFICOS_DIR / "09_hipotese_a_supressao_vegetal.png",
        "https://www.canva.com/_blob/upload/ingress/upload/file/agent-tool?_sat=eyJhbGciOiJFZERTQSIsImtpZCI6IjEifQ.eyJqdGkiOiJVVnJvS0dNVktBS1JnWDFSX0RHR1V3Iiwic3ViIjoiVUFGSFJzMUxGRk06QkFGSFJ1bmx5U1UiLCJpYXQiOjE3OTU5MTg4MTksImV4cCI6MTc5NTkyMDYxOSwidXNnIjoxLCJhY3QiOiIvX2Jsb2IvdXBsb2FkL2luZ3Jlc3MvdXBsb2FkL2ZpbGUvYWdlbnQtdG9vbCIsIm1vZGUiOiJTSU5HTEVfUkVRVUVTVCJ9.cCUOMdq5hazU6HZi4mZvhFwW055HlrPtj-11BH3BUPK-QhoCYT6SqvYuDsbqy3aY-DodxQeGUrVNhyvtVj-sDw",
    ),
    (
        "10_mapa_qgis_prioridade_arborizacao",
        GRAFICOS_DIR / "10_mapa_qgis_prioridade_arborizacao.png",
        "https://www.canva.com/_blob/upload/ingress/upload/file/agent-tool?_sat=eyJhbGciOiJFZERTQSIsImtpZCI6IjEifQ.eyJqdGkiOiJQR2I4MUhEX0J0aVFRQjNZSnVEV1Z3Iiwic3ViIjoiVUFGSFJzMUxGRk06QkFGSFJ1bmx5U1UiLCJpYXQiOjE3OTU5MTg4MjIsImV4cCI6MTc5NTkyMDYyMiwidXNnIjoxLCJhY3QiOiIvX2Jsb2IvdXBsb2FkL2luZ3Jlc3MvdXBsb2FkL2ZpbGUvYWdlbnQtdG9vbCIsIm1vZGUiOiJTSU5HTEVfUkVRVUVTVCJ9.yhfviXmhMEZMTytKyhYyXmeFtvF_zA4DAxzsB2TJqb3XWkzsl0uTzavyQq3JorT6KbEz-tQq0nbRQVk761KrBA",
    ),
]

results = {}
for name, filepath, url in UPLOADS:
    data = filepath.read_bytes()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode("utf-8")
        print(name, resp.status, body)
        results[name] = json.loads(body)

with open(BASE_DIR / "relatorio" / "canva_uploaded_assets.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

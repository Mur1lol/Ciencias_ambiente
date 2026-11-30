"""
Gera o Site-Apresentação Completo Interativo (Apresentacao_Ilhas_de_Calor_Curitiba.html e Simulador_Interativo_Arborizacao_Curitiba.html):
Estrutura narrativa completa de apresentação acadêmica (UTFPR — Ciências do Ambiente / CDIO):
  Seção 1: O Problema Ambiental, Recorte Espacial e Diagnóstico Inicial (M1)
  Seção 2: Evidência Empírica Interativa — Correlação LST × NDVI / NDBI, Regressão Linear, Spline Cúbica e Validação Espacial (M2/M3)
  Seção 3: Simulador Interativo Multizoom (OpenStreetMap) com Barra Móvel "ATUAL | CENÁRIO", Isotermas, Pontos Críticos, Bairros e Pincel (M4)
  Seção 4: Síntese Comparativa dos Cenários (To-Be vs. Hipótese A), Bairros Prioritários e Limitações Metodológicas
  Seção 5: Referências Bibliográficas e Fontes de Dados (100% reais, verificadas com DOI e links diretos)
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RELATORIO_DIR = BASE_DIR / "relatorio"
MAPAS_DIR = BASE_DIR / "resultados" / "mapas"


def point_in_geom(lon: float, lat: float, geom: dict) -> bool:
    if geom["type"] == "Polygon":
        return MplPath(geom["coordinates"][0]).contains_point((lon, lat))
    elif geom["type"] == "MultiPolygon":
        for poly in geom["coordinates"]:
            if MplPath(poly[0]).contains_point((lon, lat)):
                return True
    return False


def mask_in_geom(gx: np.ndarray, gy: np.ndarray, geom: dict) -> np.ndarray:
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    inside = np.zeros(len(pts), dtype=bool)
    if geom["type"] == "Polygon":
        inside |= MplPath(geom["coordinates"][0]).contains_points(pts)
    elif geom["type"] == "MultiPolygon":
        for poly in geom["coordinates"]:
            inside |= MplPath(poly[0]).contains_points(pts)
    return inside.reshape(gx.shape)


def main():
    df = pd.read_csv(DATA_DIR / "Ilhas_de_Calor_Curitiba_100m.csv")
    with open(DATA_DIR / "bairros_curitiba_centro.geojson", "r", encoding="utf-8") as f:
        gj_bairros = json.load(f)
    with open(RELATORIO_DIR / "modelos_curva_100m.json", "r", encoding="utf-8") as f:
        modelos_json = json.load(f)

    bairros_feats = gj_bairros["features"]
    cell_bairros = []
    for _, row in df.iterrows():
        lo, la = float(row["longitude"]), float(row["latitude"])
        found = "Outro"
        for feat in bairros_feats:
            if point_in_geom(lo, la, feat["geometry"]):
                found = feat["properties"]["nome"]
                break
        cell_bairros.append(found)
    df["bairro"] = cell_bairros

    bairros_validos = sorted([b for b, g in df.groupby("bairro") if b != "Outro" and len(g) >= 3])
    bairro_to_idx = {b: i for i, b in enumerate(bairros_validos)}
    bairros_recorte = [f for f in bairros_feats if f["properties"]["nome"] in bairro_to_idx]

    # Estatísticas reais de cada bairro para o seletor e tabela
    bairro_summary = []
    for b in bairros_validos:
        g = df[df["bairro"] == b]
        p90 = float(df["LST"].quantile(0.90))
        crit_cnt = int(((g["LST"] >= p90) & (g["NDVI"] < 0.20)).sum())
        bairro_summary.append({
            "idx": bairro_to_idx[b],
            "name": b,
            "ha": int(len(g)),
            "lst": round(float(g["LST"].mean()), 2),
            "lst_max": round(float(g["LST"].max()), 2),
            "ndvi": round(float(g["NDVI"].mean()), 3),
            "ndbi": round(float(g["NDBI"].mean()), 3),
            "crit_ha": crit_cnt,
        })

    # Compactar as 2.870 quadras reais: [lon, lat, lst, ndvi, ndbi, bairro_idx]
    cells_compact = []
    for _, r in df.iterrows():
        b_i = bairro_to_idx.get(r["bairro"], -1)
        cells_compact.append([
            round(float(r["longitude"]), 6),
            round(float(r["latitude"]), 6),
            round(float(r["LST"]), 2),
            round(float(r["NDVI"]), 4),
            round(float(r["NDBI"]), 4),
            int(b_i),
            str(r["id"]),
        ])

    # Campo contínuo suave 260x260 para renderização bilinear + isotermas no mapa
    cx_lon, cy_lat = -49.2733, -25.4284
    lon_min, lon_max = -49.3055, -49.2411
    lat_min, lat_max = -25.4568, -25.4000
    N_GRID = 260

    grid_lon = np.linspace(lon_min, lon_max, N_GRID)
    grid_lat = np.linspace(lat_max, lat_min, N_GRID)  # Norte -> Sul
    gx, gy = np.meshgrid(grid_lon, grid_lat)

    pts_lon = df["longitude"].to_numpy()
    pts_lat = df["latitude"].to_numpy()

    m_per_deg_lat = 110780.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(cy_lat))
    dist_m = np.hypot((gx - cx_lon) * m_per_deg_lon, (gy - cy_lat) * m_per_deg_lat)
    circle_mask = dist_m <= 3000.0

    lst_cub = griddata((pts_lon, pts_lat), df["LST"].to_numpy(), (gx, gy), method="cubic")
    lst_near = griddata((pts_lon, pts_lat), df["LST"].to_numpy(), (gx, gy), method="nearest")
    lst_grid = gaussian_filter(np.where(np.isnan(lst_cub), lst_near, lst_cub), sigma=2.0)

    ndvi_cub = griddata((pts_lon, pts_lat), df["NDVI"].to_numpy(), (gx, gy), method="cubic")
    ndvi_near = griddata((pts_lon, pts_lat), df["NDVI"].to_numpy(), (gx, gy), method="nearest")
    ndvi_grid = gaussian_filter(np.where(np.isnan(ndvi_cub), ndvi_near, ndvi_cub), sigma=2.0)

    ndbi_cub = griddata((pts_lon, pts_lat), df["NDBI"].to_numpy(), (gx, gy), method="cubic")
    ndbi_near = griddata((pts_lon, pts_lat), df["NDBI"].to_numpy(), (gx, gy), method="nearest")
    ndbi_grid = gaussian_filter(np.where(np.isnan(ndbi_cub), ndbi_near, ndbi_cub), sigma=2.0)

    bairro_idx_grid = np.full((N_GRID, N_GRID), -1, dtype=np.int16)
    for b_idx, b_name in enumerate(bairros_validos):
        feat = next(f for f in bairros_recorte if f["properties"]["nome"] == b_name)
        m_b = mask_in_geom(gx, gy, feat["geometry"])
        bairro_idx_grid[m_b & circle_mask] = b_idx

    missing_in_circle = circle_mask & (bairro_idx_grid < 0)
    if missing_in_circle.any():
        known_mask = bairro_idx_grid >= 0
        filled_b = griddata(
            (gx[known_mask], gy[known_mask]),
            bairro_idx_grid[known_mask],
            (gx[missing_in_circle], gy[missing_in_circle]),
            method="nearest",
        )
        bairro_idx_grid[missing_in_circle] = filled_b.astype(np.int16)

    lst_int_flat = np.round(lst_grid * 100).astype(int).ravel().tolist()
    ndvi_int_flat = np.round(ndvi_grid * 1000).astype(int).ravel().tolist()
    ndbi_int_flat = np.round(ndbi_grid * 1000).astype(int).ravel().tolist()
    mask_int_flat = circle_mask.astype(int).ravel().tolist()
    b_idx_flat = bairro_idx_grid.ravel().tolist()

    bairros_geojson_str = json.dumps({"type": "FeatureCollection", "features": bairros_recorte}, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Ilhas de Calor de Curitiba — Análise e Simulação de Arborização (UTFPR)</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    :root {{
      --bg-page: #0b0e12;
      --bg-panel: #11151b;
      --bg-card: #151a22;
      --bg-deep: #0d1117;
      --bg-input: #1b222c;
      --border: #232b36;
      --border-light: #2f3a49;
      --row-border: #1b222c;
      --topbar-bg: rgba(11, 14, 18, 0.88);
      --tooltip-bg: rgba(15, 19, 25, 0.96);
      --text-heading: #f8fafc;
      --text-main: #e6edf3;
      --text-body: #b1bac4;
      --text-muted: #8b949e;
      --text-dim: #6e7681;
      --accent-mint: #5eead4;
      --accent-green: #34d399;
      --accent-blue: #60a5fa;
      --accent-amber: #f59e0b;
      --accent-red: #f87171;
      --warn-bg: rgba(245, 158, 11, 0.07);
      --warn-border: rgba(245, 158, 11, 0.28);
      --warn-text: #d1d5db;
      --warn-bold: #fbbf24;
      --btn-mint-bg: #5eead4;
      --btn-mint-fg: #0b1319;
      --pill-active-fg: #ffffff;
    }}

    html[data-theme="light"] {{
      --bg-page: #f8fafc;
      --bg-panel: #ffffff;
      --bg-card: #f1f5f9;
      --bg-deep: #f8fafc;
      --bg-input: #e2e8f0;
      --border: #cbd5e1;
      --border-light: #94a3b8;
      --row-border: #e2e8f0;
      --topbar-bg: rgba(248, 250, 252, 0.92);
      --tooltip-bg: rgba(255, 255, 255, 0.97);
      --text-heading: #0f172a;
      --text-main: #0f172a;
      --text-body: #334155;
      --text-muted: #475569;
      --text-dim: #64748b;
      --accent-mint: #0f766e;
      --accent-green: #047857;
      --accent-blue: #1d4ed8;
      --accent-amber: #b45309;
      --accent-red: #dc2626;
      --warn-bg: #fffbeb;
      --warn-border: #f59e0b;
      --warn-text: #451a03;
      --warn-bold: #b45309;
      --btn-mint-bg: #0f766e;
      --btn-mint-fg: #ffffff;
      --pill-active-fg: #0f172a;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html {{ scroll-behavior: smooth; background: var(--bg-page); color: var(--text-main); font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif; transition: background-color 0.2s, color 0.2s; }}
    body {{ line-height: 1.55; overflow-x: hidden; }}

    /* Top Sticky Presentation Navbar */
    .topbar {{
      position: sticky; top: 0; z-index: 2000;
      background: var(--topbar-bg); backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      padding: 11px 28px; display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }}
    .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: 0.94rem; color: var(--text-heading); }}
    .brand-dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--accent-mint); box-shadow: 0 0 8px var(--accent-mint); }}
    .brand-tag {{ font-size: 0.74rem; color: var(--text-muted); font-weight: 400; padding-left: 8px; border-left: 1px solid var(--border-light); }}
    .topbar-right {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .nav-links {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .nav-links a {{
      color: var(--text-muted); text-decoration: none; font-size: 0.79rem; font-weight: 500;
      padding: 6px 12px; border-radius: 6px; transition: all 0.16s; border: 1px solid transparent;
    }}
    .nav-links a:hover {{ color: var(--text-heading); background: var(--bg-card); border-color: var(--border); }}
    .theme-btn {{
      display: inline-flex; align-items: center; gap: 6px;
      background: var(--bg-card); color: var(--text-heading);
      border: 1px solid var(--border-light); border-radius: 7px;
      padding: 6px 12px; font-size: 0.78rem; font-weight: 600;
      cursor: pointer; transition: all 0.16s; white-space: nowrap;
    }}
    .theme-btn:hover {{ background: var(--bg-input); border-color: var(--accent-mint); }}

    /* Layout Container */
    .section {{ max-width: 1420px; margin: 0 auto; padding: 64px 28px; border-bottom: 1px solid var(--border); }}
    .section-eyebrow {{
      font-size: 0.73rem; text-transform: uppercase; letter-spacing: 1.2px;
      color: var(--accent-mint); font-weight: 600; margin-bottom: 8px;
    }}
    .section-title {{ font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em; color: var(--text-heading); margin-bottom: 14px; line-height: 1.22; }}
    .section-lead {{ font-size: 1.0rem; color: var(--text-muted); max-width: 920px; margin-bottom: 28px; }}

    /* Section 1: Hero & Problem */
    .hero-grid {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 24px; align-items: start; margin-bottom: 26px; }}
    .prose-card {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 12px; padding: 22px 24px;
    }}
    .prose-card h3 {{ font-size: 1.0rem; color: var(--text-heading); margin-bottom: 10px; }}
    .prose-card p {{ font-size: 0.9rem; color: var(--text-body); margin-bottom: 12px; }}
    .prose-card p:last-child {{ margin-bottom: 0; }}
    .callout-warn {{
      background: var(--warn-bg); border: 1px solid var(--warn-border);
      border-radius: 10px; padding: 14px 16px; font-size: 0.83rem; color: var(--warn-text); margin-top: 14px;
    }}
    .callout-warn b {{ color: var(--warn-bold); }}

    .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
    .stat-box {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 11px; padding: 16px 18px;
    }}
    .stat-lbl {{ font-size: 0.75rem; color: var(--text-muted); margin-bottom: 6px; }}
    .stat-num {{ font-size: 1.65rem; font-weight: 700; color: var(--text-heading); letter-spacing: -0.02em; }}
    .stat-sub {{ font-size: 0.75rem; color: var(--text-dim); margin-top: 4px; }}

    /* Section 2: Correlation & Regression Interactive Plot */
    .corr-layout {{ display: grid; grid-template-columns: 1.65fr 1fr; gap: 20px; align-items: stretch; }}
    .chart-card {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px;
      display: flex; flex-direction: column; gap: 12px; position: relative;
    }}
    .toolbar-row {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
    .pill-tabs {{ display: flex; background: var(--bg-deep); padding: 3px; border-radius: 8px; border: 1px solid var(--border); gap: 2px; }}
    .pill-tabs button {{
      background: transparent; border: none; color: var(--text-muted); font-size: 0.78rem; font-weight: 550;
      padding: 6px 12px; border-radius: 6px; cursor: pointer; transition: all 0.15s;
    }}
    .pill-tabs button.active {{ background: var(--bg-input); color: var(--pill-active-fg); font-weight: 650; box-shadow: 0 1px 3px rgba(0,0,0,0.18); }}
    #scatter-canvas {{ width: 100%; height: 420px; background: var(--bg-deep); border-radius: 8px; border: 1px solid var(--border); cursor: crosshair; }}
    .chart-legend {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 0.76rem; color: var(--text-muted); align-items: center; }}
    .leg-item {{ display: flex; align-items: center; gap: 6px; }}
    .leg-line {{ width: 18px; height: 3px; border-radius: 2px; }}
    .leg-dot {{ width: 9px; height: 9px; border-radius: 50%; }}

    .model-side {{ display: flex; flex-direction: column; gap: 12px; }}
    .mini-card {{ background: var(--bg-panel); border: 1px solid var(--border); border-radius: 11px; padding: 15px 17px; }}
    .mini-card h4 {{ font-size: 0.83rem; text-transform: uppercase; letter-spacing: 0.6px; color: var(--text-muted); margin-bottom: 8px; }}
    .eq-box {{
      font-family: 'Consolas', 'SFMono-Regular', monospace; font-size: 0.84rem; font-weight: 600;
      background: var(--bg-deep); border: 1px solid var(--border); padding: 9px 11px; border-radius: 7px; color: var(--accent-mint); margin: 6px 0;
    }}
    .cv-table {{ width: 100%; border-collapse: collapse; font-size: 0.77rem; margin-top: 6px; }}
    .cv-table th {{ text-align: left; color: var(--text-muted); padding: 5px 6px; border-bottom: 1px solid var(--border); font-weight: 600; }}
    .cv-table td {{ padding: 5px 6px; border-bottom: 1px solid var(--row-border); color: var(--text-body); }}

    /* Section 3: Simulator Workspace (Exact Screenshot Layout!) */
    .sim-workspace {{
      display: grid; grid-template-columns: 1fr 375px; gap: 16px; align-items: start;
    }}
    .map-card {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px 14px;
      display: flex; flex-direction: column; gap: 10px;
    }}
    .map-topbar {{
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
      padding-bottom: 6px; border-bottom: 1px solid var(--border);
    }}
    .chk-group {{ display: flex; align-items: center; gap: 14px; font-size: 0.78rem; color: var(--text-body); flex-wrap: wrap; }}
    .chk-group label {{ display: flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; }}
    .chk-group input[type="checkbox"] {{ accent-color: var(--accent-blue); width: 14px; height: 14px; cursor: pointer; }}
    .base-select {{
      background: var(--bg-input); color: var(--text-main); border: 1px solid var(--border-light);
      border-radius: 6px; padding: 4px 8px; font-size: 0.75rem; cursor: pointer;
    }}

    #sim-map-stage {{
      position: relative; width: 100%; height: 670px; border-radius: 9px; overflow: hidden;
      border: 1px solid var(--border); background: var(--bg-deep); user-select: none;
    }}
    #leaflet-map {{ width: 100%; height: 100%; background: var(--bg-deep); }}
    /* Dark filter option for standard OSM when "Escuro OSM" is active */
    .osm-dark-tiles .leaflet-tile-pane {{
      filter: invert(100%) hue-rotate(180deg) brightness(88%) contrast(95%) saturate(60%);
    }}
    #sim-overlay-canvas {{
      position: absolute; top: 0; left: 0; width: 100%; height: 100%;
      pointer-events: none; z-index: 420;
    }}

    /* Draggable Split Screen Bar (ATUAL | CENÁRIO) */
    #split-line {{
      position: absolute; top: 0; bottom: 0; left: 58%; width: 2px;
      background: rgba(255, 255, 255, 0.9); z-index: 650; pointer-events: none;
      box-shadow: 0 0 8px rgba(0,0,0,0.8);
    }}
    #split-handle {{
      position: absolute; top: 50%; left: 58%; transform: translate(-50%, -50%);
      width: 32px; height: 32px; border-radius: 50%;
      background: #161b22; border: 1.5px solid rgba(255,255,255,0.9); color: #f8fafc;
      display: flex; align-items: center; justify-content: center; font-size: 0.82rem;
      cursor: ew-resize; z-index: 660; box-shadow: 0 2px 10px rgba(0,0,0,0.75);
      user-select: none;
    }}
    .split-tag {{
      position: absolute; top: 12px; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.8px;
      padding: 3px 7px; border-radius: 4px; background: rgba(13, 17, 23, 0.85);
      color: #f8fafc; border: 1px solid rgba(255,255,255,0.22); z-index: 655; pointer-events: none;
    }}
    #tag-atual {{ right: 8px; }}
    #tag-cenario {{ left: 8px; }}
    .north-badge {{
      position: absolute; top: 38px; right: 14px; z-index: 600; pointer-events: none;
      color: #f8fafc; text-shadow: 0 1px 4px rgba(0,0,0,0.85); font-size: 0.72rem; font-weight: 700; text-align: center; line-height: 1.1;
    }}

    /* Floating Hover Info Card inside Map */
    #map-hover-card {{
      position: absolute; display: none; z-index: 700; pointer-events: none;
      background: var(--tooltip-bg); border: 1px solid var(--border-light); border-radius: 8px;
      padding: 10px 12px; min-width: 215px; font-size: 0.76rem; color: var(--text-main);
      box-shadow: 0 8px 24px rgba(0,0,0,0.32);
    }}
    .hc-title {{ font-weight: 700; font-size: 0.82rem; color: var(--text-heading); margin-bottom: 6px; padding-bottom: 4px; border-bottom: 1px solid var(--border); }}
    .hc-row {{ display: flex; justify-content: space-between; gap: 14px; margin: 2.5px 0; }}
    .hc-lbl {{ color: var(--text-muted); }}
    .hc-val {{ font-weight: 600; font-variant-numeric: tabular-nums; }}

    /* Bottom Legend & Note inside Map Card */
    .map-footer {{ display: flex; flex-direction: column; gap: 8px; padding-top: 2px; }}
    .scale-row {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; }}
    .colorbar-wrap {{ display: flex; flex-direction: column; gap: 3px; min-width: 270px; }}
    .colorbar {{
      height: 9px; border-radius: 4px; border: 1px solid var(--border-light);
      background: linear-gradient(90deg, #60a5fa 0%, #3b82f6 20%, #1e293b 50%, #d97706 75%, #ef4444 100%);
    }}
    .colorbar-ticks {{ display: flex; justify-content: space-between; font-size: 0.69rem; color: var(--text-muted); font-variant-numeric: tabular-nums; }}
    .colorbar-caption {{ font-size: 0.72rem; color: var(--text-muted); }}
    .data-credit {{ font-size: 0.7rem; color: var(--text-dim); }}
    .method-note {{
      font-size: 0.75rem; color: var(--text-body); line-height: 1.48;
      background: var(--bg-deep); border: 1px solid var(--border); border-radius: 8px; padding: 10px 13px;
    }}
    .method-note b {{ color: var(--text-heading); }}

    /* Right Sidebar Controls & Results */
    .sim-side {{ display: flex; flex-direction: column; gap: 12px; }}
    .ctrl-card {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 15px;
      display: flex; flex-direction: column; gap: 11px;
    }}
    .ctrl-header {{
      display: flex; justify-content: space-between; align-items: center;
      font-size: 0.72rem; font-weight: 700; letter-spacing: 0.9px; color: var(--text-muted); text-transform: uppercase;
    }}
    .ctrl-group {{ display: flex; flex-direction: column; gap: 6px; padding-top: 8px; border-top: 1px solid var(--row-border); }}
    .ctrl-group:first-of-type {{ border-top: none; padding-top: 0; }}
    .ctrl-label-row {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.77rem; color: var(--text-body); }}
    .ctrl-hint {{ font-size: 0.7rem; color: var(--text-dim); }}

    .asis-btn {{
      width: 100%; display: flex; justify-content: space-between; align-items: center;
      padding: 8px 11px; border-radius: 7px; border: 1px solid var(--border-light);
      background: var(--bg-input); color: var(--text-heading); font-size: 0.79rem; font-weight: 600; cursor: pointer;
    }}
    .asis-btn.active {{ border-color: var(--accent-mint); background: rgba(15, 118, 110, 0.14); }}
    .chip-row {{ display: flex; gap: 5px; flex-wrap: wrap; }}
    .chip {{
      flex: 1; min-width: 62px; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--bg-card); color: var(--text-body); font-size: 0.75rem; font-weight: 550;
      cursor: pointer; text-align: center; transition: all 0.14s;
    }}
    .chip:hover {{ border-color: var(--border-light); background: var(--bg-input); color: var(--text-heading); }}
    .chip.active {{ background: rgba(15, 118, 110, 0.14); border-color: var(--accent-mint); color: var(--accent-mint); font-weight: 650; }}
    .chip.active-warn {{ background: rgba(220, 38, 38, 0.14); border-color: var(--accent-red); color: var(--accent-red); font-weight: 650; }}

    .ctrl-select {{
      width: 100%; padding: 7px 9px; border-radius: 7px; background: var(--bg-card);
      border: 1px solid var(--border-light); color: var(--text-main); font-size: 0.79rem;
    }}
    input[type="range"].clean-slider {{
      width: 100%; height: 4px; accent-color: var(--accent-mint); cursor: pointer;
    }}
    .apply-bairro-row {{ display: flex; align-items: center; gap: 9px; margin-top: 2px; }}
    .btn-mint {{
      padding: 6px 12px; border-radius: 6px; border: none; background: var(--btn-mint-bg);
      color: var(--btn-mint-fg); font-size: 0.76rem; font-weight: 700; cursor: pointer; white-space: nowrap;
    }}
    .btn-mint:hover {{ filter: brightness(1.08); }}
    .bairro-meta {{ font-size: 0.71rem; color: var(--text-muted); font-variant-numeric: tabular-nums; }}

    /* Result Card */
    .res-reset {{
      background: var(--bg-input); border: 1px solid var(--border-light); color: var(--text-body);
      padding: 3px 9px; border-radius: 5px; font-size: 0.7rem; cursor: pointer; text-transform: none; letter-spacing: 0;
    }}
    .res-reset:hover {{ color: var(--text-heading); border-color: var(--accent-mint); }}
    .res-scenario-name {{ font-size: 0.81rem; font-weight: 650; color: var(--text-heading); }}
    .res-hero-box {{
      background: var(--bg-deep); border: 1px solid var(--border); border-radius: 9px; padding: 11px 13px;
    }}
    .res-hero-lbl {{ font-size: 0.72rem; color: var(--text-muted); }}
    .res-hero-val {{ font-size: 1.55rem; font-weight: 750; margin: 2px 0; font-variant-numeric: tabular-nums; }}
    .res-hero-ci {{ font-size: 0.72rem; color: var(--text-dim); font-family: 'Consolas', monospace; }}
    .res-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .res-cell {{ background: var(--bg-deep); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }}
    .res-cell-lbl {{ font-size: 0.69rem; color: var(--text-muted); }}
    .res-cell-val {{ font-size: 1.12rem; font-weight: 700; color: var(--text-heading); margin-top: 2px; font-variant-numeric: tabular-nums; }}
    .res-cell-delta {{ font-size: 0.71rem; margin-top: 1px; font-weight: 600; font-variant-numeric: tabular-nums; }}
    .delta-cool {{ color: var(--accent-blue); }}
    .delta-hot {{ color: var(--accent-red); }}
    .delta-zero {{ color: var(--text-dim); }}

    /* Section 4: Summary Tables */
    .two-col {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 22px; }}
    .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.81rem; }}
    .data-table th {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border-light); color: var(--text-muted); font-weight: 600; font-size: 0.75rem; }}
    .data-table td {{ padding: 8px 10px; border-bottom: 1px solid var(--row-border); color: var(--text-body); font-variant-numeric: tabular-nums; }}
    .data-table tr:hover td {{ background: rgba(128,128,128,0.06); }}

    /* Section 5: Verified References */
    .ref-list {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
    .ref-item {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
      font-size: 0.82rem; color: var(--text-body); display: flex; flex-direction: column; gap: 6px;
    }}
    .ref-badge {{
      display: inline-block; width: fit-content; font-size: 0.67rem; font-weight: 600; text-transform: uppercase;
      letter-spacing: 0.6px; padding: 2px 7px; border-radius: 4px; background: rgba(15, 118, 110, 0.12); color: var(--accent-mint);
    }}
    .ref-item a {{ color: var(--accent-blue); text-decoration: none; word-break: break-all; font-size: 0.77rem; }}
    .ref-item a:hover {{ text-decoration: underline; }}

    .b-label {{
      color: rgba(248, 250, 252, 0.92); font-size: 9.5px; font-weight: 700; letter-spacing: 0.7px;
      text-transform: uppercase; text-shadow: 0 1px 3px #000, 0 0 6px #000; white-space: nowrap; pointer-events: none;
    }}
    .poi-label {{
      color: #f8fafc; font-size: 10px; font-weight: 600; text-shadow: 0 1px 4px #000, 0 0 6px #000;
      white-space: nowrap; pointer-events: none;
    }}
    .map-light-labels .b-label, .map-light-labels .poi-label {{
      color: #0f172a; text-shadow: 0 1px 3px #fff, 0 0 6px #fff, 0 0 10px #fff;
    }}

    @media (max-width: 1120px) {{
      .hero-grid, .corr-layout, .sim-workspace, .two-col, .ref-list {{ grid-template-columns: 1fr; }}
      .kpi-strip {{ grid-template-columns: 1fr 1fr; }}
    }}
  </style>
</head>
<body>

  <!-- TOP NAVIGATION BAR -->
  <header class="topbar">
    <div class="brand">
      <span class="brand-dot"></span>
      <span>Ilhas de Calor de Curitiba</span>
      <span class="brand-tag">UTFPR · Ciências do Ambiente · Engenharia de Computação</span>
    </div>
    <div class="topbar-right">
      <nav class="nav-links">
        <a href="#sec-problema">01 · Problema e Dados</a>
        <a href="#sec-correlacao">02 · Vegetação vs. Temperatura</a>
        <a href="#sec-simulador">03 · Simulador Antes | Depois</a>
        <a href="#sec-sintese">04 · Síntese e Bairros</a>
        <a href="#sec-referencias">05 · Referências</a>
      </nav>
      <button class="theme-btn" id="theme-toggle-btn" onclick="toggleSiteTheme()" title="Alternar entre Modo Escuro e Modo Claro (ideal para projetor)">
        <span id="theme-icon">☀️</span>
        <span id="theme-label">Modo Claro</span>
      </button>
    </div>
  </header>

  <!-- SECTION 1: PROBLEM PRESENTATION & BASELINE -->
  <section class="section" id="sec-problema">
    <div class="section-eyebrow">01 · Conceber e Diagnosticar (CDIO — M1 / M2)</div>
    <h1 class="section-title">Análise e Mitigação de Ilhas de Calor Superficiais na Região Central de Curitiba</h1>
    <p class="section-lead">
      Investigação empírica por sensoriamento remoto orbital (Landsat 8 e 9, verão 2025–2026) sobre como o adensamento construtivo e a escassez arbórea elevam a temperatura radiométrica da superfície urbana — e quanto o plantio direcionado (ou a perda de áreas verdes) altera esse balanço térmico.
    </p>

    <div class="hero-grid">
      <div class="prose-card">
        <h3>O Problema Urbano e a Pergunta de Pesquisa</h3>
        <p>
          Na região central de Curitiba, a substituição gradual do dossel arbóreo por coberturas impermeáveis de baixo albedo e alta capacidade térmica (asfalto, concreto e telhados metálicos) reduz a dissipação de calor latente por evapotranspiração e intensifica o aquecimento das superfícies urbanas expostas à radiação solar.
        </p>
        <p>
          <b>Pergunta de pesquisa:</b> Qual é a relação quantitativa entre o vigor da cobertura vegetal (<code>NDVI</code>), a predominância de superfícies construídas (<code>NDBI</code>) e a temperatura superficial terrestre (<code>LST</code>) no centro de Curitiba, e qual é o potencial térmico tanto de intervenções de arborização (cenários <i>To-Be</i>) quanto de eventual supressão arbórea nas áreas hoje vegetadas (<i>Hipótese A</i>)?
        </p>
        <div class="callout-warn">
          <b>Distinção física essencial (Zhou et al., 2019; USGS, 2024):</b> O indicador <code>LST</code> mede a <b>temperatura radiométrica da superfície</b> (topo de telhados, pavimentos e copas de árvores) captada pelo sensor infravermelho térmico <code>TIRS / TIRS-2</code> por volta das 10h15 locais em manhãs de céu limpo — e não a temperatura do ar medida por termômetros meteorológicos a 2 m de altura na sombra. Sob insolação direta de verão, coberturas secas e impermeáveis superam 39–45 °C mesmo quando o ar está entre 26 °C e 28 °C.
        </div>
      </div>

      <div class="prose-card">
        <h3>Recorte Espacial e Coleta Orbital (GEE)</h3>
        <p>
          <b>Área de estudo:</b> Círculo de raio de <b>3,0 km</b> centrado no marco zero de Curitiba (Praça Tiradentes: <code>-49,2733°</code>, <code>-25,4284°</code>), subdividido em uma malha métrica de <b>2.870 quadras de 100 × 100 m</b> (1 hectare cada, totalizando <b>27,92 km²</b> em projeção <code>SIRGAS 2000 / UTM 22S — EPSG:31982</code>) distribuídas por <b>24 bairros</b>.
        </p>
        <p>
          <b>Processamento:</b> Composto mediano temporal das coleções <code>LANDSAT/LC08/C02/T1_L2</code> e <code>LANDSAT/LC09/C02/T1_L2</code> (nível <code>L2SP</code>) entre <b>01/12/2025 e 20/03/2026</b>, com filtragem rigorosa de nuvens, sombras de nuvens, cirrus e saturação radiométrica via bandas <code>QA_PIXEL</code> e <code>QA_RADSAT</code>, agregando bandas ópticas em resolução nativa de 30 m e banda térmica <code>ST_B10</code> em 100 m.
        </p>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="stat-box">
        <div class="stat-lbl">Temperatura Superficial Média (As-Is)</div>
        <div class="stat-num">36,14 °C</div>
        <div class="stat-sub">Mediana: 36,14 °C · Desvio padrão: 1,69 °C</div>
      </div>
      <div class="stat-box">
        <div class="stat-lbl">Amplitude Espacial em 1 Hectare</div>
        <div class="stat-num">15,81 °C</div>
        <div class="stat-sub">De 29,36 °C (bosques densos) a 45,17 °C (galpões)</div>
      </div>
      <div class="stat-box">
        <div class="stat-lbl">Pontos Críticos Prioritários (P1)</div>
        <div class="stat-num" style="color:var(--accent-amber);">82 quadras</div>
        <div class="stat-sub">LST ≥ P90 (38,24 °C) e NDVI &lt; 0,20 (0,82 km²)</div>
      </div>
      <div class="stat-box">
        <div class="stat-lbl">Concentração Territorial Crítica</div>
        <div class="stat-num" style="color:var(--accent-mint);">80,5%</div>
        <div class="stat-sub">Em apenas 2 bairros: Centro (46 ha) e Rebouças (20 ha)</div>
      </div>
    </div>
  </section>

  <!-- SECTION 2: EMPIRICAL CORRELATION & MODELING -->
  <section class="section" id="sec-correlacao">
    <div class="section-eyebrow">02 · Evidência Empírica e Modelagem Espacial (CDIO — M2 / M3)</div>
    <h2 class="section-title">A Cobertura Vegetal Realmente Reduz a Temperatura Superficial?</h2>
    <p class="section-lead">
      Nos 2.870 hectares analisados, o aumento do índice de vegetação (<code>NDVI</code>) está estatisticamente associado à queda consistente da temperatura superficial (<code>r = −0,412</code>, <code>p = 4,05 × 10⁻¹¹⁸</code>), com efeito de resfriamento ainda mais acentuado quando a arborização forma dossel contínuo (<code>NDVI &gt; 0,40</code>). Passe o mouse sobre qualquer ponto do gráfico para inspecionar a quadra e o bairro correspondente.
    </p>

    <div class="corr-layout">
      <div class="chart-card">
        <div class="toolbar-row">
          <div class="pill-tabs">
            <button id="tab-sc-ndvi" class="active" onclick="setScatterMode('ndvi')">LST × NDVI (Vegetação resfria)</button>
            <button id="tab-sc-ndbi" onclick="setScatterMode('ndbi')">LST × NDBI (Área construída aquece)</button>
            <button id="tab-sc-colin" onclick="setScatterMode('colin')">NDVI × NDBI (Acoplamento físico)</button>
          </div>
          <span style="font-size:0.75rem; color:var(--text-dim);">n = 2.870 quadras reais de 1 ha</span>
        </div>

        <canvas id="scatter-canvas"></canvas>

        <div class="chart-legend" id="scatter-legend">
          <div class="leg-item"><span class="leg-dot" id="leg-dot-reg" style="background:rgba(96,165,250,0.55);"></span><span>Quadras regulares (n = 2.788)</span></div>
          <div class="leg-item"><span class="leg-dot" id="leg-dot-crit" style="background:#f97316; border:1px solid var(--text-heading);"></span><span>82 Pontos críticos (LST ≥ 38,24 °C e NDVI &lt; 0,20)</span></div>
          <div class="leg-item"><span class="leg-line" id="leg-line-spline" style="background:var(--accent-mint);"></span><span>Spline cúbica não linear + IC 95% (R² = 0,190)</span></div>
          <div class="leg-item"><span class="leg-line" id="leg-line-ols" style="background:transparent; border-top:2px dashed var(--text-heading);"></span><span>Regressão linear OLS (inclinação −5,37 °C / NDVI)</span></div>
        </div>
      </div>

      <div class="model-side">
        <div class="mini-card">
          <h4>Correlações Observadas (n = 2.870)</h4>
          <table class="cv-table">
            <thead><tr><th>Par Espectral</th><th>Pearson (r)</th><th>Spearman (ρ)</th><th>Valor-p</th></tr></thead>
            <tbody>
              <tr><td><b>LST × NDVI</b></td><td style="color:var(--accent-mint); font-weight:700;">−0,412</td><td>−0,335</td><td>4,1 × 10⁻¹¹⁸</td></tr>
              <tr><td><b>LST × NDBI</b></td><td style="color:var(--accent-red); font-weight:700;">+0,495</td><td>+0,438</td><td>1,4 × 10⁻¹⁷⁷</td></tr>
              <tr><td><b>NDVI × NDBI</b></td><td style="color:var(--accent-amber); font-weight:700;">−0,913</td><td>−0,875</td><td>&lt; 10⁻³⁰⁰ (VIF=5,98)</td></tr>
            </tbody>
          </table>
        </div>

        <div class="mini-card">
          <h4>Modelos de Resposta Térmica</h4>
          <div style="font-size:0.8rem; color:var(--text-body); font-weight:600;">1. Modelo Linear (OLS Simples):</div>
          <div class="eq-box">LST = 37,916 − 5,373 × NDVI</div>
          <div style="font-size:0.75rem; color:var(--text-muted); margin-bottom:8px;">
            Cada <b>+0,10 de NDVI</b> reduz em média <b>−0,54 °C</b> (IC 95% via bootstrap espacial em blocos de 1 km: <b>−0,37 a −0,69 °C</b>).
          </div>
          <div style="font-size:0.8rem; color:var(--text-body); font-weight:600;">2. Curva Não Linear (Spline Cúbica — Schwaab et al., 2021):</div>
          <div style="font-size:0.75rem; color:var(--text-muted); margin-top:3px;">
            A relação real não é uniforme: na faixa urbana mista (NDVI <code>0,20–0,35</code>, <i>n</i> = 1.356) o efeito local é quase plano (<code>−1,87 °C / NDVI</code>), enquanto em dossel arbóreo denso (NDVI <code>&gt; 0,45</code>, <i>n</i> = 450) o resfriamento salta para <b>−9,80 °C / NDVI</b> (p. ex., Passeio Público com <code>32,2 °C</code> contra <code>38,6 °C</code> na Praça Tiradentes). Nota: acoplar <code>NDBI(NDVI)</code> em regressão múltipla reproduz a inclinação simples por identidade algébrica (projeções iteradas), não constituindo validação independente.
          </div>
        </div>

        <div class="mini-card">
          <h4>Validação Cruzada Espacial (Roberts et al., 2017)</h4>
          <div style="font-size:0.74rem; color:var(--text-muted); margin-bottom:5px;">
            Devido à alta autocorrelação espacial (Índice <i>I</i> de Moran = <b>+0,732</b>), a validação foi feita com <code>GroupKFold</code> em blocos espaciais de ~1 km:
          </div>
          <table class="cv-table">
            <thead><tr><th>Modelo (GroupKFold 1 km)</th><th>MAE</th><th>RMSE</th><th>R² Espacial</th></tr></thead>
            <tbody>
              <tr><td>Referência (Média)</td><td>1,30 °C</td><td>1,69 °C</td><td>−0,069</td></tr>
              <tr><td>OLS Simples (NDVI)</td><td>1,17 °C</td><td>1,55 °C</td><td>+0,115</td></tr>
              <tr><td><b>Ridge α=10 (NDVI + NDBI)</b></td><td><b>1,08 °C</b></td><td><b>1,45 °C</b></td><td><b>+0,224</b></td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 3: INTERACTIVE SIMULATOR WITH BEFORE/AFTER SLIDER -->
  <section class="section" id="sec-simulador">
    <div class="section-eyebrow">03 · Simulação Interativa de Cenários (CDIO — M3 / M4)</div>
    <h2 class="section-title">Simulador Espacial: Estado Atual vs. Cenários de Arborização e Supressão</h2>
    <p class="section-lead">
      Arraste a barra vertical <b>ATUAL | CENÁRIO</b> sobre o mapa para comparar o estado observado com os cenários simulados (<i>To-Be</i>, <i>Hipótese A</i>, intervenções por bairro ou pintura livre com o pincel). Use a roda do mouse para dar zoom até o nível de rua no OpenStreetMap sem perder nitidez.
    </p>

    <div class="sim-workspace">
      <!-- LEFT: MAP CARD -->
      <div class="map-card">
        <div class="map-topbar">
          <div class="pill-tabs">
            <button id="layer-temp" class="active" onclick="setMapLayer('temp')">Temperatura</button>
            <button id="layer-delta" onclick="setMapLayer('delta')">Variação ΔT</button>
            <button id="layer-ndvi" onclick="setMapLayer('ndvi')">Vegetação</button>
            <button id="layer-prio" onclick="setMapLayer('prio')">Prioridade</button>
          </div>

          <div class="chk-group">
            <label><input type="checkbox" id="chk-split" checked onchange="toggleSplitBar()" /> Antes | depois</label>
            <label><input type="checkbox" id="chk-iso" checked onchange="requestMapRender()" /> Isotermas</label>
            <label><input type="checkbox" id="chk-crit" checked onchange="rebuildCritBoxes()" /> Pontos críticos</label>
            <select class="base-select" id="sel-basemap" onchange="changeBasemap(this.value)">
              <option value="dark_osm" selected>Mapa Escuro (OSM)</option>
              <option value="std_osm">OpenStreetMap Ruas</option>
              <option value="sat">Satélite HD</option>
            </select>
          </div>
        </div>

        <div id="sim-map-stage">
          <div id="leaflet-map" class="osm-dark-tiles"></div>
          <canvas id="sim-overlay-canvas"></canvas>

          <div id="split-line">
            <span class="split-tag" id="tag-atual">ATUAL</span>
            <span class="split-tag" id="tag-cenario">CENÁRIO</span>
          </div>
          <div id="split-handle" title="Arraste para comparar Estado Atual (esquerda) e Cenário Simulado (direita)">↔</div>
          <div class="north-badge">N<br>▲</div>

          <div id="map-hover-card"></div>
        </div>

        <div class="map-footer">
          <div class="scale-row">
            <div class="colorbar-wrap">
              <div class="colorbar" id="legend-bar"></div>
              <div class="colorbar-ticks" id="legend-ticks">
                <span>32</span><span>34</span><span>36</span><span>38</span><span>40</span>
              </div>
              <div class="colorbar-caption" id="legend-caption">
                Temperatura da superfície (°C) · centro da escala = média regional 36,14 °C
              </div>
            </div>
            <div class="data-credit">
              Dados: USGS Landsat 8/9 via Google Earth Engine · Limites de bairro e viário: © colaboradores do OpenStreetMap (ODbL)
            </div>
          </div>

          <div class="method-note">
            <b>Atenção:</b> é a temperatura da superfície (telhados, asfalto, copas) medida pelo satélite por volta das 10h15 em dias de céu limpo, não a temperatura do ar. Por isso passa de 38 °C mesmo quando o termômetro marca 26–28 °C.
            <b>Quadradinhos:</b> pontos críticos, quadras de 1 ha com superfície ≥ 38,24 °C (10% mais quentes) e quase sem vegetação (NDVI &lt; 0,20).
            <b>Linha vertical:</b> à esquerda o estado atual, à direita o cenário escolhido. Arraste a linha para comparar.
          </div>
        </div>
      </div>

      <!-- RIGHT: CONTROLS & RESULTS -->
      <div class="sim-side">
        <div class="ctrl-card">
          <div class="ctrl-header"><span>Cenários</span></div>

          <div class="ctrl-group">
            <button id="btn-asis" class="asis-btn active" onclick="applyPresetScenario('asis')">
              <span>Estado atual (As-Is)</span>
              <span style="font-size:0.7rem; color:var(--text-muted); font-weight:400;">observado</span>
            </button>
          </div>

          <div class="ctrl-group">
            <div class="ctrl-label-row">
              <span>Arborizar os 82 pontos críticos</span>
              <span class="ctrl-hint">To-Be</span>
            </div>
            <div class="chip-row">
              <button class="chip" id="chip-tb1" onclick="applyPresetScenario('tb1')">+0,05 NDVI</button>
              <button class="chip" id="chip-tb2" onclick="applyPresetScenario('tb2')">+0,10</button>
              <button class="chip" id="chip-tb3" onclick="applyPresetScenario('tb3')">+0,20</button>
            </div>
          </div>

          <div class="ctrl-group">
            <div class="ctrl-label-row">
              <span>Remover árvores das áreas verdes</span>
              <span class="ctrl-hint">Hipótese A</span>
            </div>
            <div class="chip-row">
              <button class="chip" id="chip-ha1" onclick="applyPresetScenario('ha1')">−0,05 NDVI</button>
              <button class="chip" id="chip-ha2" onclick="applyPresetScenario('ha2')">−0,10</button>
              <button class="chip" id="chip-ha3" onclick="applyPresetScenario('ha3')">−0,20</button>
              <button class="chip" id="chip-ha4" onclick="applyPresetScenario('ha4')">até 0,20</button>
            </div>
          </div>

          <div class="ctrl-group">
            <div class="ctrl-label-row"><span>Mudar a vegetação de um bairro</span></div>
            <select class="ctrl-select" id="sel-sim-bairro" onchange="updateSelectedBairroMeta()"></select>
            <div class="ctrl-label-row" style="margin-top:3px;">
              <span style="font-size:0.73rem; color:var(--text-muted);">Variação de NDVI</span>
              <b style="font-size:0.76rem; color:var(--accent-mint);" id="lbl-bairro-delta">+0,10</b>
            </div>
            <input type="range" class="clean-slider" id="slider-bairro-delta" min="-0.25" max="0.30" step="0.01" value="0.10" oninput="updateBairroSliderLabel()" />
            <div class="apply-bairro-row">
              <button class="btn-mint" onclick="applyBairroIntervention()">Aplicar ao bairro</button>
              <span class="bairro-meta" id="lbl-bairro-meta">-- ha · NDVI -- · -- °C</span>
            </div>
          </div>

          <div class="ctrl-group">
            <div class="ctrl-label-row">
              <span>Pincel no mapa</span>
              <span class="ctrl-hint">clique e arraste</span>
            </div>
            <div class="chip-row">
              <button class="chip active" id="brush-off" onclick="setBrush('off')">Desligado</button>
              <button class="chip" id="brush-plant" onclick="setBrush('plant')">Plantar</button>
              <button class="chip" id="brush-cut" onclick="setBrush('cut')">Cortar</button>
            </div>
            <div class="ctrl-label-row" style="margin-top:3px;">
              <span style="font-size:0.73rem; color:var(--text-muted);">Raio</span>
              <span style="font-size:0.74rem; color:var(--text-main);" id="lbl-brush-r">220 m</span>
            </div>
            <input type="range" class="clean-slider" id="slider-brush-r" min="100" max="600" step="20" value="220" oninput="updateBrushRadius()" />
          </div>

          <div class="ctrl-group">
            <div class="ctrl-label-row"><span>Modelo de resposta</span></div>
            <div class="chip-row">
              <button class="chip" id="mod-linear" onclick="setResponseModel('linear')">Linear</button>
              <button class="chip active" id="mod-spline" onclick="setResponseModel('spline')">Curva não linear</button>
            </div>
            <div style="font-size:0.69rem; color:var(--text-dim); line-height:1.35;" id="lbl-model-desc">
              Spline cúbica: o efeito é maior em áreas muito verdes (NDVI &gt; 0,40) e mais gradual na faixa intermediária (NDVI 0,20–0,35).
            </div>
          </div>
        </div>

        <!-- RESULTADO CARD -->
        <div class="ctrl-card">
          <div class="ctrl-header">
            <span>Resultado</span>
            <button class="res-reset" onclick="applyPresetScenario('asis')">Restaurar atual</button>
          </div>

          <div class="res-scenario-name" id="res-title">Estado atual observado (sem alterações)</div>

          <div class="res-hero-box">
            <div class="res-hero-lbl" id="res-altered-lbl">Média na área alterada · 0 ha</div>
            <div class="res-hero-val delta-zero" id="res-altered-val">0,00 °C</div>
            <div class="res-hero-ci" id="res-altered-ci">IC 95% [0,00 ; 0,00] °C</div>
          </div>

          <div class="res-grid">
            <div class="res-cell">
              <div class="res-cell-lbl">Média da região</div>
              <div class="res-cell-val" id="res-reg-mean">36,14 °C</div>
              <div class="res-cell-delta delta-zero" id="res-reg-delta">0,00 °C</div>
            </div>
            <div class="res-cell">
              <div class="res-cell-lbl">Quadras ≥ P90 (38,24 °C)</div>
              <div class="res-cell-val" id="res-p90-cnt">287</div>
              <div class="res-cell-delta delta-zero" id="res-p90-delta">0 quadras</div>
            </div>
            <div class="res-cell">
              <div class="res-cell-lbl">Pontos críticos</div>
              <div class="res-cell-val" id="res-crit-cnt">82</div>
              <div class="res-cell-delta delta-zero" id="res-crit-delta">0 quadras</div>
            </div>
            <div class="res-cell">
              <div class="res-cell-lbl">Refúgios frescos ≤ P10</div>
              <div class="res-cell-val" id="res-p10-cnt">287</div>
              <div class="res-cell-delta delta-zero" id="res-p10-delta">0 quadras</div>
            </div>
          </div>

          <div class="res-hero-box" style="padding:9px 12px;">
            <div class="res-hero-lbl">Cobertura vegetal equivalente ΔFv (ordem de grandeza · Gao et al., 2020)</div>
            <div style="font-size:1.12rem; font-weight:700; margin-top:2px;" class="delta-zero" id="res-canopy-ha">0,0 ha</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 4: SYNTHESIS OF RESULTS & NEIGHBORHOOD RANKING -->
  <section class="section" id="sec-sintese">
    <div class="section-eyebrow">04 · Síntese Quantitativa e Diretrizes Urbanas (CDIO — M4)</div>
    <h2 class="section-title">Comparativo Consolidado de Cenários e Bairros Prioritários</h2>
    <p class="section-lead">
      Abaixo estão sintetizados os efeitos estimados tanto para a mitigação focada nos 82 pontos críticos quanto para o cenário contrafactual de supressão vegetal nas 1.061 quadras hoje arborizadas (<code>NDVI ≥ 0,35</code>), seguidos dos bairros com maior concentração de ilhas de calor superficiais.
    </p>

    <div class="two-col">
      <div class="prose-card">
        <h3>Comparação: Arborização (To-Be) vs. Supressão Vegetal (Hipótese A)</h3>
        <table class="data-table">
          <thead>
            <tr>
              <th>Cenário Simulado</th>
              <th>Área Alvo</th>
              <th>ΔLST Local (OLS)</th>
              <th>IC 95% Bootstrap</th>
              <th>Pontos Críticos</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><b>As-Is (Observado)</b></td><td>—</td><td>0,00 °C (39,25 °C nos P1)</td><td>—</td><td>82 quadras</td></tr>
            <tr><td><b>To-Be 1 (+0,05 NDVI)</b></td><td>82 ha críticos</td><td style="color:var(--accent-blue); font-weight:600;">−0,27 °C</td><td>[−0,35 ; −0,18] °C</td><td>39 (−43)</td></tr>
            <tr><td><b>To-Be 2 (+0,10 NDVI)</b></td><td>82 ha críticos</td><td style="color:var(--accent-blue); font-weight:600;">−0,54 °C</td><td>[−0,69 ; −0,37] °C</td><td>4 (−78)</td></tr>
            <tr><td><b>To-Be 3 (+0,20 NDVI)</b></td><td>82 ha críticos</td><td style="color:var(--accent-mint); font-weight:700;">−1,08 °C</td><td>[−1,39 ; −0,73] °C</td><td>0 (−82 / −100%)</td></tr>
            <tr><td><b>Hipótese A1 (−0,05 NDVI)</b></td><td>1.061 ha verdes</td><td style="color:var(--accent-amber); font-weight:600;">+0,27 °C</td><td>[+0,18 ; +0,35] °C</td><td>82 (303 ≥ P90)</td></tr>
            <tr><td><b>Hipótese A2 (−0,10 NDVI)</b></td><td>1.061 ha verdes</td><td style="color:var(--accent-red); font-weight:600;">+0,54 °C</td><td>[+0,37 ; +0,69] °C</td><td>82 (322 ≥ P90)</td></tr>
            <tr><td><b>Hipótese A3 (−0,20 NDVI)</b></td><td>1.061 ha verdes</td><td style="color:var(--accent-red); font-weight:700;">+1,08 °C</td><td>[+0,73 ; +1,39] °C</td><td>162 (+97,6%)</td></tr>
            <tr><td><b>Hipótese A4 (até NDVI 0,20)</b></td><td>1.061 ha verdes</td><td style="color:var(--accent-red); font-weight:700;">+1,39 °C</td><td>[+0,95 ; +1,79] °C</td><td>415 quadras ≥ P90</td></tr>
          </tbody>
        </table>
        <p style="font-size:0.78rem; color:var(--text-muted); margin-top:14px;">
          <b>Limitações metodológicas:</b> Modelos empíricos transversais quantificam diferenças observadas entre quadras com diferentes níveis de cobertura vegetal, não substituindo modelagem microclimática tridimensional (fator de visão do céu, ventilação em cânions urbanos, inércia térmica e maturidade fisiológica das espécies plantadas).
        </p>
      </div>

      <div class="prose-card">
        <h3>Bairros Mais Quentes vs. Refúgios Arborizados (Raio 3 km)</h3>
        <table class="data-table">
          <thead>
            <tr>
              <th>Bairro</th>
              <th>Área no Recorte</th>
              <th>LST Média</th>
              <th>NDVI Médio</th>
              <th>Pontos Críticos</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><b>Jardim Botânico</b> <span style="color:var(--text-dim); font-size:0.72rem;">(Rodoferroviária)</span></td><td>101 ha</td><td style="color:var(--accent-red); font-weight:600;">37,69 °C</td><td>0,336</td><td>6 ha</td></tr>
            <tr><td><b>Alto da Rua XV</b></td><td>143 ha</td><td style="color:var(--accent-red); font-weight:600;">37,47 °C</td><td>0,318</td><td>3 ha</td></tr>
            <tr><td><b>Prado Velho</b></td><td>49 ha</td><td style="color:var(--accent-red); font-weight:600;">37,45 °C</td><td>0,324</td><td>0 ha</td></tr>
            <tr><td><b>Rebouças</b></td><td>283 ha</td><td style="color:var(--accent-red); font-weight:700;">37,31 °C</td><td>0,261</td><td><b>20 ha</b></td></tr>
            <tr><td><b>Centro</b></td><td>329 ha</td><td style="color:var(--accent-amber); font-weight:700;">36,67 °C</td><td><b>0,212</b></td><td><b>46 ha</b></td></tr>
            <tr><td><b>Centro Cívico</b></td><td>88 ha</td><td style="color:var(--accent-mint);">35,30 °C</td><td>0,386</td><td>2 ha</td></tr>
            <tr><td><b>Vista Alegre</b></td><td>156 ha</td><td style="color:var(--accent-mint);">35,09 °C</td><td>0,484</td><td>0 ha</td></tr>
            <tr><td><b>Bigorrilho</b></td><td>205 ha</td><td style="color:var(--accent-mint); font-weight:600;">34,53 °C</td><td>0,362</td><td>0 ha</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- SECTION 5: VERIFIED REFERENCES (2016–2026) -->
  <section class="section" id="sec-referencias" style="border-bottom:none;">
    <div class="section-eyebrow">05 · Fontes de Dados e Referências Recentes (2016–2026)</div>
    <h2 class="section-title">Referências Bibliográficas e Catálogos Oficiais (Últimos 10 Anos)</h2>
    <p class="section-lead">
      Todas as referências abaixo foram publicadas nos últimos 10 anos (2016–2026), revisadas por pares com DOI verificável ou pertencentes à documentação oficial atualizada das plataformas orbitais e cartográficas utilizadas.
    </p>

    <div class="ref-list">
      <div class="ref-item">
        <span class="ref-badge">2025 · Ilhas de Calor e Uso do Solo em Curitiba</span>
        <div><b>Mehl, C. H., Andrade, R. V., Sastre, R. M., &amp; Hedlund, A. N. (2025).</b> Ilhas de calor urbanas em Curitiba-PR: Influência do uso e cobertura do solo. <i>Revista Verde Grande: Geografia e Interdisciplinaridade</i>, 7(1), 525–558.</div>
        <a href="https://doi.org/10.46551/rvg2675239520251525558" target="_blank" rel="noopener">https://doi.org/10.46551/rvg2675239520251525558</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2024 · Dados e Fatores de Escala · USGS Landsat Collection 2</span>
        <div><b>U.S. Geological Survey — USGS (2024).</b> <i>Landsat Collection 2 Surface Temperature</i> &amp; Catálogos Earth Engine <code>LANDSAT/LC08/C02/T1_L2</code> e <code>LANDSAT/LC09/C02/T1_L2</code>.</div>
        <a href="https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature" target="_blank" rel="noopener">https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature</a>
        <a href="https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2" target="_blank" rel="noopener">https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2023 · Simulação de Cenários de Cobertura Arbórea Urbana</span>
        <div><b>Iungman, T., Cirach, M., Marando, F., Barboza, E. P., Khomenko, S., et al. (2023).</b> Cooling cities through urban green infrastructure: a health impact assessment of European cities. <i>The Lancet</i>, 401(10376), 577–589.</div>
        <a href="https://doi.org/10.1016/S0140-6736(22)02585-5" target="_blank" rel="noopener">https://doi.org/10.1016/S0140-6736(22)02585-5</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2021 · Resposta Não Linear de LST à Arborização Urbana</span>
        <div><b>Schwaab, J., Meier, R., Mussetti, G., Seneviratne, S. I., Bürgi, C., &amp; Davin, E. L. (2021).</b> The role of urban trees in reducing land surface temperatures in European cities. <i>Nature Communications</i>, 12, 6763.</div>
        <a href="https://doi.org/10.1038/s41467-021-26768-w" target="_blank" rel="noopener">https://doi.org/10.1038/s41467-021-26768-w</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2020 · Missão Landsat 9 e Sensor Termal TIRS-2</span>
        <div><b>Masek, J. G., Wulder, M. A., Markham, B. L., McCorkel, J., Crawford, C. J., Storey, J. C., &amp; Jenstrom, D. T. (2020).</b> Landsat 9: Empowering open science and applications through continuity. <i>Remote Sensing of Environment</i>, 248, 111968.</div>
        <a href="https://doi.org/10.1016/j.rse.2020.111968" target="_blank" rel="noopener">https://doi.org/10.1016/j.rse.2020.111968</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2020 · Fração de Cobertura Vegetal (Fv) via NDVI Escalonado</span>
        <div><b>Gao, L., Wang, X., Johnson, B. A., Tian, Q., Wang, Y., Verrelst, J., Mu, X., &amp; Gu, X. (2020).</b> Remote sensing algorithms for estimation of fractional vegetation cover using pure vegetation index values: A review. <i>ISPRS Journal of Photogrammetry and Remote Sensing</i>, 159, 364–377.</div>
        <a href="https://doi.org/10.1016/j.isprsjprs.2019.11.018" target="_blank" rel="noopener">https://doi.org/10.1016/j.isprsjprs.2019.11.018</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2019 · Ilhas de Calor Superficiais, LST, NDVI e NDBI</span>
        <div><b>Zhou, D., Xiao, J., Bonafoni, S., Berger, C., Deilami, K., Zhou, Y., Frolking, S., Yao, R., Qiao, Z., &amp; Sobrino, J. (2019).</b> Satellite Remote Sensing of Surface Urban Heat Islands: Progress, Challenges, and Perspectives. <i>Remote Sensing</i>, 11(1), 48.</div>
        <a href="https://doi.org/10.3390/rs11010048" target="_blank" rel="noopener">https://doi.org/10.3390/rs11010048</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2019 · Controle da Vegetação sobre Ilhas de Calor no GEE</span>
        <div><b>Chakraborty, T., &amp; Lee, X. (2019).</b> A simplified urban-extent algorithm to characterize surface urban heat islands on a global scale and examine vegetation control on their spatiotemporal variability. <i>International Journal of Applied Earth Observation and Geoinformation</i>, 74, 269–280.</div>
        <a href="https://doi.org/10.1016/j.jag.2018.09.015" target="_blank" rel="noopener">https://doi.org/10.1016/j.jag.2018.09.015</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2018 · Produto Operacional e Validação da LST Landsat</span>
        <div><b>Malakar, N. K., Hulley, G. C., Hook, S. J., Laraby, K., Cook, M., &amp; Schott, J. R. (2018).</b> An Operational Land Surface Temperature Product for Landsat Thermal Data: Methodology and Validation. <i>IEEE Transactions on Geoscience and Remote Sensing</i>, 56(10), 5717–5735.</div>
        <a href="https://doi.org/10.1109/TGRS.2018.2824828" target="_blank" rel="noopener">https://doi.org/10.1109/TGRS.2018.2824828</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2017 · Processamento Geoespacial · Google Earth Engine</span>
        <div><b>Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., &amp; Moore, R. (2017).</b> Google Earth Engine: Planetary-scale geospatial analysis for everyone. <i>Remote Sensing of Environment</i>, 202, 18–27.</div>
        <a href="https://doi.org/10.1016/j.rse.2017.06.031" target="_blank" rel="noopener">https://doi.org/10.1016/j.rse.2017.06.031</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2017 · Validação Cruzada Espacial em Blocos</span>
        <div><b>Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., et al. (2017).</b> Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. <i>Ecography</i>, 40(8), 913–929.</div>
        <a href="https://doi.org/10.1111/ecog.02881" target="_blank" rel="noopener">https://doi.org/10.1111/ecog.02881</a>
      </div>

      <div class="ref-item">
        <span class="ref-badge">2016 · Ilha de Calor e Conforto Térmico em Curitiba (UTFPR)</span>
        <div><b>Krüger, E. L. (2016).</b> Efeitos da ilha de calor nos níveis de conforto em ambientes externos e internos para as condições climáticas de Curitiba. <i>Engenharia Sanitária e Ambiental</i>, 21(3), 459–467. (Base viária e divisas de bairros: © <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap Contributors, 2026</a>).</div>
        <a href="https://doi.org/10.1590/S1413-41522016126270" target="_blank" rel="noopener">https://doi.org/10.1590/S1413-41522016126270</a>
      </div>
    </div>
  </section>

  <!-- SCATTER TOOLTIP -->
  <div id="scatter-tt" style="position:fixed; display:none; pointer-events:none; z-index:3000; background:var(--tooltip-bg); border:1px solid var(--accent-blue); border-radius:7px; padding:7px 10px; font-size:0.75rem; color:var(--text-main); box-shadow:0 4px 14px rgba(0,0,0,0.32);"></div>

  <script>
    // =========================================================================
    // DADOS CIENTÍFICOS EMBUTIDOS (100% REAIS — 2.870 QUADRAS DE 1 HA)
    // =========================================================================
    const MODEL_DATA = {json.dumps(modelos_json, ensure_ascii=False)};
    const CELLS_RAW = {json.dumps(cells_compact, ensure_ascii=False)};
    const BAIRRO_LIST = {json.dumps(bairros_validos, ensure_ascii=False)};
    const BAIRRO_SUMMARY = {json.dumps(bairro_summary, ensure_ascii=False)};
    const BAIRROS_GEOJSON = {bairros_geojson_str};

    const GRID_BOUNDS = {{ west: {lon_min}, east: {lon_max}, south: {lat_min}, north: {lat_max}, n: {N_GRID} }};
    const LST0_INT = {json.dumps(lst_int_flat)};
    const NDVI0_INT = {json.dumps(ndvi_int_flat)};
    const NDBI0_INT = {json.dumps(ndbi_int_flat)};
    const VALID_MASK = {json.dumps(mask_int_flat)};
    const BAIRRO_IDX_GRID = {json.dumps(b_idx_flat)};

    const P10_LST = MODEL_DATA.meta.p10_lst;
    const P90_LST = MODEL_DATA.meta.p90_lst;
    const MEAN_LST = MODEL_DATA.meta.mean_lst;
    const OLS_SLOPE = MODEL_DATA.meta.ols_slope;
    const OLS_INTERCEPT = MODEL_DATA.meta.ols_intercept;
    const SLOPE_CI_LOW = MODEL_DATA.meta.slope_ci95[0];
    const SLOPE_CI_HIGH = MODEL_DATA.meta.slope_ci95[1];

    // Funções de avaliação da Spline Cúbica via LUT de passo 0.005
    function evalSplineLUT(ndviVal, arrName) {{
      const lut = MODEL_DATA.lut_ndvi[arrName];
      const f = (ndviVal - 0.05) / 0.005;
      if (f <= 0) return lut[0];
      if (f >= lut.length - 1) return lut[lut.length - 1];
      const i0 = f | 0;
      const frac = f - i0;
      return lut[i0] + frac * (lut[i0 + 1] - lut[i0]);
    }}

    function computeDeltaLST(ndviOld, ndviNew, modelType) {{
      if (Math.abs(ndviNew - ndviOld) < 1e-6) return 0.0;
      if (modelType === 'linear') {{
        return OLS_SLOPE * (ndviNew - ndviOld);
      }} else {{
        return evalSplineLUT(ndviNew, 'spline') - evalSplineLUT(ndviOld, 'spline');
      }}
    }}

    // Estruturar as 2.870 quadras reais para KPIs exatos e gráfico de dispersão
    const CELLS = CELLS_RAW.map(r => ({{
      lon: r[0], lat: r[1], lst0: r[2], ndvi0: r[3], ndbi0: r[4], bIdx: r[5], id: r[6],
      lst: r[2], ndvi: r[3],
      isCrit0: (r[2] >= P90_LST && r[3] < 0.20)
    }}));

    // =========================================================================
    // SEÇÃO 2: GRÁFICO INTERATIVO DE CORRELAÇÃO (CANVAS RETINA)
    // =========================================================================
    let scatterMode = 'ndvi';
    const scCanvas = document.getElementById('scatter-canvas');
    const scCtx = scCanvas.getContext('2d');
    let scScreenPts = [];

    function setScatterMode(m) {{
      scatterMode = m;
      ['ndvi', 'ndbi', 'colin'].forEach(k => {{
        document.getElementById('tab-sc-' + k).className = (k === m) ? 'active' : '';
      }});
      drawScatterPlot();
    }}

    function drawScatterPlot() {{
      const dpr = window.devicePixelRatio || 1;
      const rect = scCanvas.getBoundingClientRect();
      scCanvas.width = rect.width * dpr;
      scCanvas.height = rect.height * dpr;
      scCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const W = rect.width, H = rect.height;
      const pad = {{ l: 56, r: 24, t: 22, b: 44 }};
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      scCtx.clearRect(0, 0, W, H);

      let xMin, xMax, yMin, yMax, xLbl, yLbl;
      if (scatterMode === 'ndvi') {{
        xMin = 0.04; xMax = 0.88; yMin = 28.8; yMax = 45.6;
        xLbl = 'NDVI — Índice de Vegetação por Diferença Normalizada';
        yLbl = 'Temperatura Superficial — LST (°C)';
      }} else if (scatterMode === 'ndbi') {{
        xMin = -0.52; xMax = 0.23; yMin = 28.8; yMax = 45.6;
        xLbl = 'NDBI — Índice de Área Construída por Diferença Normalizada';
        yLbl = 'Temperatura Superficial — LST (°C)';
      }} else {{
        xMin = 0.04; xMax = 0.88; yMin = -0.52; yMax = 0.23;
        xLbl = 'NDVI — Vigor da Cobertura Vegetal';
        yLbl = 'NDBI — Índice de Área Construída';
      }}

      const toX = v => pad.l + ((v - xMin) / (xMax - xMin)) * pw;
      const toY = v => pad.t + ((yMax - v) / (yMax - yMin)) * ph;
      const isLight = document.documentElement.getAttribute('data-theme') === 'light';

      // Atualizar amostras da legenda
      document.getElementById('leg-dot-reg').style.background = isLight ? 'rgba(37, 99, 235, 0.55)' : 'rgba(96, 165, 250, 0.55)';
      document.getElementById('leg-dot-crit').style.background = isLight ? '#dc2626' : '#f97316';

      // Grade sutil
      scCtx.strokeStyle = isLight ? '#e2e8f0' : '#1b222c';
      scCtx.lineWidth = 1;
      scCtx.fillStyle = isLight ? '#475569' : '#8b949e';
      scCtx.font = '11px Inter, Segoe UI, sans-serif';

      for (let i = 0; i <= 5; i++) {{
        const yv = yMin + (i / 5) * (yMax - yMin);
        const py = toY(yv);
        scCtx.beginPath(); scCtx.moveTo(pad.l, py); scCtx.lineTo(W - pad.r, py); scCtx.stroke();
        scCtx.textAlign = 'right';
        scCtx.fillText(yv.toFixed(scatterMode === 'colin' ? 2 : 1).replace('.', ','), pad.l - 8, py + 4);
      }}
      for (let i = 0; i <= 6; i++) {{
        const xv = xMin + (i / 6) * (xMax - xMin);
        const px = toX(xv);
        scCtx.beginPath(); scCtx.moveTo(px, pad.t); scCtx.lineTo(px, H - pad.b); scCtx.stroke();
        scCtx.textAlign = 'center';
        scCtx.fillText(xv.toFixed(2).replace('.', ','), px, H - pad.b + 16);
      }}

      // Limiares P90 e NDVI=0.20 na aba NDVI
      if (scatterMode === 'ndvi') {{
        scCtx.save();
        scCtx.setLineDash([4, 4]);
        scCtx.strokeStyle = isLight ? 'rgba(180, 83, 9, 0.65)' : 'rgba(249, 115, 22, 0.45)';
        scCtx.beginPath(); scCtx.moveTo(pad.l, toY(P90_LST)); scCtx.lineTo(W - pad.r, toY(P90_LST)); scCtx.stroke();
        scCtx.beginPath(); scCtx.moveTo(toX(0.20), pad.t); scCtx.lineTo(toX(0.20), H - pad.b); scCtx.stroke();
        scCtx.restore();
      }}

      // Desenhar pontos reais (2.870)
      scScreenPts = [];
      for (let i = 0; i < CELLS.length; i++) {{
        const c = CELLS[i];
        const xv = (scatterMode === 'ndbi') ? c.ndbi0 : c.ndvi0;
        const yv = (scatterMode === 'colin') ? c.ndbi0 : c.lst0;
        const px = toX(xv), py = toY(yv);
        scScreenPts.push({{ px, py, c }});
        if (!c.isCrit0) {{
          scCtx.fillStyle = isLight ? 'rgba(37, 99, 235, 0.34)' : 'rgba(96, 165, 250, 0.34)';
          scCtx.beginPath(); scCtx.arc(px, py, 2.3, 0, Math.PI * 2); scCtx.fill();
        }}
      }}
      // Destacar os 82 críticos por cima
      for (let i = 0; i < scScreenPts.length; i++) {{
        const p = scScreenPts[i];
        if (p.c.isCrit0) {{
          scCtx.fillStyle = isLight ? '#dc2626' : '#f97316';
          scCtx.strokeStyle = isLight ? '#7f1d1d' : '#0d1117';
          scCtx.lineWidth = 0.8;
          scCtx.beginPath(); scCtx.arc(p.px, p.py, 3.6, 0, Math.PI * 2); scCtx.fill(); scCtx.stroke();
        }}
      }}

      // Curvas ajustadas e faixas de IC 95%
      if (scatterMode === 'ndvi') {{
        const lut = MODEL_DATA.lut_ndvi;
        const nL = lut.spline.length;

        // Faixa IC 95% Spline
        scCtx.fillStyle = isLight ? 'rgba(13, 148, 136, 0.22)' : 'rgba(94, 234, 212, 0.14)';
        scCtx.beginPath();
        for (let i = 0; i < nL; i++) {{
          const x = toX(0.05 + i * 0.005), y = toY(lut.spline_high[i]);
          if (i === 0) scCtx.moveTo(x, y); else scCtx.lineTo(x, y);
        }}
        for (let i = nL - 1; i >= 0; i--) {{
          scCtx.lineTo(toX(0.05 + i * 0.005), toY(lut.spline_low[i]));
        }}
        scCtx.closePath(); scCtx.fill();

        // Reta OLS tracejada
        scCtx.save();
        scCtx.setLineDash([6, 4]);
        scCtx.strokeStyle = isLight ? '#1e293b' : 'rgba(226, 232, 240, 0.85)';
        scCtx.lineWidth = 2.0;
        scCtx.beginPath();
        scCtx.moveTo(toX(0.05), toY(OLS_INTERCEPT + OLS_SLOPE * 0.05));
        scCtx.lineTo(toX(0.86), toY(OLS_INTERCEPT + OLS_SLOPE * 0.86));
        scCtx.stroke();
        scCtx.restore();

        // Curva Spline Cúbica sólida
        scCtx.strokeStyle = isLight ? '#0f766e' : '#5eead4';
        scCtx.lineWidth = 3.0;
        scCtx.beginPath();
        for (let i = 0; i < nL; i++) {{
          const x = toX(0.05 + i * 0.005), y = toY(lut.spline[i]);
          if (i === 0) scCtx.moveTo(x, y); else scCtx.lineTo(x, y);
        }}
        scCtx.stroke();
      }} else if (scatterMode === 'ndbi') {{
        const b0 = MODEL_DATA.meta.ndbi_ols_intercept;
        const b1 = MODEL_DATA.meta.ndbi_ols_slope;
        scCtx.strokeStyle = isLight ? '#dc2626' : '#f87171';
        scCtx.lineWidth = 2.6;
        scCtx.beginPath();
        scCtx.moveTo(toX(-0.50), toY(b0 + b1 * (-0.50)));
        scCtx.lineTo(toX(0.21), toY(b0 + b1 * 0.21));
        scCtx.stroke();
      }} else {{
        const b0 = MODEL_DATA.meta.coupled_ndbi_intercept;
        const b1 = MODEL_DATA.meta.coupled_ndbi_slope;
        scCtx.strokeStyle = isLight ? '#b45309' : '#fbbf24';
        scCtx.lineWidth = 2.6;
        scCtx.beginPath();
        scCtx.moveTo(toX(0.05), toY(b0 + b1 * 0.05));
        scCtx.lineTo(toX(0.86), toY(b0 + b1 * 0.86));
        scCtx.stroke();
      }}

      // Rótulos dos eixos
      scCtx.fillStyle = isLight ? '#0f172a' : '#c9d1d9';
      scCtx.font = '600 12px Inter, Segoe UI, sans-serif';
      scCtx.textAlign = 'center';
      scCtx.fillText(xLbl, pad.l + pw / 2, H - 8);
      scCtx.save();
      scCtx.translate(15, pad.t + ph / 2);
      scCtx.rotate(-Math.PI / 2);
      scCtx.fillText(yLbl, 0, 0);
      scCtx.restore();
    }}

    scCanvas.addEventListener('mousemove', (e) => {{
      const rect = scCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      let best = null, bestD2 = 100;
      for (let i = 0; i < scScreenPts.length; i++) {{
        const p = scScreenPts[i];
        const d2 = (p.px - mx) ** 2 + (p.py - my) ** 2;
        if (d2 < bestD2) {{ bestD2 = d2; best = p.c; }}
      }}
      const tt = document.getElementById('scatter-tt');
      if (best) {{
        const bName = best.bIdx >= 0 ? BAIRRO_LIST[best.bIdx] : 'Curitiba';
        tt.style.display = 'block';
        tt.style.left = (e.clientX + 14) + 'px';
        tt.style.top = (e.clientY + 12) + 'px';
        tt.innerHTML = `<b>${{bName}}</b> <span style="color:#8b949e;">(Quadra ${{best.id}})</span><br>LST: <b>${{best.lst0.toFixed(2).replace('.', ',')}} °C</b> · NDVI: <b>${{best.ndvi0.toFixed(3).replace('.', ',')}}</b> · NDBI: <b>${{best.ndbi0.toFixed(3).replace('.', ',')}}</b>`;
      }} else {{
        tt.style.display = 'none';
      }}
    }});
    scCanvas.addEventListener('mouseleave', () => {{ document.getElementById('scatter-tt').style.display = 'none'; }});
    window.addEventListener('resize', drawScatterPlot);

    // =========================================================================
    // SEÇÃO 3: SIMULADOR INTERATIVO COM BARRA MÓVEL ANTES | DEPOIS
    // =========================================================================
    const N = GRID_BOUNDS.n;
    const TOTAL_G = N * N;
    const lst0G = new Float32Array(TOTAL_G);
    const ndvi0G = new Float32Array(TOTAL_G);
    const ndbi0G = new Float32Array(TOTAL_G);
    const lstCurG = new Float32Array(TOTAL_G);
    const ndviCurG = new Float32Array(TOTAL_G);

    for (let i = 0; i < TOTAL_G; i++) {{
      lst0G[i] = LST0_INT[i] / 100.0;
      ndvi0G[i] = NDVI0_INT[i] / 1000.0;
      ndbi0G[i] = NDBI0_INT[i] / 1000.0;
      lstCurG[i] = lst0G[i];
      ndviCurG[i] = ndvi0G[i];
    }}

    let mapLayerMode = 'temp';      // 'temp', 'delta', 'ndvi', 'prio'
    let responseModel = 'spline';   // 'linear', 'spline'
    let brushMode = 'off';          // 'off', 'plant', 'cut'
    let activeScenarioName = 'Estado atual observado (sem alterações)';
    let splitEnabled = true;
    let splitRatio = 0.58;          // Posição horizontal da linha ATUAL | CENÁRIO

    // Inicializar Leaflet com OpenStreetMap Multizoom
    const isFile = (window.location.protocol === 'file:');
    const osmTileUrl = isFile
      ? 'https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png'
      : 'https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png';

    const osmLayer = L.tileLayer(osmTileUrl, {{ maxZoom: 20, maxNativeZoom: 19, attribution: '© OpenStreetMap' }});
    osmLayer.on('tileerror', () => {{
      if (!isFile) osmLayer.setUrl('https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png');
    }});
    const satLayer = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 20, maxNativeZoom: 19, attribution: '© Esri'
    }});

    const map = L.map('leaflet-map', {{
      center: [-25.4284, -49.2733],
      zoom: 14,
      minZoom: 13,
      maxZoom: 19,
      layers: [osmLayer],
      zoomControl: false
    }});
    L.control.zoom({{ position: 'bottomright' }}).addTo(map);
    L.control.scale({{ metric: true, imperial: false, position: 'bottomleft' }}).addTo(map);

    let currentBasemap = 'dark_osm';

    // Limites dos bairros e círculo de 3 km
    const bairrosLayer = L.geoJSON(BAIRROS_GEOJSON, {{
      style: {{ color: 'rgba(226, 232, 240, 0.35)', weight: 1.3, fill: false, interactive: false }}
    }}).addTo(map);

    const circle3km = L.circle([-25.4284, -49.2733], {{
      radius: 3000, color: 'rgba(226, 232, 240, 0.55)', weight: 1.8, fill: false, interactive: false
    }}).addTo(map);

    function changeBasemap(val) {{
      currentBasemap = val;
      const el = document.getElementById('leaflet-map');
      map.removeLayer(osmLayer);
      map.removeLayer(satLayer);
      if (val === 'dark_osm') {{
        el.classList.add('osm-dark-tiles');
        el.classList.remove('map-light-labels');
        bairrosLayer.setStyle({{ color: 'rgba(226, 232, 240, 0.35)', weight: 1.3 }});
        circle3km.setStyle({{ color: 'rgba(226, 232, 240, 0.55)', weight: 1.8 }});
        osmLayer.addTo(map);
      }} else if (val === 'std_osm') {{
        el.classList.remove('osm-dark-tiles');
        el.classList.add('map-light-labels');
        bairrosLayer.setStyle({{ color: 'rgba(15, 23, 42, 0.45)', weight: 1.4 }});
        circle3km.setStyle({{ color: 'rgba(15, 23, 42, 0.78)', weight: 2.0 }});
        osmLayer.addTo(map);
      }} else {{
        el.classList.remove('osm-dark-tiles');
        el.classList.remove('map-light-labels');
        bairrosLayer.setStyle({{ color: 'rgba(255, 255, 255, 0.62)', weight: 1.4 }});
        circle3km.setStyle({{ color: 'rgba(255, 255, 255, 0.85)', weight: 2.0 }});
        satLayer.addTo(map);
      }}
      requestMapRender();
    }}

    // Rótulos discretos de bairros e marcos urbanos (como no screenshot!)
    const mapLabels = L.layerGroup().addTo(map);
    BAIRRO_SUMMARY.forEach(bs => {{
      if (bs.ha < 35) return;
      const sub = CELLS.filter(c => c.bIdx === bs.idx);
      const mLat = sub.reduce((s, c) => s + c.lat, 0) / sub.length;
      const mLon = sub.reduce((s, c) => s + c.lon, 0) / sub.length;
      L.marker([mLat, mLon], {{
        interactive: false,
        icon: L.divIcon({{ className: 'b-label', html: bs.name, iconSize: [90, 14], iconAnchor: [45, 7] }})
      }}).addTo(mapLabels);
    }});

    [
      [-25.4284, -49.2733, '• Praça Tiradentes'],
      [-25.4252, -49.2673, '• Passeio Público'],
      [-25.4328, -49.2602, '• Rodoferroviária'],
      [-25.4358, -49.2670, '• Shopping Estação']
    ].forEach(p => {{
      L.marker([p[0], p[1]], {{
        interactive: false,
        icon: L.divIcon({{ className: 'poi-label', html: p[2], iconSize: [110, 14], iconAnchor: [5, 7] }})
      }}).addTo(mapLabels);
    }});

    // Camada de quadradinhos dos 82 Pontos Críticos (respeitando lado Atual vs Cenário!)
    const critBoxesGroup = L.layerGroup().addTo(map);
    const brushCircle = L.circle([-25.4284, -49.2733], {{
      radius: 220, color: '#5eead4', weight: 1.5, dashArray: '4,4', fillColor: '#5eead4', fillOpacity: 0.1, interactive: false, opacity: 0
    }}).addTo(map);

    function rebuildCritBoxes() {{
      critBoxesGroup.clearLayers();
      if (!document.getElementById('chk-crit').checked) return;
      const size = map.getSize();
      const splitPx = splitEnabled ? size.x * splitRatio : -1;

      CELLS.forEach(c => {{
        const pt = map.latLngToContainerPoint([c.lat, c.lon]);
        const useScenario = (!splitEnabled) || (pt.x >= splitPx);
        const isCrit = useScenario ? (c.lst >= P90_LST && c.ndvi < 0.20) : c.isCrit0;
        if (!isCrit) return;

        const dLat = 0.00045, dLon = 0.00049;
        const isLightMap = (currentBasemap === 'std_osm');
        L.rectangle([[c.lat - dLat, c.lon - dLon], [c.lat + dLat, c.lon + dLon]], {{
          color: isLightMap ? 'rgba(127, 29, 29, 0.92)' : 'rgba(255, 243, 224, 0.85)',
          weight: isLightMap ? 1.45 : 1.15,
          fill: false,
          interactive: false
        }}).addTo(critBoxesGroup);
      }});
    }}

    // Popular dropdown de bairros
    const selSimBairro = document.getElementById('sel-sim-bairro');
    BAIRRO_SUMMARY.forEach(bs => {{
      const opt = document.createElement('option');
      opt.value = bs.idx;
      opt.textContent = bs.name;
      if (bs.name === 'Jardim Botânico') opt.selected = true;
      selSimBairro.appendChild(opt);
    }});

    function updateSelectedBairroMeta() {{
      const idx = parseInt(selSimBairro.value);
      const bs = BAIRRO_SUMMARY.find(b => b.idx === idx);
      if (bs) {{
        document.getElementById('lbl-bairro-meta').textContent =
          `${{bs.ha}} ha · NDVI ${{bs.ndvi.toFixed(2).replace('.', ',')}} · ${{bs.lst.toFixed(1).replace('.', ',')}} °C`;
      }}
    }}
    function updateBairroSliderLabel() {{
      const v = parseFloat(document.getElementById('slider-bairro-delta').value);
      document.getElementById('lbl-bairro-delta').textContent = (v >= 0 ? '+' : '') + v.toFixed(2).replace('.', ',');
    }}

    // Escalas Perceptuais Divergentes (adaptadas ao mapa escuro e ao mapa claro!)
    function colorForTemp(t) {{
      const diff = t - 36.14;
      if (currentBasemap === 'std_osm') {{
        // No OpenStreetMap claro: centro transparente/dourado suave, frio em azul vivo e quente em laranja/vermelho intenso
        if (diff < 0) {{
          const u = Math.min(1.0, Math.abs(diff) / 4.2);
          const r = Math.round(180 - u * 166);
          const g = Math.round(215 - u * 90);
          const b = Math.round(245 - u * 35);
          const a = Math.round(18 + Math.pow(u, 0.78) * 180);
          return [r, g, b, a];
        }} else {{
          const u = Math.min(1.0, diff / 4.0);
          const r = Math.round(250 - u * 30);
          const g = Math.round(204 - Math.pow(u, 0.85) * 166);
          const b = Math.round(90 - u * 58);
          const a = Math.round(18 + Math.pow(u, 0.72) * 188);
          return [r, g, b, a];
        }}
      }}
      // Centro da escala = 36,14 °C (translúcido escuro para revelar a malha urbana no modo escuro / satélite)
      if (diff < 0) {{
        const u = Math.min(1.0, Math.abs(diff) / 4.2);
        const r = Math.round(30 + u * (110 - 30));
        const g = Math.round(45 + u * (185 - 45));
        const b = Math.round(70 + u * (255 - 70));
        const a = Math.round(45 + Math.pow(u, 0.8) * 175);
        return [r, g, b, a];
      }} else {{
        const u = Math.min(1.0, diff / 4.0);
        const r = Math.round(45 + Math.pow(u, 0.7) * (248 - 45));
        const g = Math.round(42 + Math.pow(u, 0.9) * (125 - 42));
        const b = Math.round(38 + u * (52 - 38));
        const a = Math.round(45 + Math.pow(u, 0.75) * 185);
        return [r, g, b, a];
      }}
    }}

    function colorForDelta(dt) {{
      if (Math.abs(dt) < 0.03) return [0, 0, 0, 0];
      if (dt < 0) {{
        const u = Math.min(1.0, Math.abs(dt) / 2.2);
        return [56, 189, 248, Math.round(50 + u * 185)];
      }} else {{
        const u = Math.min(1.0, dt / 2.2);
        return [248, 113, 113, Math.round(50 + u * 185)];
      }}
    }}

    function colorForNDVI(nd) {{
      const u = Math.max(0, Math.min(1, (nd - 0.08) / 0.62));
      const r = Math.round(120 - u * 95);
      const g = Math.round(75 + u * 145);
      const b = Math.round(55 + u * 65);
      return [r, g, b, 175];
    }}

    function colorForPrio(t, nd) {{
      if (t >= P90_LST && nd < 0.20) return [239, 68, 68, 210];     // P1 Crítica
      if (t < P90_LST && nd < 0.20) return [245, 158, 11, 175];     // P2 Déficit arbóreo
      if (t >= P90_LST && nd >= 0.20) return [251, 146, 60, 165];   // P3 Quente parcial
      if (nd >= 0.35) return [52, 211, 153, 155];                   // Área verde amortecedora
      return [30, 41, 59, 45];
    }}

    function sampleGridBilinear(arr, lon, lat) {{
      const fx = ((lon - GRID_BOUNDS.west) / (GRID_BOUNDS.east - GRID_BOUNDS.west)) * (N - 1);
      const fy = ((GRID_BOUNDS.north - lat) / (GRID_BOUNDS.north - GRID_BOUNDS.south)) * (N - 1);
      if (fx < 0 || fx >= N - 1 || fy < 0 || fy >= N - 1) return null;
      const x0 = fx | 0, y0 = fy | 0;
      const dx = fx - x0, dy = fy - y0;
      const i00 = y0 * N + x0;
      const top = arr[i00] + dx * (arr[i00 + 1] - arr[i00]);
      const bot = arr[i00 + N] + dx * (arr[i00 + N + 1] - arr[i00 + N]);
      return top + dy * (bot - top);
    }}

    const simCanvas = document.getElementById('sim-overlay-canvas');
    const simCtx = simCanvas.getContext('2d');
    const offBuf = document.createElement('canvas');
    const offBufCtx = offBuf.getContext('2d');

    function renderSimMap() {{
      const size = map.getSize();
      if (simCanvas.width !== size.x || simCanvas.height !== size.y) {{
        simCanvas.width = size.x;
        simCanvas.height = size.y;
      }}
      simCtx.clearRect(0, 0, size.x, size.y);

      const SCALE = 2;
      const bw = Math.ceil(size.x / SCALE);
      const bh = Math.ceil(size.y / SCALE);
      if (offBuf.width !== bw || offBuf.height !== bh) {{
        offBuf.width = bw;
        offBuf.height = bh;
      }}

      const imgData = offBufCtx.createImageData(bw, bh);
      const data = imgData.data;
      const valField = new Float32Array(bw * bh);
      valField.fill(NaN);

      const splitBx = splitEnabled ? Math.round(bw * splitRatio) : -1;
      const mPerLon = 111320.0 * Math.cos(-25.4284 * Math.PI / 180.0);
      const mPerLat = 110780.0;

      const lons = new Float64Array(bw);
      const lats = new Float64Array(bh);
      for (let cx = 0; cx < bw; cx++) lons[cx] = map.containerPointToLatLng([cx * SCALE, 0]).lng;
      for (let cy = 0; cy < bh; cy++) lats[cy] = map.containerPointToLatLng([0, cy * SCALE]).lat;

      for (let cy = 0; cy < bh; cy++) {{
        const lat = lats[cy];
        const dyM = (lat - (-25.4284)) * mPerLat;
        if (Math.abs(dyM) > 3005.0) continue;

        for (let cx = 0; cx < bw; cx++) {{
          const lon = lons[cx];
          const dxM = (lon - (-49.2733)) * mPerLon;
          if (dxM * dxM + dyM * dyM > 9000000.0) continue;

          const isRightSide = (!splitEnabled) || (cx >= splitBx);
          const tArr = isRightSide ? lstCurG : lst0G;
          const nArr = isRightSide ? ndviCurG : ndvi0G;

          const t = sampleGridBilinear(tArr, lon, lat);
          if (t === null) continue;
          valField[cy * bw + cx] = t;

          let rgba;
          if (mapLayerMode === 'temp') {{
            rgba = colorForTemp(t);
          }} else if (mapLayerMode === 'delta') {{
            const t0 = sampleGridBilinear(lst0G, lon, lat);
            rgba = colorForDelta(isRightSide ? (t - t0) : 0.0);
          }} else if (mapLayerMode === 'ndvi') {{
            const nd = sampleGridBilinear(nArr, lon, lat);
            rgba = colorForNDVI(nd);
          }} else {{
            const nd = sampleGridBilinear(nArr, lon, lat);
            rgba = colorForPrio(t, nd);
          }}

          const p4 = (cy * bw + cx) * 4;
          data[p4] = rgba[0]; data[p4 + 1] = rgba[1]; data[p4 + 2] = rgba[2]; data[p4 + 3] = rgba[3];
        }}
      }}

      // Isotermas suaves (contornos em 34,5°C, 36,0°C, 37,5°C e 39,0°C)
      if (document.getElementById('chk-iso').checked && mapLayerMode === 'temp') {{
        const isoLevels = [34.5, 36.0, 37.5, 39.0];
        for (let cy = 1; cy < bh - 1; cy++) {{
          for (let cx = 1; cx < bw - 1; cx++) {{
            const v = valField[cy * bw + cx];
            if (isNaN(v)) continue;
            const vr = valField[cy * bw + cx + 1];
            const vb = valField[(cy + 1) * bw + cx];
            if (isNaN(vr) || isNaN(vb)) continue;
            for (let k = 0; k < isoLevels.length; k++) {{
              const lv = isoLevels[k];
              if ((v < lv && vr >= lv) || (v >= lv && vr < lv) || (v < lv && vb >= lv) || (v >= lv && vb < lv)) {{
                const p4 = (cy * bw + cx) * 4;
                if (currentBasemap === 'std_osm') {{
                  data[p4] = 15; data[p4 + 1] = 23; data[p4 + 2] = 42; data[p4 + 3] = 115;
                }} else {{
                  data[p4] = 226; data[p4 + 1] = 232; data[p4 + 2] = 240; data[p4 + 3] = 105;
                }}
                break;
              }}
            }}
          }}
        }}
      }}

      offBufCtx.putImageData(imgData, 0, 0);
      simCtx.imageSmoothingEnabled = true;
      simCtx.imageSmoothingQuality = 'high';
      simCtx.drawImage(offBuf, 0, 0, size.x, size.y);
    }}

    let rafPending = false;
    function requestMapRender() {{
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {{
        rafPending = false;
        renderSimMap();
        rebuildCritBoxes();
      }});
    }}

    function setMapLayer(mode) {{
      mapLayerMode = mode;
      ['temp', 'delta', 'ndvi', 'prio'].forEach(m => {{
        document.getElementById('layer-' + m).className = (m === mode) ? 'active' : '';
      }});
      const bar = document.getElementById('legend-bar');
      const ticks = document.getElementById('legend-ticks');
      const cap = document.getElementById('legend-caption');
      if (mode === 'temp') {{
        bar.style.background = 'linear-gradient(90deg, #60a5fa 0%, #3b82f6 20%, #1e293b 50%, #d97706 75%, #ef4444 100%)';
        ticks.innerHTML = '<span>32</span><span>34</span><span>36</span><span>38</span><span>40</span>';
        cap.textContent = 'Temperatura da superfície (°C) · centro da escala = média regional 36,14 °C';
      }} else if (mode === 'delta') {{
        bar.style.background = 'linear-gradient(90deg, #38bdf8 0%, #1e293b 50%, #f87171 100%)';
        ticks.innerHTML = '<span>−2,0 °C</span><span>−1,0 °C</span><span>0,0 °C</span><span>+1,0 °C</span><span>+2,0 °C</span>';
        cap.textContent = 'Variação térmica simulada ΔLST (°C) em relação ao estado observado';
      }} else if (mode === 'ndvi') {{
        bar.style.background = 'linear-gradient(90deg, #784b37 0%, #4d7c0f 50%, #10b981 100%)';
        ticks.innerHTML = '<span>0,10</span><span>0,25</span><span>0,40</span><span>0,55</span><span>0,70+</span>';
        cap.textContent = 'Índice de Vegetação por Diferença Normalizada (NDVI)';
      }} else {{
        bar.style.background = 'linear-gradient(90deg, #34d399 0%, #1e293b 35%, #f59e0b 70%, #ef4444 100%)';
        ticks.innerHTML = '<span>Verde (≥0,35)</span><span>Interm.</span><span>Déficit P2</span><span>Crítico P1</span>';
        cap.textContent = 'Classes de prioridade para arborização urbana e conservação';
      }}
      requestMapRender();
    }}

    // Barra Móvel Antes | Depois
    const splitLine = document.getElementById('split-line');
    const splitHandle = document.getElementById('split-handle');
    const simStage = document.getElementById('sim-map-stage');
    let draggingSplit = false;

    function toggleSplitBar() {{
      splitEnabled = document.getElementById('chk-split').checked;
      splitLine.style.display = splitEnabled ? 'block' : 'none';
      splitHandle.style.display = splitEnabled ? 'flex' : 'none';
      requestMapRender();
    }}

    splitHandle.addEventListener('mousedown', (e) => {{
      e.stopPropagation();
      draggingSplit = true;
    }});
    window.addEventListener('mousemove', (e) => {{
      if (!draggingSplit) return;
      const rect = simStage.getBoundingClientRect();
      splitRatio = Math.max(0.06, Math.min(0.94, (e.clientX - rect.left) / rect.width));
      const pct = (splitRatio * 100).toFixed(2) + '%';
      splitLine.style.left = pct;
      splitHandle.style.left = pct;
      requestMapRender();
    }});
    window.addEventListener('mouseup', () => {{ draggingSplit = false; }});

    // Sincronizar atualização de temperatura a partir do estado de NDVI (em CELLS e no Grid 260x260)
    function recomputeTemperaturesFromNDVI() {{
      for (let i = 0; i < CELLS.length; i++) {{
        const c = CELLS[i];
        c.lst = c.lst0 + computeDeltaLST(c.ndvi0, c.ndvi, responseModel);
      }}
      for (let i = 0; i < TOTAL_G; i++) {{
        if (!VALID_MASK[i]) continue;
        lstCurG[i] = lst0G[i] + computeDeltaLST(ndvi0G[i], ndviCurG[i], responseModel);
      }}
      updateResultKPIs();
      requestMapRender();
    }}

    function clearScenarioChips() {{
      document.getElementById('btn-asis').classList.remove('active');
      ['tb1', 'tb2', 'tb3', 'ha1', 'ha2', 'ha3', 'ha4'].forEach(id => {{
        document.getElementById('chip-' + id).className = 'chip';
      }});
    }}

    function applyPresetScenario(code) {{
      clearScenarioChips();
      // Resetar primeiro para As-Is
      for (let i = 0; i < CELLS.length; i++) CELLS[i].ndvi = CELLS[i].ndvi0;
      for (let i = 0; i < TOTAL_G; i++) ndviCurG[i] = ndvi0G[i];

      if (code === 'asis') {{
        document.getElementById('btn-asis').classList.add('active');
        activeScenarioName = 'Estado atual observado (sem alterações)';
      }} else if (code.startsWith('tb')) {{
        const d = code === 'tb1' ? 0.05 : (code === 'tb2' ? 0.10 : 0.20);
        document.getElementById('chip-' + code).classList.add('active');
        activeScenarioName = `To-Be: +${{d.toFixed(2).replace('.', ',')}} NDVI nos 82 pontos críticos`;
        CELLS.forEach(c => {{ if (c.isCrit0) c.ndvi = Math.min(0.85, c.ndvi0 + d); }});
        for (let i = 0; i < TOTAL_G; i++) {{
          if (VALID_MASK[i] && lst0G[i] >= P90_LST && ndvi0G[i] < 0.20) {{
            ndviCurG[i] = Math.min(0.85, ndvi0G[i] + d);
          }}
        }}
      }} else if (code.startsWith('ha')) {{
        document.getElementById('chip-' + code).classList.add('active-warn');
        if (code === 'ha4') {{
          activeScenarioName = 'Hipótese A: Reduzir áreas verdes (NDVI ≥ 0,35) até 0,20';
          CELLS.forEach(c => {{ if (c.ndvi0 >= 0.35) c.ndvi = 0.20; }});
          for (let i = 0; i < TOTAL_G; i++) {{ if (VALID_MASK[i] && ndvi0G[i] >= 0.35) ndviCurG[i] = 0.20; }}
        }} else {{
          const d = code === 'ha1' ? -0.05 : (code === 'ha2' ? -0.10 : -0.20);
          activeScenarioName = `Hipótese A: ${{d.toFixed(2).replace('.', ',')}} NDVI nas áreas verdes`;
          CELLS.forEach(c => {{ if (c.ndvi0 >= 0.35) c.ndvi = Math.max(0.06, c.ndvi0 + d); }});
          for (let i = 0; i < TOTAL_G; i++) {{
            if (VALID_MASK[i] && ndvi0G[i] >= 0.35) ndviCurG[i] = Math.max(0.06, ndvi0G[i] + d);
          }}
        }}
      }}
      recomputeTemperaturesFromNDVI();
    }}

    function applyBairroIntervention() {{
      clearScenarioChips();
      const bIdx = parseInt(selSimBairro.value);
      const bName = BAIRRO_LIST[bIdx];
      const delta = parseFloat(document.getElementById('slider-bairro-delta').value);
      activeScenarioName = `Bairro ${{bName}}: ${{delta >= 0 ? '+' : ''}}${{delta.toFixed(2).replace('.', ',')}} NDVI`;

      CELLS.forEach(c => {{
        if (c.bIdx === bIdx) c.ndvi = Math.max(0.06, Math.min(0.85, c.ndvi + delta));
      }});
      for (let i = 0; i < TOTAL_G; i++) {{
        if (VALID_MASK[i] && BAIRRO_IDX_GRID[i] === bIdx) {{
          ndviCurG[i] = Math.max(0.06, Math.min(0.85, ndviCurG[i] + delta));
        }}
      }}
      recomputeTemperaturesFromNDVI();
    }}

    function setBrush(mode) {{
      brushMode = mode;
      ['off', 'plant', 'cut'].forEach(m => {{
        document.getElementById('brush-' + m).className = 'chip' + (m === mode ? (m === 'cut' ? ' active-warn' : ' active') : '');
      }});
      if (mode === 'off') {{
        map.dragging.enable();
        document.getElementById('leaflet-map').style.cursor = 'grab';
        brushCircle.setStyle({{ opacity: 0, fillOpacity: 0 }});
      }} else {{
        map.dragging.disable();
        document.getElementById('leaflet-map').style.cursor = 'crosshair';
        const col = mode === 'plant' ? '#5eead4' : '#f87171';
        brushCircle.setStyle({{ color: col, fillColor: col, opacity: 0.9, fillOpacity: 0.12 }});
      }}
    }}

    function updateBrushRadius() {{
      const r = parseInt(document.getElementById('slider-brush-r').value);
      document.getElementById('lbl-brush-r').textContent = r + ' m';
      brushCircle.setRadius(r);
    }}

    function setResponseModel(m) {{
      responseModel = m;
      document.getElementById('mod-linear').className = 'chip' + (m === 'linear' ? ' active' : '');
      document.getElementById('mod-spline').className = 'chip' + (m === 'spline' ? ' active' : '');
      document.getElementById('lbl-model-desc').textContent = m === 'spline'
        ? 'Spline cúbica: o efeito é maior em áreas muito verdes (NDVI > 0,40) e mais gradual na faixa intermediária (NDVI 0,20–0,35).'
        : 'Regressão linear OLS: taxa constante de −5,37 °C por unidade de NDVI em toda a faixa espectral.';
      recomputeTemperaturesFromNDVI();
    }}

    function applyBrushStroke(latlng) {{
      if (brushMode === 'off') return;
      clearScenarioChips();
      activeScenarioName = 'Pincel: mudanças desenhadas no mapa';

      const step = brushMode === 'plant' ? 0.08 : -0.08;
      const radiusM = parseFloat(document.getElementById('slider-brush-r').value);
      const mPerLon = 111320.0 * Math.cos(-25.4284 * Math.PI / 180.0);
      const mPerLat = 110780.0;

      CELLS.forEach(c => {{
        const dist = Math.hypot((c.lon - latlng.lng) * mPerLon, (c.lat - latlng.lat) * mPerLat);
        if (dist <= radiusM) {{
          const w = Math.exp(-0.5 * Math.pow(dist / (radiusM * 0.55), 2));
          c.ndvi = Math.max(0.06, Math.min(0.85, c.ndvi + step * w));
        }}
      }});

      for (let r = 0; r < N; r++) {{
        const lat = GRID_BOUNDS.north - (r / (N - 1)) * (GRID_BOUNDS.north - GRID_BOUNDS.south);
        const dy = (lat - latlng.lat) * mPerLat;
        if (Math.abs(dy) > radiusM) continue;
        for (let col = 0; col < N; col++) {{
          const idx = r * N + col;
          if (!VALID_MASK[idx]) continue;
          const lon = GRID_BOUNDS.west + (col / (N - 1)) * (GRID_BOUNDS.east - GRID_BOUNDS.west);
          const dist = Math.hypot((lon - latlng.lng) * mPerLon, dy);
          if (dist <= radiusM) {{
            const w = Math.exp(-0.5 * Math.pow(dist / (radiusM * 0.55), 2));
            ndviCurG[idx] = Math.max(0.06, Math.min(0.85, ndviCurG[idx] + step * w));
          }}
        }}
      }}
      recomputeTemperaturesFromNDVI();
    }}

    // Fração de Cobertura Vegetal Fv via NDVI escalonado quadrático (revisado por Gao et al., 2020)
    // Endmembers observados na amostra de Curitiba: NDVI_min = 0.06 (superfície impermeável pura), NDVI_max = 0.85 (bosque fechado)
    function calcFractionalVegCover(ndviVal) {{
      const u = Math.max(0.0, Math.min(1.0, (ndviVal - 0.06) / (0.85 - 0.06)));
      return u * u;
    }}

    // Atualizar Cartão de RESULTADO exatamente sobre as 2.870 quadras de 1 ha
    function updateResultKPIs() {{
      let sumAll = 0, sumAll0 = 0;
      let alteredCount = 0, sumDeltaAltered = 0, sumDeltaFvHa = 0;
      let sumCiLow = 0, sumCiHigh = 0;
      let p90Cnt = 0, p90Cnt0 = 0;
      let critCnt = 0, critCnt0 = 0;
      let p10Cnt = 0, p10Cnt0 = 0;

      for (let i = 0; i < CELLS.length; i++) {{
        const c = CELLS[i];
        sumAll += c.lst;
        sumAll0 += c.lst0;
        const dNdvi = c.ndvi - c.ndvi0;
        sumDeltaFvHa += (calcFractionalVegCover(c.ndvi) - calcFractionalVegCover(c.ndvi0));

        if (c.lst0 >= P90_LST) p90Cnt0++;
        if (c.lst >= P90_LST) p90Cnt++;

        if (c.isCrit0) critCnt0++;
        if (c.lst >= P90_LST && c.ndvi < 0.20) critCnt++;

        if (c.lst0 <= P10_LST) p10Cnt0++;
        if (c.lst <= P10_LST) p10Cnt++;

        if (Math.abs(dNdvi) > 0.002) {{
          alteredCount++;
          sumDeltaAltered += (c.lst - c.lst0);
          const b1 = dNdvi * SLOPE_CI_LOW;
          const b2 = dNdvi * SLOPE_CI_HIGH;
          sumCiLow += Math.min(b1, b2);
          sumCiHigh += Math.max(b1, b2);
        }}
      }}

      document.getElementById('res-title').textContent = activeScenarioName;
      document.getElementById('res-altered-lbl').textContent = `Média na área alterada · ${{alteredCount}} ha`;

      const meanDeltaAlt = alteredCount > 0 ? (sumDeltaAltered / alteredCount) : 0.0;
      const ciL = alteredCount > 0 ? (sumCiLow / alteredCount) : 0.0;
      const ciH = alteredCount > 0 ? (sumCiHigh / alteredCount) : 0.0;

      const fmtSigned = (v, dec=2) => (v > 0.004 ? '+' : '') + v.toFixed(dec).replace('.', ',');
      const clsForTemp = v => Math.abs(v) < 0.005 ? 'delta-zero' : (v < 0 ? 'delta-cool' : 'delta-hot');

      const elAltVal = document.getElementById('res-altered-val');
      elAltVal.textContent = fmtSigned(meanDeltaAlt) + ' °C';
      elAltVal.className = 'res-hero-val ' + clsForTemp(meanDeltaAlt);
      document.getElementById('res-altered-ci').textContent =
        `IC 95% [${{fmtSigned(ciL)}} ; ${{fmtSigned(ciH)}}] °C`;

      const regMean = sumAll / CELLS.length;
      const regDelta = (sumAll - sumAll0) / CELLS.length;
      document.getElementById('res-reg-mean').textContent = regMean.toFixed(2).replace('.', ',') + ' °C';
      const elRegD = document.getElementById('res-reg-delta');
      elRegD.textContent = fmtSigned(regDelta) + ' °C';
      elRegD.className = 'res-cell-delta ' + clsForTemp(regDelta);

      const dP90 = p90Cnt - p90Cnt0;
      document.getElementById('res-p90-cnt').textContent = p90Cnt;
      const elP90D = document.getElementById('res-p90-delta');
      elP90D.textContent = (dP90 > 0 ? '+' : '') + dP90 + ' quadras';
      elP90D.className = 'res-cell-delta ' + (dP90 === 0 ? 'delta-zero' : (dP90 < 0 ? 'delta-cool' : 'delta-hot'));

      const dCrit = critCnt - critCnt0;
      document.getElementById('res-crit-cnt').textContent = critCnt;
      const elCritD = document.getElementById('res-crit-delta');
      elCritD.textContent = (dCrit > 0 ? '+' : '') + dCrit + ' quadras';
      elCritD.className = 'res-cell-delta ' + (dCrit === 0 ? 'delta-zero' : (dCrit < 0 ? 'delta-cool' : 'delta-hot'));

      const dP10 = p10Cnt - p10Cnt0;
      document.getElementById('res-p10-cnt').textContent = p10Cnt;
      const elP10D = document.getElementById('res-p10-delta');
      elP10D.textContent = (dP10 > 0 ? '+' : '') + dP10 + ' quadras';
      elP10D.className = 'res-cell-delta ' + (dP10 === 0 ? 'delta-zero' : (dP10 > 0 ? 'delta-cool' : 'delta-hot'));

      // Fração de Cobertura Vegetal equivalente em hectares (ΔFv * 1 ha por quadra — Gao et al., 2020)
      const canopyEqHa = sumDeltaFvHa;
      const elCan = document.getElementById('res-canopy-ha');
      elCan.textContent = fmtSigned(canopyEqHa, 1) + ' ha';
      elCan.className = Math.abs(canopyEqHa) < 0.05 ? 'delta-zero' : (canopyEqHa > 0 ? 'delta-cool' : 'delta-hot');
    }}

    // Hover Card & Pintura no Mapa
    let paintingMap = false;
    const hoverCard = document.getElementById('map-hover-card');

    map.on('mousemove', (e) => {{
      brushCircle.setLatLng(e.latlng);
      if (paintingMap && brushMode !== 'off') {{
        applyBrushStroke(e.latlng);
      }}

      // Checar se está dentro do círculo de 3 km para exibir o Hover Card
      const mPerLon = 111320.0 * Math.cos(-25.4284 * Math.PI / 180.0);
      const distC = Math.hypot((e.latlng.lng - (-49.2733)) * mPerLon, (e.latlng.lat - (-25.4284)) * 110780.0);
      if (distC > 3000.0) {{
        hoverCard.style.display = 'none';
        return;
      }}

      const t0 = sampleGridBilinear(lst0G, e.latlng.lng, e.latlng.lat);
      const t1 = sampleGridBilinear(lstCurG, e.latlng.lng, e.latlng.lat);
      const nd0 = sampleGridBilinear(ndvi0G, e.latlng.lng, e.latlng.lat);
      const nd1 = sampleGridBilinear(ndviCurG, e.latlng.lng, e.latlng.lat);
      const nb0 = sampleGridBilinear(ndbi0G, e.latlng.lng, e.latlng.lat);
      if (t0 === null) {{ hoverCard.style.display = 'none'; return; }}

      const gx = Math.round(((e.latlng.lng - GRID_BOUNDS.west) / (GRID_BOUNDS.east - GRID_BOUNDS.west)) * (N - 1));
      const gy = Math.round(((GRID_BOUNDS.north - e.latlng.lat) / (GRID_BOUNDS.north - GRID_BOUNDS.south)) * (N - 1));
      const bIdx = BAIRRO_IDX_GRID[gy * N + gx];
      const bName = bIdx >= 0 ? BAIRRO_LIST[bIdx] : 'Curitiba';

      const dt = t1 - t0;
      const changed = Math.abs(dt) > 0.02;
      let classe = 'Urbano intermediário';
      if (t1 >= P90_LST && nd1 < 0.20) classe = 'Ponto crítico (P1)';
      else if (nd1 < 0.20) classe = 'Déficit arbóreo (P2)';
      else if (nd1 >= 0.35) classe = 'Área verde amortecedora';

      const pt = e.containerPoint;
      const size = map.getSize();
      hoverCard.style.display = 'block';
      hoverCard.style.left = Math.min(size.x - 235, pt.x + 18) + 'px';
      hoverCard.style.top = Math.min(size.y - 145, Math.max(12, pt.y + 14)) + 'px';

      hoverCard.innerHTML = `
        <div class="hc-title">${{bName}}</div>
        <div class="hc-row"><span class="hc-lbl">Temperatura</span><span class="hc-val">${{changed ? `${{t0.toFixed(1).replace('.', ',')}} → ${{t1.toFixed(1).replace('.', ',')}} °C` : `${{t0.toFixed(1).replace('.', ',')}} °C`}}</span></div>
        ${{changed ? `<div class="hc-row"><span class="hc-lbl">Variação</span><span class="hc-val" style="color:${{dt < 0 ? 'var(--accent-blue)' : 'var(--accent-red)'}}">${{dt > 0 ? '+' : ''}}${{dt.toFixed(2).replace('.', ',')}} °C</span></div>` : ''}}
        <div class="hc-row"><span class="hc-lbl">NDVI</span><span class="hc-val">${{changed ? `${{nd0.toFixed(2).replace('.', ',')}} → ${{nd1.toFixed(2).replace('.', ',')}}` : nd0.toFixed(2).replace('.', ',')}}</span></div>
        <div class="hc-row"><span class="hc-lbl">NDBI</span><span class="hc-val">${{(nb0 >= 0 ? '+' : '') + nb0.toFixed(2).replace('.', ',')}}</span></div>
        <div class="hc-row"><span class="hc-lbl">Classe</span><span class="hc-val" style="color:var(--accent-mint);">${{classe}}</span></div>
      `;
    }});

    map.getContainer().addEventListener('mouseleave', () => {{
      hoverCard.style.display = 'none';
      paintingMap = false;
    }});
    map.on('mousedown', (e) => {{
      if (brushMode !== 'off' && e.originalEvent.button === 0) {{
        paintingMap = true;
        applyBrushStroke(e.latlng);
      }}
    }});
    window.addEventListener('mouseup', () => {{ paintingMap = false; }});

    map.on('move zoom moveend zoomend resize', requestMapRender);

    // Alternância de Tema Claro / Escuro (persistida em localStorage)
    function applySiteTheme(theme, syncBasemap = true) {{
      const isLight = (theme === 'light');
      if (isLight) {{
        document.documentElement.setAttribute('data-theme', 'light');
        document.getElementById('theme-icon').textContent = '🌙';
        document.getElementById('theme-label').textContent = 'Modo Escuro';
      }} else {{
        document.documentElement.removeAttribute('data-theme');
        document.getElementById('theme-icon').textContent = '☀️';
        document.getElementById('theme-label').textContent = 'Modo Claro';
      }}

      if (syncBasemap) {{
        const selBase = document.getElementById('sel-basemap');
        if (isLight && selBase.value === 'dark_osm') {{
          selBase.value = 'std_osm';
          changeBasemap('std_osm');
        }} else if (!isLight && selBase.value === 'std_osm') {{
          selBase.value = 'dark_osm';
          changeBasemap('dark_osm');
        }}
      }}

      drawScatterPlot();
      requestMapRender();
    }}

    function toggleSiteTheme() {{
      const cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
      const next = cur === 'light' ? 'dark' : 'light';
      try {{ localStorage.setItem('curitiba_uhi_theme', next); }} catch (e) {{}}
      applySiteTheme(next, true);
    }}

    // Inicializar tudo
    updateSelectedBairroMeta();
    updateResultKPIs();
    let savedTheme = 'dark';
    try {{ savedTheme = localStorage.getItem('curitiba_uhi_theme') || 'dark'; }} catch (e) {{}}
    applySiteTheme(savedTheme, true);
  </script>
</body>
</html>
"""

    out_main = BASE_DIR / "Apresentacao_Ilhas_de_Calor_Curitiba.html"
    out_sim = BASE_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html"
    out_main.write_text(html, encoding="utf-8")
    out_sim.write_text(html, encoding="utf-8")
    (MAPAS_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html").write_text(html, encoding="utf-8")

    bat = '@echo off\ncd /d "%~dp0"\nstart "" "http://localhost:8765/Apresentacao_Ilhas_de_Calor_Curitiba.html"\npython -m http.server 8765\n'
    (BASE_DIR / "Abrir_Apresentacao_Interativa.bat").write_text(bat, encoding="utf-8")
    print(f"Site-apresentação gerado com sucesso em: {out_main}")


if __name__ == "__main__":
    main()

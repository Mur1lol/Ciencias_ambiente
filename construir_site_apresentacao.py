"""
Gera o Dashboard Interativo de Simulação de Arborização e Ilhas de Calor de Curitiba
(Simulador_Interativo_Arborizacao_Curitiba.html e Apresentacao_Ilhas_de_Calor_Curitiba.html):
Layout enxuto de Dashboard em tela cheia (100vh), sem textos longos, focado na simulação espacial:
  - Mapa interativo multizoom (OpenStreetMap / Satélite) com barra móvel "ATUAL | CENÁRIO"
  - Camadas: Temperatura (LST), Variação ΔT, Vegetação (NDVI) e Prioridade
  - Cenários To-Be, Hipótese A, intervenção por bairro, pincel livre e alternância Linear / Não Linear
  - Alternador Modo Escuro / Modo Claro (otimizado para projetor em sala de aula)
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

    bairro_summary = []
    p90 = float(df["LST"].quantile(0.90))
    for b in bairros_validos:
        g = df[df["bairro"] == b]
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

    cx_lon, cy_lat = -49.2733, -25.4284
    lon_min, lon_max = -49.3055, -49.2411
    lat_min, lat_max = -25.4568, -25.4000
    N_GRID = 260

    grid_lon = np.linspace(lon_min, lon_max, N_GRID)
    grid_lat = np.linspace(lat_max, lat_min, N_GRID)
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
  <title>Ilhas de Calor de Curitiba — Dashboard de Simulação (UTFPR)</title>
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
      --row-border: #1c222b;
      --topbar-bg: #0f1319;
      --tooltip-bg: rgba(15, 19, 25, 0.96);
      --text-heading: #f8fafc;
      --text-main: #e6edf3;
      --text-body: #c9d1d9;
      --text-muted: #8b949e;
      --text-dim: #6e7681;
      --accent-mint: #5eead4;
      --accent-green: #34d399;
      --accent-blue: #60a5fa;
      --accent-amber: #f59e0b;
      --accent-red: #f87171;
      --btn-mint-bg: #5eead4;
      --btn-mint-fg: #0b1319;
      --pill-active-fg: #ffffff;
    }}

    html[data-theme="light"] {{
      --bg-page: #f1f5f9;
      --bg-panel: #ffffff;
      --bg-card: #f8fafc;
      --bg-deep: #f1f5f9;
      --bg-input: #e2e8f0;
      --border: #cbd5e1;
      --border-light: #94a3b8;
      --row-border: #e2e8f0;
      --topbar-bg: #ffffff;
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
      --btn-mint-bg: #0f766e;
      --btn-mint-fg: #ffffff;
      --pill-active-fg: #0f172a;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      height: 100%; width: 100%; overflow: hidden;
      background: var(--bg-page); color: var(--text-main);
      font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }}

    .app-shell {{
      display: flex; flex-direction: column; height: 100vh; width: 100vw;
    }}

    /* Compact Dashboard Header */
    .topbar {{
      height: 46px; flex-shrink: 0;
      background: var(--topbar-bg);
      border-bottom: 1px solid var(--border);
      padding: 0 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }}
    .brand {{ display: flex; align-items: center; gap: 9px; font-weight: 650; font-size: 0.9rem; color: var(--text-heading); }}
    .brand-dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--accent-mint); box-shadow: 0 0 8px var(--accent-mint); }}
    .brand-tag {{ font-size: 0.74rem; color: var(--text-muted); font-weight: 400; padding-left: 9px; border-left: 1px solid var(--border-light); }}
    .topbar-right {{ display: flex; align-items: center; gap: 10px; }}
    .theme-btn {{
      display: inline-flex; align-items: center; gap: 6px;
      background: var(--bg-card); color: var(--text-heading);
      border: 1px solid var(--border-light); border-radius: 6px;
      padding: 5px 11px; font-size: 0.76rem; font-weight: 600;
      cursor: pointer; transition: all 0.15s; white-space: nowrap;
    }}
    .theme-btn:hover {{ background: var(--bg-input); border-color: var(--accent-mint); }}

    /* Fullscreen Dashboard Workspace */
    .dashboard-main {{
      flex: 1; min-height: 0;
      display: grid; grid-template-columns: 1fr 355px; gap: 12px;
      padding: 10px 14px;
    }}

    /* Left Map Panel */
    .map-card {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 11px;
      padding: 9px 12px 10px;
      display: flex; flex-direction: column; gap: 8px;
      min-height: 0; height: 100%;
    }}
    .map-topbar {{
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
      flex-shrink: 0;
    }}
    .pill-tabs {{ display: flex; background: var(--bg-deep); padding: 2px; border-radius: 7px; border: 1px solid var(--border); gap: 2px; }}
    .pill-tabs button {{
      background: transparent; border: none; color: var(--text-muted); font-size: 0.75rem; font-weight: 550;
      padding: 5px 11px; border-radius: 5px; cursor: pointer; transition: all 0.15s;
    }}
    .pill-tabs button.active {{ background: var(--bg-input); color: var(--pill-active-fg); font-weight: 650; box-shadow: 0 1px 2px rgba(0,0,0,0.16); }}

    .chk-group {{ display: flex; align-items: center; gap: 12px; font-size: 0.76rem; color: var(--text-body); flex-wrap: wrap; }}
    .chk-group label {{ display: flex; align-items: center; gap: 4px; cursor: pointer; user-select: none; }}
    .chk-group input[type="checkbox"] {{ accent-color: var(--accent-blue); width: 13px; height: 13px; cursor: pointer; }}
    .base-select {{
      background: var(--bg-input); color: var(--text-main); border: 1px solid var(--border-light);
      border-radius: 6px; padding: 3px 7px; font-size: 0.74rem; cursor: pointer;
    }}

    #sim-map-stage {{
      position: relative; flex: 1; min-height: 0; width: 100%;
      border-radius: 8px; overflow: hidden;
      border: 1px solid var(--border); background: var(--bg-deep); user-select: none;
    }}
    #leaflet-map {{ width: 100%; height: 100%; background: var(--bg-deep); }}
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
      position: absolute; top: 10px; font-size: 0.66rem; font-weight: 700; letter-spacing: 0.8px;
      padding: 2.5px 7px; border-radius: 4px; background: rgba(13, 17, 23, 0.86);
      color: #f8fafc; border: 1px solid rgba(255,255,255,0.22); z-index: 655; pointer-events: none;
    }}
    #tag-atual {{ right: 8px; }}
    #tag-cenario {{ left: 8px; }}
    .north-badge {{
      position: absolute; top: 12px; right: 14px; z-index: 600; pointer-events: none;
      color: #f8fafc; text-shadow: 0 1px 4px rgba(0,0,0,0.85); font-size: 0.7rem; font-weight: 700; text-align: center; line-height: 1.1;
    }}

    /* Floating Hover Info Card inside Map */
    #map-hover-card {{
      position: absolute; display: none; z-index: 700; pointer-events: none;
      background: var(--tooltip-bg); border: 1px solid var(--border-light); border-radius: 8px;
      padding: 9px 11px; min-width: 210px; font-size: 0.75rem; color: var(--text-main);
      box-shadow: 0 8px 24px rgba(0,0,0,0.32);
    }}
    .hc-title {{ font-weight: 700; font-size: 0.8rem; color: var(--text-heading); margin-bottom: 5px; padding-bottom: 4px; border-bottom: 1px solid var(--border); }}
    .hc-row {{ display: flex; justify-content: space-between; gap: 12px; margin: 2px 0; }}
    .hc-lbl {{ color: var(--text-muted); }}
    .hc-val {{ font-weight: 600; font-variant-numeric: tabular-nums; }}

    /* Slim Map Legend Bar */
    .map-footer {{
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
      flex-shrink: 0; padding-top: 1px;
    }}
    .scale-left {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
    .colorbar-wrap {{ display: flex; flex-direction: column; gap: 2px; width: 250px; }}
    .colorbar {{
      height: 8px; border-radius: 4px; border: 1px solid var(--border-light);
      background: linear-gradient(90deg, #60a5fa 0%, #3b82f6 20%, #1e293b 50%, #d97706 75%, #ef4444 100%);
    }}
    .colorbar-ticks {{ display: flex; justify-content: space-between; font-size: 0.66rem; color: var(--text-muted); font-variant-numeric: tabular-nums; }}
    .colorbar-caption {{ font-size: 0.72rem; color: var(--text-muted); }}
    .data-credit {{ font-size: 0.68rem; color: var(--text-dim); }}

    /* Right Sidebar Controls & KPIs */
    .sim-side {{
      display: flex; flex-direction: column; gap: 8px;
      min-height: 0; height: 100%; overflow-y: auto; padding-right: 2px;
    }}
    .ctrl-card {{
      background: var(--bg-panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
      display: flex; flex-direction: column; gap: 7px; flex-shrink: 0;
    }}
    .ctrl-header {{
      display: flex; justify-content: space-between; align-items: center;
      font-size: 0.7rem; font-weight: 700; letter-spacing: 0.8px; color: var(--text-muted); text-transform: uppercase;
    }}
    .ctrl-group {{ display: flex; flex-direction: column; gap: 5px; padding-top: 7px; border-top: 1px solid var(--row-border); }}
    .ctrl-group:first-of-type {{ border-top: none; padding-top: 0; }}
    .ctrl-label-row {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.75rem; color: var(--text-body); }}
    .ctrl-hint {{ font-size: 0.68rem; color: var(--text-dim); }}

    .asis-btn {{
      width: 100%; display: flex; justify-content: space-between; align-items: center;
      padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border-light);
      background: var(--bg-input); color: var(--text-heading); font-size: 0.77rem; font-weight: 600; cursor: pointer;
    }}
    .asis-btn.active {{ border-color: var(--accent-mint); background: rgba(15, 118, 110, 0.14); }}
    .chip-row {{ display: flex; gap: 4px; flex-wrap: wrap; }}
    .chip {{
      flex: 1; min-width: 56px; padding: 5px 6px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--bg-card); color: var(--text-body); font-size: 0.73rem; font-weight: 550;
      cursor: pointer; text-align: center; transition: all 0.14s;
    }}
    .chip:hover {{ border-color: var(--border-light); background: var(--bg-input); color: var(--text-heading); }}
    .chip.active {{ background: rgba(15, 118, 110, 0.14); border-color: var(--accent-mint); color: var(--accent-mint); font-weight: 650; }}
    .chip.active-warn {{ background: rgba(220, 38, 38, 0.14); border-color: var(--accent-red); color: var(--accent-red); font-weight: 650; }}

    .ctrl-select {{
      width: 100%; padding: 5px 8px; border-radius: 6px; background: var(--bg-card);
      border: 1px solid var(--border-light); color: var(--text-main); font-size: 0.76rem;
    }}
    input[type="range"].clean-slider {{
      width: 100%; height: 4px; accent-color: var(--accent-mint); cursor: pointer;
    }}
    input[type="range"].clean-slider.slider-neg {{
      accent-color: var(--accent-red);
    }}
    .apply-bairro-row {{ display: flex; align-items: center; gap: 8px; margin-top: 1px; }}
    .btn-mint {{
      padding: 5px 11px; border-radius: 6px; border: none; background: var(--btn-mint-bg);
      color: var(--btn-mint-fg); font-size: 0.74rem; font-weight: 700; cursor: pointer; white-space: nowrap; transition: background 0.15s;
    }}
    .btn-mint.btn-neg {{
      background: var(--accent-red); color: #ffffff;
    }}
    .btn-mint:hover {{ filter: brightness(1.08); }}
    .bairro-meta {{ font-size: 0.69rem; color: var(--text-muted); font-variant-numeric: tabular-nums; }}

    /* Result KPIs Card */
    .res-reset {{
      background: var(--bg-input); border: 1px solid var(--border-light); color: var(--text-body);
      padding: 2px 8px; border-radius: 5px; font-size: 0.68rem; cursor: pointer; text-transform: none; letter-spacing: 0;
    }}
    .res-reset:hover {{ color: var(--text-heading); border-color: var(--accent-mint); }}
    .res-scenario-name {{ font-size: 0.77rem; font-weight: 650; color: var(--text-heading); }}
    .res-hero-box {{
      background: var(--bg-deep); border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px;
    }}
    .res-hero-lbl {{ font-size: 0.69rem; color: var(--text-muted); }}
    .res-hero-val {{ font-size: 1.38rem; font-weight: 750; margin: 1px 0; font-variant-numeric: tabular-nums; }}
    .res-hero-ci {{ font-size: 0.69rem; color: var(--text-dim); font-family: 'Consolas', monospace; }}
    .res-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
    .res-cell {{ background: var(--bg-deep); border: 1px solid var(--border); border-radius: 7px; padding: 7px 9px; }}
    .res-cell-lbl {{ font-size: 0.67rem; color: var(--text-muted); }}
    .res-cell-val {{ font-size: 1.04rem; font-weight: 700; color: var(--text-heading); margin-top: 1px; font-variant-numeric: tabular-nums; }}
    .res-cell-delta {{ font-size: 0.68rem; margin-top: 1px; font-weight: 600; font-variant-numeric: tabular-nums; }}
    .delta-cool {{ color: var(--accent-blue); }}
    .delta-hot {{ color: var(--accent-red); }}
    .delta-zero {{ color: var(--text-dim); }}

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

    @media (max-width: 980px) {{
      html, body {{ overflow: auto; height: auto; }}
      .app-shell {{ height: auto; min-height: 100vh; }}
      .dashboard-main {{ grid-template-columns: 1fr; }}
      #sim-map-stage {{ height: 72vh; min-height: 520px; }}
    }}
  </style>
</head>
<body>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <span class="brand-dot"></span>
        <span>Ilhas de Calor de Curitiba — Simulador de Arborização</span>
        <span class="brand-tag">GEE · Landsat 8/9 (2025/12–2026/02) · Grade 100 m (2.870 ha)</span>
      </div>
      <div class="topbar-right">
        <button class="theme-btn" id="theme-toggle-btn" onclick="toggleSiteTheme()" title="Alternar entre Modo Escuro e Modo Claro">
          <span id="theme-icon">☀️</span>
          <span id="theme-label">Modo Claro</span>
        </button>
      </div>
    </header>

    <main class="dashboard-main">
      <!-- MAPA PRINCIPAL -->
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
          <div class="scale-left">
            <div class="colorbar-wrap">
              <div class="colorbar" id="legend-bar"></div>
              <div class="colorbar-ticks" id="legend-ticks">
                <span>32</span><span>34</span><span>36</span><span>38</span><span>40</span>
              </div>
            </div>
            <div class="colorbar-caption" id="legend-caption">
              LST de superfície (°C · ~10h15) · média 36,14 °C · quadrados = 82 críticos (≥ 38,24 °C e NDVI &lt; 0,20)
            </div>
          </div>
          <div class="data-credit">
            USGS Landsat 8/9 via Google Earth Engine · © OpenStreetMap
          </div>
        </div>
      </div>

      <!-- PAINEL LATERAL EM BLOCOS SEPARADOS -->
      <aside class="sim-side">
        <!-- BLOCO 1: CENÁRIOS PRÉ-DEFINIDOS -->
        <div class="ctrl-card">
          <div class="ctrl-header">
            <span>Cenários Pré-Definidos</span>
            <button class="res-reset" onclick="fitCircleView()" title="Centralizar o círculo de 3 km na tela">Enquadrar 3 km</button>
          </div>

          <div class="ctrl-group">
            <button id="btn-asis" class="asis-btn active" onclick="applyPresetScenario('asis')">
              <span>Estado atual (As-Is)</span>
              <span style="font-size:0.68rem; color:var(--text-muted); font-weight:400;">observado</span>
            </button>
          </div>

          <div class="ctrl-group">
            <div class="ctrl-label-row">
              <span>Arborizar 82 pontos críticos</span>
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
              <button class="chip" id="chip-ha1" onclick="applyPresetScenario('ha1')">−0,05</button>
              <button class="chip" id="chip-ha2" onclick="applyPresetScenario('ha2')">−0,10</button>
              <button class="chip" id="chip-ha3" onclick="applyPresetScenario('ha3')">−0,20</button>
              <button class="chip" id="chip-ha4" onclick="applyPresetScenario('ha4')">até 0,20</button>
            </div>
          </div>
        </div>

        <!-- BLOCO 2: SIMULAÇÃO POR BAIRRO -->
        <div class="ctrl-card">
          <div class="ctrl-header">
            <span>Simulação por Bairro</span>
          </div>
          <select class="ctrl-select" id="sel-sim-bairro" onchange="updateSelectedBairroMeta()"></select>
          <div class="ctrl-label-row">
            <span style="font-size:0.71rem; color:var(--text-muted);">Variação de NDVI</span>
            <b style="font-size:0.74rem; color:var(--accent-mint);" id="lbl-bairro-delta">+0,10</b>
          </div>
          <input type="range" class="clean-slider" id="slider-bairro-delta" min="-0.25" max="0.30" step="0.01" value="0.10" oninput="updateBairroSliderLabel()" />
          <div class="apply-bairro-row">
            <button class="btn-mint" id="btn-apply-bairro" onclick="applyBairroIntervention()">Aplicar ao bairro</button>
            <span class="bairro-meta" id="lbl-bairro-meta">-- ha · NDVI -- · -- °C</span>
          </div>
        </div>

        <!-- BLOCO 3: SIMULAÇÃO LIVRE (PINCEL) -->
        <div class="ctrl-card">
          <div class="ctrl-header">
            <span>Simulação Livre (Pincel)</span>
            <span class="ctrl-hint" style="text-transform:none; font-weight:500;">clique e arraste</span>
          </div>
          <div class="chip-row">
            <button class="chip active" id="brush-off" onclick="setBrush('off')">Desligado</button>
            <button class="chip" id="brush-plant" onclick="setBrush('plant')">Plantar</button>
            <button class="chip" id="brush-cut" onclick="setBrush('cut')">Cortar</button>
          </div>
          <div class="ctrl-label-row">
            <span style="font-size:0.71rem; color:var(--text-muted);">Raio do pincel</span>
            <span style="font-size:0.72rem; color:var(--text-main);" id="lbl-brush-r">220 m</span>
          </div>
          <input type="range" class="clean-slider" id="slider-brush-r" min="100" max="600" step="20" value="220" oninput="updateBrushRadius()" />
        </div>

        <!-- BLOCO 4: RESULTADO -->
        <div class="ctrl-card">
          <div class="ctrl-header">
            <span>Resultado</span>
            <button class="res-reset" onclick="applyPresetScenario('asis')">Restaurar atual</button>
          </div>

          <div class="res-scenario-name" id="res-title">Estado atual observado</div>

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
              <div class="res-cell-lbl">Refúgios ≤ P10</div>
              <div class="res-cell-val" id="res-p10-cnt">287</div>
              <div class="res-cell-delta delta-zero" id="res-p10-delta">0 quadras</div>
            </div>
          </div>

          <div class="res-hero-box" style="padding:7px 10px; display:flex; justify-content:space-between; align-items:center;">
            <span class="res-hero-lbl">Dossel equivalente ΔFv (Gao et al., 2020)</span>
            <span style="font-size:0.98rem; font-weight:700;" class="delta-zero" id="res-canopy-ha">0,0 ha</span>
          </div>
        </div>
      </aside>
    </main>
  </div>

  <script>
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
    const OLS_SLOPE = MODEL_DATA.meta.ols_slope;
    const SLOPE_CI_LOW = MODEL_DATA.meta.slope_ci95[0];
    const SLOPE_CI_HIGH = MODEL_DATA.meta.slope_ci95[1];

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
      if (modelType === 'linear') return OLS_SLOPE * (ndviNew - ndviOld);
      return evalSplineLUT(ndviNew, 'spline') - evalSplineLUT(ndviOld, 'spline');
    }}

    const CELLS = CELLS_RAW.map(r => ({{
      lon: r[0], lat: r[1], lst0: r[2], ndvi0: r[3], ndbi0: r[4], bIdx: r[5], id: r[6],
      lst: r[2], ndvi: r[3],
      isCrit0: (r[2] >= P90_LST && r[3] < 0.20)
    }}));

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

    // Modelo fixado na Curva Não Linear (Spline Cúbica validada)
    const responseModel = 'spline';
    // Piso físico urbano sem cobertura arbórea (NDVI <= 0,20 = concreto/asfalto/telhado puro; não há árvores para remover abaixo disso)
    const BARE_URBAN_NDVI = 0.20;

    function applyNdviChangeWithPhysicalBounds(curNdvi, delta) {{
      if (delta < 0) {{
        // Se o local já é solo impermeável / sem árvores (NDVI <= 0,20), não há árvores para cortar!
        if (curNdvi <= BARE_URBAN_NDVI) return curNdvi;
        return Math.max(BARE_URBAN_NDVI, curNdvi + delta);
      }}
      return Math.min(0.85, curNdvi + delta);
    }}

    let mapLayerMode = 'temp';
    let brushMode = 'off';
    let activeScenarioName = 'Estado atual observado';
    let splitEnabled = true;
    let splitRatio = 0.58;
    let currentBasemap = 'dark_osm';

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
      minZoom: 12.5,
      maxZoom: 19,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      layers: [osmLayer],
      zoomControl: false
    }});
    L.control.zoom({{ position: 'bottomright' }}).addTo(map);
    L.control.scale({{ metric: true, imperial: false, position: 'bottomleft' }}).addTo(map);

    const bairrosLayer = L.geoJSON(BAIRROS_GEOJSON, {{
      style: {{ color: 'rgba(226, 232, 240, 0.35)', weight: 1.3, fill: false, interactive: false }}
    }}).addTo(map);

    const circle3km = L.circle([-25.4284, -49.2733], {{
      radius: 3000, color: 'rgba(226, 232, 240, 0.55)', weight: 1.8, fill: false, interactive: false
    }}).addTo(map);

    function fitCircleView() {{
      map.invalidateSize();
      map.fitBounds(circle3km.getBounds(), {{ padding: [16, 16] }});
    }}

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

    const critBoxesGroup = L.layerGroup().addTo(map);
    const brushCircle = L.circle([-25.4284, -49.2733], {{
      radius: 220, color: '#5eead4', weight: 1.5, dashArray: '4,4', fillColor: '#5eead4', fillOpacity: 0.1, interactive: false, opacity: 0
    }}).addTo(map);

    function rebuildCritBoxes() {{
      critBoxesGroup.clearLayers();
      if (!document.getElementById('chk-crit').checked) return;
      const size = map.getSize();
      const splitPx = splitEnabled ? size.x * splitRatio : -1;
      const isLightMap = (currentBasemap === 'std_osm');

      CELLS.forEach(c => {{
        const pt = map.latLngToContainerPoint([c.lat, c.lon]);
        const useScenario = (!splitEnabled) || (pt.x >= splitPx);
        const isCrit = useScenario ? (c.lst >= P90_LST && c.ndvi < 0.20) : c.isCrit0;
        if (!isCrit) return;

        const dLat = 0.00045, dLon = 0.00049;
        L.rectangle([[c.lat - dLat, c.lon - dLon], [c.lat + dLat, c.lon + dLon]], {{
          color: isLightMap ? 'rgba(127, 29, 29, 0.92)' : 'rgba(255, 243, 224, 0.85)',
          weight: isLightMap ? 1.45 : 1.15,
          fill: false,
          interactive: false
        }}).addTo(critBoxesGroup);
      }});
    }}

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
      const sl = document.getElementById('slider-bairro-delta');
      const lbl = document.getElementById('lbl-bairro-delta');
      const btn = document.getElementById('btn-apply-bairro');
      const v = parseFloat(sl.value);
      lbl.textContent = (v > 0 ? '+' : '') + v.toFixed(2).replace('.', ',');
      if (v < -0.001) {{
        sl.classList.add('slider-neg');
        btn.classList.add('btn-neg');
        lbl.style.color = 'var(--accent-red)';
      }} else if (v > 0.001) {{
        sl.classList.remove('slider-neg');
        btn.classList.remove('btn-neg');
        lbl.style.color = 'var(--accent-mint)';
      }} else {{
        sl.classList.remove('slider-neg');
        btn.classList.remove('btn-neg');
        lbl.style.color = 'var(--text-muted)';
      }}
    }}

    function colorForTemp(t) {{
      const diff = t - 36.14;
      if (currentBasemap === 'std_osm') {{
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
      if (t >= P90_LST && nd < 0.20) return [239, 68, 68, 210];
      if (t < P90_LST && nd < 0.20) return [245, 158, 11, 175];
      if (t >= P90_LST && nd >= 0.20) return [251, 146, 60, 165];
      if (nd >= 0.35) return [52, 211, 153, 155];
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
      if (size.x <= 0 || size.y <= 0) return;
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
        cap.textContent = 'LST de superfície (°C · ~10h15) · média 36,14 °C · quadrados = 82 críticos (≥ 38,24 °C e NDVI < 0,20)';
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
      for (let i = 0; i < CELLS.length; i++) CELLS[i].ndvi = CELLS[i].ndvi0;
      for (let i = 0; i < TOTAL_G; i++) ndviCurG[i] = ndvi0G[i];

      if (code === 'asis') {{
        document.getElementById('btn-asis').classList.add('active');
        activeScenarioName = 'Estado atual observado';
      }} else if (code.startsWith('tb')) {{
        const d = code === 'tb1' ? 0.05 : (code === 'tb2' ? 0.10 : 0.20);
        document.getElementById('chip-' + code).classList.add('active');
        activeScenarioName = `To-Be: +${{d.toFixed(2).replace('.', ',')}} NDVI nos 82 críticos`;
        CELLS.forEach(c => {{ if (c.isCrit0) c.ndvi = Math.min(0.85, c.ndvi0 + d); }});
        for (let i = 0; i < TOTAL_G; i++) {{
          if (VALID_MASK[i] && lst0G[i] >= P90_LST && ndvi0G[i] < 0.20) {{
            ndviCurG[i] = Math.min(0.85, ndvi0G[i] + d);
          }}
        }}
      }} else if (code.startsWith('ha')) {{
        document.getElementById('chip-' + code).classList.add('active-warn');
        if (code === 'ha4') {{
          activeScenarioName = 'Hipótese A: Áreas verdes até NDVI 0,20';
          CELLS.forEach(c => {{ if (c.ndvi0 >= 0.35) c.ndvi = 0.20; }});
          for (let i = 0; i < TOTAL_G; i++) {{ if (VALID_MASK[i] && ndvi0G[i] >= 0.35) ndviCurG[i] = 0.20; }}
        }} else {{
          const d = code === 'ha1' ? -0.05 : (code === 'ha2' ? -0.10 : -0.20);
          activeScenarioName = `Hipótese A: ${{d.toFixed(2).replace('.', ',')}} NDVI nas áreas verdes`;
          CELLS.forEach(c => {{ if (c.ndvi0 >= 0.35) c.ndvi = applyNdviChangeWithPhysicalBounds(c.ndvi0, d); }});
          for (let i = 0; i < TOTAL_G; i++) {{
            if (VALID_MASK[i] && ndvi0G[i] >= 0.35) ndviCurG[i] = applyNdviChangeWithPhysicalBounds(ndvi0G[i], d);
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
        if (c.bIdx === bIdx) c.ndvi = applyNdviChangeWithPhysicalBounds(c.ndvi, delta);
      }});
      for (let i = 0; i < TOTAL_G; i++) {{
        if (VALID_MASK[i] && BAIRRO_IDX_GRID[i] === bIdx) {{
          ndviCurG[i] = applyNdviChangeWithPhysicalBounds(ndviCurG[i], delta);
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

    function applyBrushStroke(latlng) {{
      if (brushMode === 'off') return;
      clearScenarioChips();
      activeScenarioName = 'Pincel: alterações livres no mapa';

      const step = brushMode === 'plant' ? 0.08 : -0.08;
      const radiusM = parseFloat(document.getElementById('slider-brush-r').value);
      const mPerLon = 111320.0 * Math.cos(-25.4284 * Math.PI / 180.0);
      const mPerLat = 110780.0;

      CELLS.forEach(c => {{
        const dist = Math.hypot((c.lon - latlng.lng) * mPerLon, (c.lat - latlng.lat) * mPerLat);
        if (dist <= radiusM) {{
          const w = Math.exp(-0.5 * Math.pow(dist / (radiusM * 0.55), 2));
          c.ndvi = applyNdviChangeWithPhysicalBounds(c.ndvi, step * w);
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
            ndviCurG[idx] = applyNdviChangeWithPhysicalBounds(ndviCurG[idx], step * w);
          }}
        }}
      }}
      recomputeTemperaturesFromNDVI();
    }}

    function calcFractionalVegCover(ndviVal) {{
      const u = Math.max(0.0, Math.min(1.0, (ndviVal - 0.06) / (0.85 - 0.06)));
      return u * u;
    }}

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

      const canopyEqHa = sumDeltaFvHa;
      const elCan = document.getElementById('res-canopy-ha');
      elCan.textContent = fmtSigned(canopyEqHa, 1) + ' ha';
      elCan.className = Math.abs(canopyEqHa) < 0.05 ? 'delta-zero' : (canopyEqHa > 0 ? 'delta-cool' : 'delta-hot');
    }}

    let paintingMap = false;
    const hoverCard = document.getElementById('map-hover-card');

    map.on('mousemove', (e) => {{
      brushCircle.setLatLng(e.latlng);
      if (paintingMap && brushMode !== 'off') {{
        applyBrushStroke(e.latlng);
      }}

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
      hoverCard.style.left = Math.min(size.x - 230, pt.x + 18) + 'px';
      hoverCard.style.top = Math.min(size.y - 140, Math.max(10, pt.y + 12)) + 'px';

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
    window.addEventListener('resize', () => {{ map.invalidateSize(); requestMapRender(); }});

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
      requestMapRender();
    }}

    function toggleSiteTheme() {{
      const cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
      const next = cur === 'light' ? 'dark' : 'light';
      try {{ localStorage.setItem('curitiba_uhi_theme', next); }} catch (e) {{}}
      applySiteTheme(next, true);
    }}

    updateSelectedBairroMeta();
    updateResultKPIs();
    let savedTheme = 'dark';
    try {{ savedTheme = localStorage.getItem('curitiba_uhi_theme') || 'dark'; }} catch (e) {{}}
    applySiteTheme(savedTheme, true);

    // Garantir enquadramento completo do círculo de 3 km na tela inicial
    setTimeout(fitCircleView, 60);
  </script>
</body>
</html>
"""

    out_main = BASE_DIR / "Apresentacao_Ilhas_de_Calor_Curitiba.html"
    out_sim = BASE_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html"
    out_main.write_text(html, encoding="utf-8")
    out_sim.write_text(html, encoding="utf-8")
    (MAPAS_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html").write_text(html, encoding="utf-8")

    bat = '@echo off\ncd /d "%~dp0"\nstart "" "http://localhost:8765/Simulador_Interativo_Arborizacao_Curitiba.html"\npython -m http.server 8765\n'
    (BASE_DIR / "Abrir_Apresentacao_Interativa.bat").write_text(bat, encoding="utf-8")
    print(f"Dashboard enxuto gerado com sucesso em: {out_sim}")


if __name__ == "__main__":
    main()

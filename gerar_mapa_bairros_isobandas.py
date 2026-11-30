"""
Gera:
1. Estatísticas por Bairro de Curitiba (cruzando as 2.870 células de 100x100m com os polígonos oficiais dos bairros).
2. Figura estática de alta resolução (12_mapa_calor_bairros_curitiba.png) exatamente no estilo visual solicitado:
   - Fundo de satélite real com relevo/vegetação (sem API key)
   - Manchas orgânicas suaves em faixas térmicas (Isobandas: Branco -> Amarelo -> Laranja -> Vermelho -> Vinho), SEM QUADRADOS DE GRADE!
   - Linhas divisórias pretas nítidas separando os Bairros de Curitiba + nomes dos bairros.
3. Novo Simulador Interativo Web 100% Autônomo (Simulador_Interativo_Arborizacao_Curitiba.html):
   - Fundo de satélite embutido diretamente em Base64 (ZERO API Key, ZERO erro 403, abre instantaneamente offline!)
   - ZERO quadrados de grade! Renderiza em HTML5 Canvas a superfície científica interpolada (320x320) em Isobandas Orgânicas (idêntico à imagem de referência) ou Coroplético por Bairro!
   - Permite clicar/arrastar nas manchas vermelhas para plantar árvores em tempo real (60 FPS) ou clicar em um bairro para arborizá-lo, além dos cenários To-Be e Hipótese A.
"""

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GRAFICOS_DIR = BASE_DIR / "resultados" / "graficos"
MAPAS_DIR = BASE_DIR / "resultados" / "mapas"
RELATORIO_DIR = BASE_DIR / "relatorio"


def point_in_geom(lon: float, lat: float, geom: dict) -> bool:
    gtype = geom["type"]
    if gtype == "Polygon":
        rings = geom["coordinates"]
        return MplPath(rings[0]).contains_point((lon, lat))
    elif gtype == "MultiPolygon":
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
    print("1. Cruzando 2.870 pontos com os Bairros oficiais de Curitiba...")
    df = pd.read_csv(DATA_DIR / "Ilhas_de_Calor_Curitiba_100m.csv")
    with open(DATA_DIR / "bairros_curitiba_centro.geojson", "r", encoding="utf-8") as f:
        gj_bairros = json.load(f)
    with open(DATA_DIR / "satelite_curitiba_bounds.json", "r", encoding="utf-8") as f:
        sat_bounds = json.load(f)

    bairros_feats = gj_bairros["features"]

    # Associar cada célula ao bairro correspondente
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

    limiar_p90 = float(df["LST"].quantile(0.90))
    df["Critica"] = (df["LST"] >= limiar_p90) & (df["NDVI"] < 0.20)

    # Estatísticas por bairro (apenas bairros com pelo menos 5 hectares dentro do raio de 3 km)
    bairro_stats = []
    bairros_validos_nomes = set()
    for b_nome, grp in df.groupby("bairro"):
        if b_nome == "Outro" or len(grp) < 3:
            continue
        bairros_validos_nomes.add(b_nome)
        bairro_stats.append({
            "Bairro": b_nome,
            "Hectares_Analisados": int(len(grp)),
            "LST_Media_C": round(float(grp["LST"].mean()), 2),
            "LST_Max_C": round(float(grp["LST"].max()), 2),
            "NDVI_Medio": round(float(grp["NDVI"].mean()), 3),
            "NDBI_Medio": round(float(grp["NDBI"].mean()), 3),
            "Hectares_Criticos_P1": int(grp["Critica"].sum()),
            "Pct_Area_Critica": round(float(grp["Critica"].mean() * 100), 1),
        })

    b_df = pd.DataFrame(bairro_stats).sort_values("LST_Media_C", ascending=False)
    b_df.to_csv(RELATORIO_DIR / "estatisticas_por_bairro_curitiba.csv", index=False)
    print("\n--- Ranking dos Bairros na Região Central de Curitiba (Raio 3 km) ---")
    print(b_df.to_string(index=False))

    # Filtrar GeoJSON apenas para os bairros que intersectam ou cercam o círculo de 3 km
    bairros_recorte = [f for f in bairros_feats if f["properties"]["nome"] in bairros_validos_nomes]
    # Adicionar estatísticas nas propriedades de cada bairro
    stats_lookup = {r["Bairro"]: r for r in bairro_stats}
    for f in bairros_recorte:
        st = stats_lookup[f["properties"]["nome"]]
        f["properties"].update(st)

    # =========================================================================
    # 2. CONSTRUÇÃO DO CAMPO CONTÍNUO DE ISOBANDAS (320 x 320 — ZERO GRADE!)
    # =========================================================================
    print("\n2. Interpolando campo escalar suave (320x320) para Isobandas Meteorológicas...")
    cx_lon, cy_lat = -49.2733, -25.4284
    # Bounding box do grid de interpolação cobrindo o círculo de 3 km com folga
    lon_min, lon_max = -49.3065, -49.2401
    lat_min, lat_max = -25.4575, -25.3993
    N_GRID = 320

    grid_lon = np.linspace(lon_min, lon_max, N_GRID)
    grid_lat = np.linspace(lat_max, lat_min, N_GRID)  # Norte -> Sul (linha 0 = topo da imagem)
    gx, gy = np.meshgrid(grid_lon, grid_lat)

    pts_lon = df["longitude"].to_numpy()
    pts_lat = df["latitude"].to_numpy()

    # Converter distância em metros aproximados em Curitiba para máscara exata do círculo de 3000 m
    m_per_deg_lat = 110780.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(cy_lat))
    dist_m = np.hypot((gx - cx_lon) * m_per_deg_lon, (gy - cy_lat) * m_per_deg_lat)
    circle_mask = dist_m <= 3000.0

    # Interpolar LST e NDVI suavemente (sem blocos!)
    lst_cub = griddata((pts_lon, pts_lat), df["LST"].to_numpy(), (gx, gy), method="cubic")
    lst_near = griddata((pts_lon, pts_lat), df["LST"].to_numpy(), (gx, gy), method="nearest")
    lst_grid = gaussian_filter(np.where(np.isnan(lst_cub), lst_near, lst_cub), sigma=2.6)

    ndvi_cub = griddata((pts_lon, pts_lat), df["NDVI"].to_numpy(), (gx, gy), method="cubic")
    ndvi_near = griddata((pts_lon, pts_lat), df["NDVI"].to_numpy(), (gx, gy), method="nearest")
    ndvi_grid = gaussian_filter(np.where(np.isnan(ndvi_cub), ndvi_near, ndvi_cub), sigma=2.6)

    # Mapa de índice de bairro para cada pixel (para permitir "Arborizar Bairro" no simulador!)
    bairro_list = sorted(list(bairros_validos_nomes))
    bairro_idx_grid = np.full((N_GRID, N_GRID), -1, dtype=np.int16)
    for b_idx, b_name in enumerate(bairro_list):
        feat = next(f for f in bairros_recorte if f["properties"]["nome"] == b_name)
        m_b = mask_in_geom(gx, gy, feat["geometry"])
        bairro_idx_grid[m_b & circle_mask] = b_idx

    # Preencher eventuais bordas de polígonos vizinhos dentro do círculo de 3 km pelo bairro mais próximo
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

    # Máscara final: 100% do círculo de 3 km preenchido sem falhas
    valid_mask = circle_mask

    # =========================================================================
    # 3. FIGURA ESTÁTICA IDÊNTICA AO ESTILO DA IMAGEM ENVIADA PELO USUÁRIO
    # =========================================================================
    print("3. Gerando figura estática estilo INMET/Climatempo separada por Bairros...")
    sat_img = Image.open(DATA_DIR / "satelite_curitiba_z14.jpg").convert("RGB")
    # Realçar levemente o verde/contraste do satélite ao redor, igual à imagem de referência
    sat_enh = ImageEnhance.Color(sat_img).enhance(1.35)
    sat_enh = ImageEnhance.Brightness(sat_enh).enhance(0.92)

    fig, ax = plt.subplots(figsize=(12, 11), facecolor="#0b192c")
    ax.imshow(
        sat_enh,
        extent=[sat_bounds["west"], sat_bounds["east"], sat_bounds["south"], sat_bounds["north"]],
        aspect="auto",
        zorder=1,
    )

    # Isobandas exatas inspiradas na imagem de referência:
    # < 34.8 °C: Branco/Gelo (Áreas Frescas / Parques)
    # 34.8 - 36.0 °C: Amarelo Claro (#ffe047)
    # 36.0 - 37.2 °C: Laranja (#ff9015)
    # 37.2 - 38.3 °C: Vermelho Vivo (#f51414)
    # >= 38.3 °C: Vermelho Escuro / Vinho (#a80038)
    levels = [28.0, 34.8, 36.0, 37.2, 38.3, 46.0]
    colors_iso = ["#ffffff", "#ffdc3b", "#ff8c14", "#f20d0d", "#9e0038"]
    cmap_iso = ListedColormap(colors_iso)
    norm_iso = BoundaryNorm(levels, cmap_iso.N)

    lst_masked = np.where(valid_mask, lst_grid, np.nan)
    # inverter eixo Y para contourf (grid_lat está de Norte p/ Sul)
    ax.contourf(
        gx, gy, lst_masked,
        levels=levels, cmap=cmap_iso, norm=norm_iso, alpha=0.88, zorder=3
    )

    # Desenhar as divisas pretas nítidas dos bairros de Curitiba por cima das manchas!
    for feat in bairros_feats:
        b_nome = feat["properties"]["nome"]
        geom = feat["geometry"]
        polys = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
        is_in_study = b_nome in bairros_validos_nomes
        for ring in polys:
            xs_r = [p[0] for p in ring]
            ys_r = [p[1] for p in ring]
            ax.plot(
                xs_r, ys_r,
                color="#111111" if is_in_study else "#ffffff55",
                linewidth=1.55 if is_in_study else 0.65,
                zorder=5 if is_in_study else 2,
            )

    # Contorno externo do recorte estudado
    theta = np.linspace(0, 2 * np.pi, 300)
    circ_lons = cx_lon + (3000.0 / m_per_deg_lon) * np.cos(theta)
    circ_lats = cy_lat + (3000.0 / m_per_deg_lat) * np.sin(theta)
    ax.plot(circ_lons, circ_lats, color="#000000", linewidth=2.0, zorder=6)

    # Rótulos dos principais bairros dentro do círculo
    for b_nome, grp in df.groupby("bairro"):
        if b_nome == "Outro" or len(grp) < 28:
            continue
        c_lon = float(grp["longitude"].mean())
        c_lat = float(grp["latitude"].mean())
        mean_t = float(grp["LST"].mean())
        ax.text(
            c_lon, c_lat, f"{b_nome}\n({mean_t:.1f}°C)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffffcc", edgecolor="#222222", linewidth=0.6),
            zorder=7,
        )

    ax.set_xlim(-49.314, -49.233)
    ax.set_ylim(-25.463, -25.394)
    ax.set_aspect(1.0 / math.cos(math.radians(cy_lat)))
    ax.set_xticks([])
    ax.set_yticks([])

    legend_patches = [
        mpatches.Patch(facecolor="#ffffff", edgecolor="#222", label="< 34,8 °C — Conforto / Oásis Arborizado"),
        mpatches.Patch(facecolor="#ffdc3b", edgecolor="#222", label="34,8 a 36,0 °C — Calor Moderado"),
        mpatches.Patch(facecolor="#ff8c14", edgecolor="#222", label="36,0 a 37,2 °C — Calor Elevado"),
        mpatches.Patch(facecolor="#f20d0d", edgecolor="#222", label="37,2 a 38,3 °C — Ilha de Calor Intensa"),
        mpatches.Patch(facecolor="#9e0038", edgecolor="#222", label="> 38,3 °C — Emergência Térmica (Prioridade Plantio)"),
    ]
    leg = ax.legend(
        handles=legend_patches,
        title="Faixas de Temperatura Superficial (LST) por Bairro — Curitiba",
        title_fontsize=10,
        fontsize=9,
        loc="lower left",
        frameon=True,
        facecolor="#fffffff2",
        edgecolor="#111111",
    )
    leg.set_zorder(10)
    ax.set_title(
        "Mapa de Ilhas de Calor por Bairro — Região Central de Curitiba (Verão 2025/2026)",
        fontsize=13.5, fontweight="bold", color="white", pad=12
    )

    plt.tight_layout()
    out_fig = GRAFICOS_DIR / "12_mapa_calor_bairros_curitiba.png"
    plt.savefig(out_fig, bbox_inches="tight", facecolor="#0b192c")
    plt.close()

    # =========================================================================
    # 4. CONSTRUIR O NOVO SIMULADOR INTERATIVO 100% OFFLINE E SEM GRADES!
    # =========================================================================
    print("4. Gerando novo Simulador Interativo (Sem API Key, Sem Grades, Separado por Bairros)...")

    # Converter imagem de satélite aprimorada para Base64 JPEG (para embutir no HTML sem depender de rede!)
    buf = io.BytesIO()
    sat_enh.save(buf, format="JPEG", quality=84)
    sat_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # Compactar arrays 320x320 como inteiros escalados para manter o HTML leve e instantâneo
    # lst_int = round(lst * 100), ndvi_int = round(ndvi * 1000)
    lst_int_flat = np.round(lst_grid * 100).astype(int).ravel().tolist()
    ndvi_int_flat = np.round(ndvi_grid * 1000).astype(int).ravel().tolist()
    mask_int_flat = valid_mask.astype(int).ravel().tolist()
    b_idx_flat = bairro_idx_grid.ravel().tolist()

    bairros_geojson_str = json.dumps({"type": "FeatureCollection", "features": bairros_recorte}, ensure_ascii=False)
    bairro_list_json = json.dumps(bairro_list, ensure_ascii=False)

    html_app = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mapa de Calor por Bairro e Simulador de Arborização — Curitiba (UTFPR)</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }}
    body {{ display: flex; height: 100vh; width: 100vw; overflow: hidden; background: #091322; color: #f8fafc; user-select: none; }}
    #sidebar {{
      width: 420px; min-width: 420px; height: 100vh; overflow-y: auto;
      background: #111c2d; border-right: 1px solid #24354f; padding: 16px;
      display: flex; flex-direction: column; gap: 12px; z-index: 20;
    }}
    #viewport {{
      flex: 1; position: relative; height: 100vh; overflow: hidden; background: #08121e;
      display: flex; align-items: center; justify-content: center;
    }}
    #map-stage {{
      position: relative; transform-origin: center center; cursor: crosshair;
      box-shadow: 0 12px 40px rgba(0,0,0,0.6);
    }}
    canvas {{ position: absolute; top: 0; left: 0; }}
    h1 {{ font-size: 1.1rem; font-weight: 700; color: #38bdf8; line-height: 1.25; }}
    .sub {{ font-size: 0.76rem; color: #94a3b8; margin-top: 3px; }}
    .card {{
      background: #0b1320; border: 1px solid #24354f; border-radius: 10px; padding: 12px;
      display: flex; flex-direction: column; gap: 8px;
    }}
    .card-title {{ font-size: 0.8rem; font-weight: 700; color: #cbd5e1; text-transform: uppercase; letter-spacing: 0.5px; }}
    .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }}
    .kpi {{ background: #152238; border: 1px solid #293d5c; border-radius: 8px; padding: 8px 10px; }}
    .kpi-lbl {{ font-size: 0.7rem; color: #94a3b8; }}
    .kpi-val {{ font-size: 1.12rem; font-weight: 700; margin-top: 2px; }}
    .hot {{ color: #ff4d4d; }}
    .cool {{ color: #4ade80; }}
    .info {{ color: #38bdf8; }}
    .btn-row {{ display: flex; gap: 6px; }}
    .btn-col {{ display: flex; flex-direction: column; gap: 5px; }}
    button {{
      flex: 1; padding: 7px 9px; border-radius: 7px; border: 1px solid #334a6b;
      background: #1e2f4a; color: #f1f5f9; font-size: 0.78rem; font-weight: 600;
      cursor: pointer; transition: all 0.14s; text-align: center;
    }}
    button:hover {{ background: #2b4266; }}
    button.active-green {{ background: #15803d; border-color: #4ade80; color: #fff; }}
    button.active-red {{ background: #b91c1c; border-color: #f87171; color: #fff; }}
    button.active-mode {{ background: #0284c7; border-color: #7dd3fc; color: #fff; }}
    button.tobe {{ background: #065f46; border-color: #10b981; text-align: left; }}
    button.tobe:hover {{ background: #047857; }}
    button.hipa {{ background: #7f1d1d; border-color: #ef4444; text-align: left; }}
    button.hipa:hover {{ background: #991b1b; }}
    label {{ font-size: 0.78rem; color: #cbd5e1; display: flex; justify-content: space-between; }}
    input[type="range"] {{ width: 100%; accent-color: #22c55e; cursor: pointer; }}
    select {{
      width: 100%; padding: 7px; border-radius: 6px; background: #152238; color: #f8fafc;
      border: 1px solid #334a6b; font-size: 0.8rem;
    }}
    .legend-row {{ display: flex; align-items: center; gap: 8px; font-size: 0.76rem; color: #e2e8f0; }}
    .swatch {{ width: 18px; height: 13px; border-radius: 3px; border: 1px solid #111; flex-shrink: 0; }}
    #tooltip {{
      position: fixed; pointer-events: none; display: none; z-index: 100;
      background: rgba(11, 19, 32, 0.94); border: 1px solid #38bdf8; border-radius: 8px;
      padding: 8px 11px; font-size: 0.78rem; color: #f8fafc; box-shadow: 0 4px 16px rgba(0,0,0,0.5);
      line-height: 1.4;
    }}
    .bairro-table {{ width: 100%; border-collapse: collapse; font-size: 0.74rem; }}
    .bairro-table th {{ text-align: left; color: #94a3b8; padding: 4px 5px; border-bottom: 1px solid #24354f; }}
    .bairro-table td {{ padding: 4px 5px; border-bottom: 1px solid #19273c; cursor: pointer; }}
    .bairro-table tr:hover td {{ background: #1e2f4a; }}
    .zoom-controls {{
      position: absolute; top: 16px; right: 16px; z-index: 15; display: flex; flex-direction: column; gap: 6px;
    }}
    .zoom-controls button {{ width: 38px; height: 38px; font-size: 1.1rem; padding: 0; background: rgba(17,28,45,0.9); }}
    .map-badge {{
      position: absolute; top: 16px; left: 16px; z-index: 15;
      background: rgba(11, 19, 32, 0.88); border: 1px solid #334a6b; border-radius: 8px;
      padding: 8px 12px; font-size: 0.8rem; color: #e2e8f0; pointer-events: none;
    }}
  </style>
</head>
<body>
  <div id="sidebar">
    <div>
      <h1>Mapa de Ilhas de Calor por Bairro — Curitiba</h1>
      <div class="sub">100% Offline (Sem API Key • Sem Grades • 22 Bairros Centrais)</div>
    </div>

    <div class="card">
      <div class="card-title">1. Estilo do Mapa de Calor</div>
      <div class="btn-row">
        <button id="mode-isobands" class="active-mode" onclick="setRenderMode('isobands')">🗺️ Manchas Orgânicas + Bairros</button>
        <button id="mode-choropleth" onclick="setRenderMode('choropleth')">🏘️ Média por Bairro</button>
      </div>
      <label>
        <span>Opacidade das Manchas de Calor:</span>
        <b id="lbl-opacity">86%</b>
      </label>
      <input type="range" id="slider-opacity" min="35" max="98" step="1" value="86" oninput="drawThermalCanvas()" />
    </div>

    <div class="card">
      <div class="card-title">2. Simulador Interativo de Árvores</div>
      <div class="btn-row">
        <button id="btn-plant" class="active-green" onclick="setTool('plant')">🌳 Pincel: Plantar (+NDVI)</button>
        <button id="btn-cut" onclick="setTool('cut')">🪓 Pincel: Cortar (-NDVI)</button>
      </div>
      <label>
        <span>Intensidade do Pincel (ΔNDVI):</span>
        <b id="lbl-ndvi">+0,12</b>
      </label>
      <input type="range" id="slider-ndvi" min="0.03" max="0.25" step="0.01" value="0.12" oninput="updateBrushUI()" />
      <label>
        <span>Raio de Ação no Mapa:</span>
        <b id="lbl-radius">300 m</b>
      </label>
      <input type="range" id="slider-radius" min="120" max="750" step="30" value="300" oninput="updateBrushUI()" />

      <div style="border-top: 1px solid #24354f; padding-top: 7px; margin-top: 2px;">
        <label style="margin-bottom: 4px;"><span>Ou aplicar direto em um Bairro inteiro:</span></label>
        <div class="btn-row">
          <select id="sel-bairro"></select>
          <button style="flex:0.65; background:#15803d; border-color:#4ade80;" onclick="applyToSelectedBairro(0.15)">🌳 +0,15 NDVI</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">3. Indicadores em Tempo Real</div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-lbl">Área em Emergência (&gt; 38,3 °C)</div>
          <div class="kpi-val hot" id="kpi-hot-area">-- ha</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">Redução nas Zonas Quentes</div>
          <div class="kpi-val cool" id="kpi-delta-hot">0,00 °C</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">LST Média Regional (Raio 3 km)</div>
          <div class="kpi-val info" id="kpi-mean-lst">36,14 °C</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">Oásis Frescos (&lt; 34,8 °C)</div>
          <div class="kpi-val cool" id="kpi-cool-area">-- ha</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">4. Cenários do Projeto (CDIO)</div>
      <div class="btn-col">
        <button onclick="runPreset('asis')" style="background:#1e3a8a; border-color:#60a5fa;">🔄 As-Is: Situação Observada Atual (Resetar)</button>
        <button class="tobe" onclick="runPreset('tobe1')">🌱 To-Be 1: +0,05 NDVI nas Zonas Vermelhas (-0,27 °C)</button>
        <button class="tobe" onclick="runPreset('tobe2')">🌿 To-Be 2: +0,10 NDVI nas Zonas Vermelhas (-0,54 °C)</button>
        <button class="tobe" onclick="runPreset('tobe3')">🌳 To-Be 3: +0,20 NDVI nas Zonas Vermelhas (-1,08 °C)</button>
        <button class="hipa" onclick="runPreset('hipa2')">⚠️ Hipótese A2: -0,10 NDVI nas Áreas Verdes (+0,54 °C)</button>
        <button class="hipa" onclick="runPreset('hipa3')">🔥 Hipótese A3: -0,20 NDVI nas Áreas Verdes (+1,08 °C)</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Legenda das Faixas de Temperatura (LST)</div>
      <div class="legend-row"><span class="swatch" style="background:#ffffff;"></span><span>&lt; 34,8 °C — Conforto / Oásis Arborizado</span></div>
      <div class="legend-row"><span class="swatch" style="background:#ffdc3b;"></span><span>34,8 a 36,0 °C — Calor Moderado</span></div>
      <div class="legend-row"><span class="swatch" style="background:#ff8c14;"></span><span>36,0 a 37,2 °C — Calor Elevado</span></div>
      <div class="legend-row"><span class="swatch" style="background:#f20d0d;"></span><span>37,2 a 38,3 °C — Ilha de Calor Intensa</span></div>
      <div class="legend-row"><span class="swatch" style="background:#9e0038;"></span><span>&gt; 38,3 °C — Emergência Térmica (Plantar!)</span></div>
    </div>

    <div class="card">
      <div class="card-title">Ranking de Temperatura por Bairro (Clique p/ Plantar)</div>
      <table class="bairro-table">
        <thead><tr><th>Bairro</th><th>LST Atual</th><th>ΔLST</th></tr></thead>
        <tbody id="bairro-tbody"></tbody>
      </table>
    </div>
  </div>

  <div id="viewport">
    <div class="map-badge" id="map-badge">
      🖱️ <b>Clique ou arraste</b> sobre as manchas vermelhas para plantar árvores! (Use a roda do mouse para Zoom)
    </div>
    <div class="zoom-controls">
      <button onclick="changeZoom(1.22)" title="Aumentar Zoom">+</button>
      <button onclick="changeZoom(1/1.22)" title="Reduzir Zoom">−</button>
      <button onclick="resetView()" title="Centralizar Mapa">⟲</button>
    </div>
    <div id="map-stage">
      <canvas id="cv-base"></canvas>
      <canvas id="cv-heat"></canvas>
      <canvas id="cv-borders"></canvas>
      <canvas id="cv-ui"></canvas>
    </div>
  </div>

  <div id="tooltip"></div>

  <script>
    const SAT_B64 = "{sat_b64}";
    const SAT_BOUNDS = {json.dumps(sat_bounds)};
    const GRID_BOUNDS = {{ west: {lon_min}, east: {lon_max}, south: {lat_min}, north: {lat_max}, n: {N_GRID} }};
    const BAIRROS_GEOJSON = {bairros_geojson_str};
    const BAIRRO_NAMES = {bairro_list_json};

    const LST0_INT = {json.dumps(lst_int_flat)};
    const NDVI0_INT = {json.dumps(ndvi_int_flat)};
    const VALID_MASK = {json.dumps(mask_int_flat)};
    const BAIRRO_IDX = {json.dumps(b_idx_flat)};

    const SLOPE_OLS = -5.3730;
    const N = GRID_BOUNDS.n;
    const TOTAL_PIX = N * N;

    // Estado atual em float32
    const lst0 = new Float32Array(TOTAL_PIX);
    const ndvi0 = new Float32Array(TOTAL_PIX);
    const lstCur = new Float32Array(TOTAL_PIX);
    const ndviCur = new Float32Array(TOTAL_PIX);

    for (let i = 0; i < TOTAL_PIX; i++) {{
      lst0[i] = LST0_INT[i] / 100.0;
      ndvi0[i] = NDVI0_INT[i] / 1000.0;
      lstCur[i] = lst0[i];
      ndviCur[i] = ndvi0[i];
    }}

    // Viewport geográfico focado no círculo de 3 km + entorno de satélite
    const VIEW_BOUNDS = {{ west: -49.314, east: -49.233, south: -25.463, north: -25.394 }};
    const STAGE_W = 920;
    const STAGE_H = 870;

    const stage = document.getElementById('map-stage');
    stage.style.width = STAGE_W + 'px';
    stage.style.height = STAGE_H + 'px';

    const canvases = ['cv-base', 'cv-heat', 'cv-borders', 'cv-ui'].map(id => {{
      const c = document.getElementById(id);
      c.width = STAGE_W;
      c.height = STAGE_H;
      return c;
    }});
    const [cvBase, cvHeat, cvBorders, cvUI] = canvases;

    // Offscreen 320x320 canvas para renderizar as Isobandas de forma nítida e super rápida
    const offCanvas = document.createElement('canvas');
    offCanvas.width = N;
    offCanvas.height = N;
    const offCtx = offCanvas.getContext('2d');
    const offImgData = offCtx.createImageData(N, N);

    let renderMode = 'isobands';
    let toolMode = 'plant';
    let zoomLevel = 1.0;
    let panX = 0, panY = 0;
    let isPainting = false;
    let isPanning = false;
    let panStart = {{ x: 0, y: 0 }};

    // Popular seletor de bairros
    const selBairro = document.getElementById('sel-bairro');
    BAIRRO_NAMES.forEach((b, idx) => {{
      const opt = document.createElement('option');
      opt.value = idx;
      opt.textContent = b;
      if (b === 'Rebouças') opt.selected = true;
      selBairro.appendChild(opt);
    }});

    function lonToX(lon) {{
      return ((lon - VIEW_BOUNDS.west) / (VIEW_BOUNDS.east - VIEW_BOUNDS.west)) * STAGE_W;
    }}
    function latToY(lat) {{
      return ((VIEW_BOUNDS.north - lat) / (VIEW_BOUNDS.north - VIEW_BOUNDS.south)) * STAGE_H;
    }}
    function xToLon(x) {{
      return VIEW_BOUNDS.west + (x / STAGE_W) * (VIEW_BOUNDS.east - VIEW_BOUNDS.west);
    }}
    function yToLat(y) {{
      return VIEW_BOUNDS.north - (y / STAGE_H) * (VIEW_BOUNDS.north - VIEW_BOUNDS.south);
    }}

    function tempToIsobandRGB(t) {{
      if (t < 34.8) return [255, 255, 255];      // Branco (Conforto / Parques)
      if (t < 36.0) return [255, 220, 59];       // Amarelo
      if (t < 37.2) return [255, 140, 20];       // Laranja
      if (t < 38.3) return [242, 13, 13];        // Vermelho Vivo
      return [158, 0, 56];                       // Vermelho Escuro / Vinho
    }}

    // Desenhar satélite embutido (zero rede!)
    const satImage = new Image();
    satImage.onload = () => {{
      const ctx = cvBase.getContext('2d');
      const sx0 = lonToX(SAT_BOUNDS.west);
      const sy0 = latToY(SAT_BOUNDS.north);
      const sx1 = lonToX(SAT_BOUNDS.east);
      const sy1 = latToY(SAT_BOUNDS.south);
      ctx.drawImage(satImage, sx0, sy0, sx1 - sx0, sy1 - sy0);
      drawBordersAndLabels();
      drawThermalCanvas();
    }};
    satImage.src = SAT_B64;

    function computeBairroMeans() {{
      const sums = new Float64Array(BAIRRO_NAMES.length);
      const sums0 = new Float64Array(BAIRRO_NAMES.length);
      const counts = new Int32Array(BAIRRO_NAMES.length);
      for (let i = 0; i < TOTAL_PIX; i++) {{
        if (!VALID_MASK[i]) continue;
        const b = BAIRRO_IDX[i];
        if (b >= 0) {{
          sums[b] += lstCur[i];
          sums0[b] += lst0[i];
          counts[b]++;
        }}
      }}
      return BAIRRO_NAMES.map((name, idx) => ({{
        idx,
        name,
        mean: counts[idx] > 0 ? sums[idx] / counts[idx] : 36.0,
        mean0: counts[idx] > 0 ? sums0[idx] / counts[idx] : 36.0,
        pixels: counts[idx]
      }}));
    }}

    function drawThermalCanvas() {{
      const opacity = parseInt(document.getElementById('slider-opacity').value) / 100.0;
      document.getElementById('lbl-opacity').textContent = Math.round(opacity * 100) + '%';
      const alphaByte = Math.round(opacity * 255);

      const bStats = computeBairroMeans();
      const bMeanLookup = new Float32Array(BAIRRO_NAMES.length);
      bStats.forEach(bs => {{ bMeanLookup[bs.idx] = bs.mean; }});

      const data = offImgData.data;
      for (let i = 0; i < TOTAL_PIX; i++) {{
        const p4 = i * 4;
        if (!VALID_MASK[i]) {{
          data[p4 + 3] = 0;
          continue;
        }}
        const t = (renderMode === 'choropleth') ? bMeanLookup[BAIRRO_IDX[i]] : lstCur[i];
        const [r, g, b] = tempToIsobandRGB(t);
        data[p4] = r;
        data[p4 + 1] = g;
        data[p4 + 2] = b;
        data[p4 + 3] = alphaByte;
      }}
      offCtx.putImageData(offImgData, 0, 0);

      const ctx = cvHeat.getContext('2d');
      ctx.clearRect(0, 0, STAGE_W, STAGE_H);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      const gx0 = lonToX(GRID_BOUNDS.west);
      const gy0 = latToY(GRID_BOUNDS.north);
      const gx1 = lonToX(GRID_BOUNDS.east);
      const gy1 = latToY(GRID_BOUNDS.south);
      ctx.drawImage(offCanvas, gx0, gy0, gx1 - gx0, gy1 - gy0);

      updateMetricsAndTable(bStats);
      drawBordersAndLabels(bStats);
    }}

    function drawBordersAndLabels(bStats) {{
      const ctx = cvBorders.getContext('2d');
      ctx.clearRect(0, 0, STAGE_W, STAGE_H);

      // Divisas pretas nítidas dos bairros (exatamente como os estados na foto de referência)
      ctx.lineJoin = 'round';
      BAIRROS_GEOJSON.features.forEach(feat => {{
        const geom = feat.geometry;
        const polys = geom.type === 'Polygon' ? [geom.coordinates[0]] : geom.coordinates.map(p => p[0]);
        ctx.strokeStyle = '#111111';
        ctx.lineWidth = 1.8;
        polys.forEach(ring => {{
          ctx.beginPath();
          ring.forEach((pt, idx) => {{
            const x = lonToX(pt[0]);
            const y = latToY(pt[1]);
            if (idx === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }});
          ctx.closePath();
          ctx.stroke();
        }});
      }});

      // Círculo externo de 3 km
      ctx.beginPath();
      const cx = lonToX(-49.2733);
      const cy = latToY(-25.4284);
      const rx = lonToX(-49.2733 + 3000.0 / (111320 * Math.cos(-25.4284 * Math.PI / 180))) - cx;
      const ry = latToY(-25.4284 - 3000.0 / 110780.0) - cy;
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 2.5;
      ctx.stroke();

      // Rótulos dos bairros principais
      if (!bStats) return;
      ctx.font = 'bold 11px Segoe UI, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      // Calcular centroide dos pixels válidos de cada bairro para posicionar o texto perfeitamente dentro do círculo
      const sumX = new Float64Array(BAIRRO_NAMES.length);
      const sumY = new Float64Array(BAIRRO_NAMES.length);
      const cnt = new Int32Array(BAIRRO_NAMES.length);
      for (let row = 0; row < N; row++) {{
        const lat = GRID_BOUNDS.north - (row / (N - 1)) * (GRID_BOUNDS.north - GRID_BOUNDS.south);
        const py = latToY(lat);
        for (let col = 0; col < N; col++) {{
          const idx = row * N + col;
          if (!VALID_MASK[idx]) continue;
          const b = BAIRRO_IDX[idx];
          if (b >= 0) {{
            const lon = GRID_BOUNDS.west + (col / (N - 1)) * (GRID_BOUNDS.east - GRID_BOUNDS.west);
            sumX[b] += lonToX(lon);
            sumY[b] += py;
            cnt[b]++;
          }}
        }}
      }}

      bStats.forEach(bs => {{
        if (cnt[bs.idx] < 650) return; // Evitar poluir bairros muito pequenos na borda
        const bx = sumX[bs.idx] / cnt[bs.idx];
        const by = sumY[bs.idx] / cnt[bs.idx];
        const label = bs.name;
        const tempStr = bs.mean.toFixed(1).replace('.', ',') + '°C';
        const w = Math.max(ctx.measureText(label).width, ctx.measureText(tempStr).width) + 10;

        ctx.fillStyle = 'rgba(255, 255, 255, 0.84)';
        ctx.strokeStyle = '#1e293b';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx - w / 2, by - 13, w, 26, 5);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#0f172a';
        ctx.fillText(label, bx, by - 5);
        ctx.font = 'bold 10px Segoe UI, sans-serif';
        ctx.fillStyle = bs.mean >= 37.2 ? '#b91c1c' : '#15803d';
        ctx.fillText(tempStr, bx, by + 6);
        ctx.font = 'bold 11px Segoe UI, sans-serif';
      }});
    }}

    function updateMetricsAndTable(bStats) {{
      // Área por pixel válido no grid 320x320 (~2792 ha total dividido pelo total de pixels válidos)
      let validCount = 0, hotCount = 0, coolCount = 0;
      let sumAll = 0, sumInitHot = 0, sumInitHot0 = 0, initHotCount = 0;

      for (let i = 0; i < TOTAL_PIX; i++) {{
        if (!VALID_MASK[i]) continue;
        validCount++;
        sumAll += lstCur[i];
        if (lstCur[i] >= 38.3) hotCount++;
        if (lstCur[i] < 34.8) coolCount++;
        if (lst0[i] >= 38.3) {{
          sumInitHot += lstCur[i];
          sumInitHot0 += lst0[i];
          initHotCount++;
        }}
      }}

      const haPerPix = 2791.7 / validCount;
      const hotHa = Math.round(hotCount * haPerPix);
      const coolHa = Math.round(coolCount * haPerPix);
      const meanAll = sumAll / validCount;
      const deltaHot = initHotCount > 0 ? (sumInitHot - sumInitHot0) / initHotCount : 0;

      document.getElementById('kpi-hot-area').textContent = hotHa + ' ha';
      document.getElementById('kpi-delta-hot').textContent = (deltaHot >= 0 ? '+' : '') + deltaHot.toFixed(2).replace('.', ',') + ' °C';
      document.getElementById('kpi-delta-hot').className = 'kpi-val ' + (deltaHot <= 0 ? 'cool' : 'hot');
      document.getElementById('kpi-mean-lst').textContent = meanAll.toFixed(2).replace('.', ',') + ' °C';
      document.getElementById('kpi-cool-area').textContent = coolHa + ' ha';

      // Tabela de ranking dos bairros
      const sorted = [...bStats].filter(b => b.pixels >= 120).sort((a, b) => b.mean - a.mean);
      const tbody = document.getElementById('bairro-tbody');
      tbody.innerHTML = '';
      sorted.slice(0, 12).forEach(b => {{
        const tr = document.createElement('tr');
        const d = b.mean - b.mean0;
        const dColor = d < -0.02 ? '#4ade80' : (d > 0.02 ? '#f87171' : '#94a3b8');
        tr.innerHTML = `
          <td><b>${{b.name}}</b></td>
          <td style="color:${{b.mean >= 37.2 ? '#ff6b6b' : '#e2e8f0'}}; font-weight:700;">${{b.mean.toFixed(2).replace('.', ',')}} °C</td>
          <td style="color:${{dColor}}; font-weight:700;">${{d >= 0 ? '+' : ''}}${{d.toFixed(2).replace('.', ',')}} °C</td>
        `;
        tr.title = 'Clique para plantar árvores (+0,15 NDVI) em todo o bairro ' + b.name;
        tr.onclick = () => {{
          selBairro.value = b.idx;
          applyToSelectedBairro(0.15);
        }};
        tbody.appendChild(tr);
      }});
    }}

    function applyBrushAtCanvasXY(cx, cy) {{
      const lonClick = xToLon(cx);
      const latClick = yToLat(cy);
      const delta = parseFloat(document.getElementById('slider-ndvi').value) * (toolMode === 'plant' ? 1 : -1);
      const radiusM = parseFloat(document.getElementById('slider-radius').value);

      const mPerLon = 111320.0 * Math.cos(-25.4284 * Math.PI / 180.0);
      const mPerLat = 110780.0;

      let changed = false;
      for (let r = 0; r < N; r++) {{
        const lat = GRID_BOUNDS.north - (r / (N - 1)) * (GRID_BOUNDS.north - GRID_BOUNDS.south);
        const dy = (lat - latClick) * mPerLat;
        if (Math.abs(dy) > radiusM) continue;

        for (let c = 0; c < N; c++) {{
          const idx = r * N + c;
          if (!VALID_MASK[idx]) continue;
          const lon = GRID_BOUNDS.west + (c / (N - 1)) * (GRID_BOUNDS.east - GRID_BOUNDS.west);
          const dx = (lon - lonClick) * mPerLon;
          const dist = Math.hypot(dx, dy);
          if (dist <= radiusM) {{
            // Perfil Gaussiano suave para manter as manchas 100% orgânicas (sem quadrados!)
            const weight = Math.exp(-0.5 * Math.pow(dist / (radiusM * 0.55), 2));
            const nextNdvi = Math.max(0.05, Math.min(0.85, ndviCur[idx] + delta * weight));
            ndviCur[idx] = nextNdvi;
            lstCur[idx] = lst0[idx] + SLOPE_OLS * (nextNdvi - ndvi0[idx]);
            changed = true;
          }}
        }}
      }}
      if (changed) drawThermalCanvas();
    }}

    function applyToSelectedBairro(deltaNdvi) {{
      const targetIdx = parseInt(selBairro.value);
      for (let i = 0; i < TOTAL_PIX; i++) {{
        if (VALID_MASK[i] && BAIRRO_IDX[i] === targetIdx) {{
          ndviCur[i] = Math.max(0.05, Math.min(0.85, ndviCur[i] + deltaNdvi));
          lstCur[i] = lst0[i] + SLOPE_OLS * (ndviCur[i] - ndvi0[i]);
        }}
      }}
      drawThermalCanvas();
    }}

    function runPreset(code) {{
      for (let i = 0; i < TOTAL_PIX; i++) {{
        if (!VALID_MASK[i]) continue;
        let nd = ndvi0[i];
        // Zonas vermelhas críticas (LST >= 38.24 ou NDVI < 0.22 e LST >= 37.5)
        const isHotZone = (lst0[i] >= 38.24 && ndvi0[i] < 0.22) || lst0[i] >= 38.5;
        if (code === 'tobe1' && isHotZone) nd = Math.min(0.85, ndvi0[i] + 0.05);
        else if (code === 'tobe2' && isHotZone) nd = Math.min(0.85, ndvi0[i] + 0.10);
        else if (code === 'tobe3' && isHotZone) nd = Math.min(0.85, ndvi0[i] + 0.20);
        else if (code === 'hipa2' && ndvi0[i] >= 0.35) nd = Math.max(0.05, ndvi0[i] - 0.10);
        else if (code === 'hipa3' && ndvi0[i] >= 0.35) nd = Math.max(0.05, ndvi0[i] - 0.20);

        ndviCur[i] = nd;
        lstCur[i] = lst0[i] + SLOPE_OLS * (nd - ndvi0[i]);
      }}
      drawThermalCanvas();
    }}

    function setRenderMode(m) {{
      renderMode = m;
      document.getElementById('mode-isobands').className = m === 'isobands' ? 'active-mode' : '';
      document.getElementById('mode-choropleth').className = m === 'choropleth' ? 'active-mode' : '';
      drawThermalCanvas();
    }}

    function setTool(t) {{
      toolMode = t;
      document.getElementById('btn-plant').className = t === 'plant' ? 'active-green' : '';
      document.getElementById('btn-cut').className = t === 'cut' ? 'active-red' : '';
      updateBrushUI();
    }}

    function updateBrushUI() {{
      const d = parseFloat(document.getElementById('slider-ndvi').value);
      const r = parseInt(document.getElementById('slider-radius').value);
      document.getElementById('lbl-ndvi').textContent = (toolMode === 'plant' ? '+' : '-') + d.toFixed(2).replace('.', ',');
      document.getElementById('lbl-radius').textContent = r + ' m';
    }}

    function getStageCoords(e) {{
      const rect = cvUI.getBoundingClientRect();
      return {{
        x: (e.clientX - rect.left) / zoomLevel,
        y: (e.clientY - rect.top) / zoomLevel
      }};
    }}

    cvUI.addEventListener('mousemove', (e) => {{
      const {{ x, y }} = getStageCoords(e);
      const ctx = cvUI.getContext('2d');
      ctx.clearRect(0, 0, STAGE_W, STAGE_H);

      // Desenhar círculo do pincel
      const radiusM = parseFloat(document.getElementById('slider-radius').value);
      const rPx = lonToX(-49.2733 + radiusM / (111320 * Math.cos(-25.4284 * Math.PI / 180))) - lonToX(-49.2733);
      ctx.beginPath();
      ctx.arc(x, y, rPx, 0, Math.PI * 2);
      ctx.strokeStyle = toolMode === 'plant' ? '#22c55e' : '#ef4444';
      ctx.fillStyle = toolMode === 'plant' ? 'rgba(34,197,94,0.18)' : 'rgba(239,68,68,0.18)';
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();

      // Tooltip com Bairro e LST exata
      const lon = xToLon(x);
      const lat = yToLat(y);
      const col = Math.round(((lon - GRID_BOUNDS.west) / (GRID_BOUNDS.east - GRID_BOUNDS.west)) * (N - 1));
      const row = Math.round(((GRID_BOUNDS.north - lat) / (GRID_BOUNDS.north - GRID_BOUNDS.south)) * (N - 1));
      const tt = document.getElementById('tooltip');

      if (col >= 0 && col < N && row >= 0 && row < N) {{
        const idx = row * N + col;
        if (VALID_MASK[idx]) {{
          const bName = BAIRRO_NAMES[BAIRRO_IDX[idx]] || 'Curitiba';
          const tCur = lstCur[idx];
          const tOrig = lst0[idx];
          const dt = tCur - tOrig;
          tt.style.display = 'block';
          tt.style.left = (e.clientX + 16) + 'px';
          tt.style.top = (e.clientY + 14) + 'px';
          tt.innerHTML = `
            <b>🏘️ Bairro: ${{bName}}</b><br>
            🌡️ LST Atual: <b>${{tCur.toFixed(2).replace('.', ',')}} °C</b>
            ${{Math.abs(dt) > 0.01 ? `(${{dt > 0 ? '+' : ''}}${{dt.toFixed(2).replace('.', ',')}} °C)` : ''}}<br>
            🌿 NDVI: <b>${{ndviCur[idx].toFixed(3).replace('.', ',')}}</b>
          `;
        }} else {{
          tt.style.display = 'none';
        }}
      }} else {{
        tt.style.display = 'none';
      }}

      if (isPainting) {{
        applyBrushAtCanvasXY(x, y);
      }} else if (isPanning) {{
        panX += (e.clientX - panStart.x);
        panY += (e.clientY - panStart.y);
        panStart = {{ x: e.clientX, y: e.clientY }};
        applyTransform();
      }}
    }});

    cvUI.addEventListener('mouseleave', () => {{
      document.getElementById('tooltip').style.display = 'none';
      cvUI.getContext('2d').clearRect(0, 0, STAGE_W, STAGE_H);
      isPainting = false;
      isPanning = false;
    }});

    cvUI.addEventListener('mousedown', (e) => {{
      if (e.button === 2 || e.ctrlKey) {{
        isPanning = true;
        panStart = {{ x: e.clientX, y: e.clientY }};
      }} else if (e.button === 0) {{
        isPainting = true;
        const {{ x, y }} = getStageCoords(e);
        applyBrushAtCanvasXY(x, y);
      }}
    }});
    window.addEventListener('mouseup', () => {{ isPainting = false; isPanning = false; }});
    cvUI.addEventListener('contextmenu', e => e.preventDefault());

    document.getElementById('viewport').addEventListener('wheel', (e) => {{
      e.preventDefault();
      changeZoom(e.deltaY < 0 ? 1.14 : 1 / 1.14);
    }}, {{ passive: false }});

    function changeZoom(factor) {{
      zoomLevel = Math.max(0.75, Math.min(3.5, zoomLevel * factor));
      applyTransform();
    }}
    function resetView() {{
      zoomLevel = 1.0; panX = 0; panY = 0;
      applyTransform();
    }}
    function applyTransform() {{
      stage.style.transform = `translate(${{panX}}px, ${{panY}}px) scale(${{zoomLevel}})`;
    }}
  </script>
</body>
</html>
"""

    (BASE_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html").write_text(html_app, encoding="utf-8")
    (MAPAS_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html").write_text(html_app, encoding="utf-8")
    print("Simulador estilo INMET por Bairros salvo com sucesso!")


if __name__ == "__main__":
    main()

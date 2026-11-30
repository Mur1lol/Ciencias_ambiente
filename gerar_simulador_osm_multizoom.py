"""
Gera o Simulador Interativo Multizoom com OpenStreetMap Real + Satélite HD + Isobandas Suaves Vetoriais:
- Zoom infinito nítido (até o nível de rua, quadra, prédio e praça — Zoom 19/20!) usando Leaflet + OpenStreetMap.
- Renderizador customizado HTML5 Canvas acoplado ao Leaflet que faz interpolação bilinear do campo escalar de temperatura
  diretamente na resolução da tela a cada nível de zoom: as bordas das manchas de calor (Branco / Amarelo / Laranja / Vermelho / Vinho)
  ficam 100% curvas, suaves e nítidas mesmo dando zoom máximo em uma única rua — ZERO quadrados e ZERO perda de qualidade!
- Divisas dos 22 Bairros Centrais de Curitiba em SVG vetorial nítido em qualquer zoom.
- Proteção automática contra erro 403: usa tile.openstreetmap.org quando aberto via localhost (http://localhost:8765)
  e faz fallback automático para CARTO Voyager Retina (@2x, base OpenStreetMap sem bloqueio file://) se aberto via file://.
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
MAPAS_DIR = BASE_DIR / "resultados" / "mapas"


def point_in_geom(lon: float, lat: float, geom: dict) -> bool:
    gtype = geom["type"]
    if gtype == "Polygon":
        return MplPath(geom["coordinates"][0]).contains_point((lon, lat))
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
    df = pd.read_csv(DATA_DIR / "Ilhas_de_Calor_Curitiba_100m.csv")
    with open(DATA_DIR / "bairros_curitiba_centro.geojson", "r", encoding="utf-8") as f:
        gj_bairros = json.load(f)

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

    bairros_validos_nomes = set()
    for b_nome, grp in df.groupby("bairro"):
        if b_nome != "Outro" and len(grp) >= 3:
            bairros_validos_nomes.add(b_nome)

    bairros_recorte = [f for f in bairros_feats if f["properties"]["nome"] in bairros_validos_nomes]
    bairro_list = sorted(list(bairros_validos_nomes))

    # Campo escalar base 280x280 cobrindo o círculo de 3 km (interpolado bicubicamente na tela a qualquer zoom!)
    cx_lon, cy_lat = -49.2733, -25.4284
    lon_min, lon_max = -49.3055, -49.2411
    lat_min, lat_max = -25.4568, -25.4000
    N_GRID = 280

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
    lst_grid = gaussian_filter(np.where(np.isnan(lst_cub), lst_near, lst_cub), sigma=2.1)

    ndvi_cub = griddata((pts_lon, pts_lat), df["NDVI"].to_numpy(), (gx, gy), method="cubic")
    ndvi_near = griddata((pts_lon, pts_lat), df["NDVI"].to_numpy(), (gx, gy), method="nearest")
    ndvi_grid = gaussian_filter(np.where(np.isnan(ndvi_cub), ndvi_near, ndvi_cub), sigma=2.1)

    bairro_idx_grid = np.full((N_GRID, N_GRID), -1, dtype=np.int16)
    for b_idx, b_name in enumerate(bairro_list):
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
    mask_int_flat = circle_mask.astype(int).ravel().tolist()
    b_idx_flat = bairro_idx_grid.ravel().tolist()

    bairros_geojson_str = json.dumps({"type": "FeatureCollection", "features": bairros_recorte}, ensure_ascii=False)
    bairro_list_json = json.dumps(bairro_list, ensure_ascii=False)

    html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mapa Interativo Multizoom (OpenStreetMap) — Ilhas de Calor por Bairro em Curitiba</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }}
    body {{ display: flex; height: 100vh; width: 100vw; overflow: hidden; background: #0f172a; color: #f8fafc; }}
    #sidebar {{
      width: 415px; min-width: 415px; height: 100vh; overflow-y: auto;
      background: #111c2d; border-right: 1px solid #24354f; padding: 15px;
      display: flex; flex-direction: column; gap: 11px; z-index: 1000;
    }}
    #map-wrap {{ flex: 1; position: relative; height: 100vh; }}
    #map {{ width: 100%; height: 100%; background: #e2e8f0; }}
    #heat-canvas {{
      position: absolute; top: 0; left: 0; width: 100%; height: 100%;
      pointer-events: none; z-index: 410;
    }}
    h1 {{ font-size: 1.08rem; font-weight: 700; color: #38bdf8; line-height: 1.25; }}
    .sub {{ font-size: 0.76rem; color: #94a3b8; margin-top: 2px; }}
    .card {{
      background: #0b1320; border: 1px solid #24354f; border-radius: 10px; padding: 11px;
      display: flex; flex-direction: column; gap: 8px;
    }}
    .card-title {{ font-size: 0.78rem; font-weight: 700; color: #cbd5e1; text-transform: uppercase; letter-spacing: 0.5px; }}
    .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }}
    .kpi {{ background: #152238; border: 1px solid #293d5c; border-radius: 8px; padding: 7px 9px; }}
    .kpi-lbl {{ font-size: 0.69rem; color: #94a3b8; }}
    .kpi-val {{ font-size: 1.1rem; font-weight: 700; margin-top: 2px; }}
    .hot {{ color: #ff4d4d; }}
    .cool {{ color: #4ade80; }}
    .info {{ color: #38bdf8; }}
    .btn-row {{ display: flex; gap: 6px; }}
    .btn-col {{ display: flex; flex-direction: column; gap: 5px; }}
    button {{
      flex: 1; padding: 7px 9px; border-radius: 7px; border: 1px solid #334a6b;
      background: #1e2f4a; color: #f1f5f9; font-size: 0.77rem; font-weight: 600;
      cursor: pointer; transition: all 0.14s;
    }}
    button:hover {{ background: #2b4266; }}
    button.active-nav {{ background: #0284c7; border-color: #7dd3fc; color: #fff; }}
    button.active-green {{ background: #15803d; border-color: #4ade80; color: #fff; }}
    button.active-red {{ background: #b91c1c; border-color: #f87171; color: #fff; }}
    button.active-mode {{ background: #4f46e5; border-color: #a5b4fc; color: #fff; }}
    button.tobe {{ background: #065f46; border-color: #10b981; text-align: left; }}
    button.tobe:hover {{ background: #047857; }}
    button.hipa {{ background: #7f1d1d; border-color: #ef4444; text-align: left; }}
    button.hipa:hover {{ background: #991b1b; }}
    label {{ font-size: 0.77rem; color: #cbd5e1; display: flex; justify-content: space-between; align-items: center; }}
    input[type="range"] {{ width: 100%; accent-color: #22c55e; cursor: pointer; }}
    select {{
      width: 100%; padding: 6px; border-radius: 6px; background: #152238; color: #f8fafc;
      border: 1px solid #334a6b; font-size: 0.78rem;
    }}
    .legend-row {{ display: flex; align-items: center; gap: 8px; font-size: 0.75rem; color: #e2e8f0; }}
    .swatch {{ width: 18px; height: 13px; border-radius: 3px; border: 1px solid #111; flex-shrink: 0; }}
    .bairro-table {{ width: 100%; border-collapse: collapse; font-size: 0.73rem; }}
    .bairro-table th {{ text-align: left; color: #94a3b8; padding: 4px 5px; border-bottom: 1px solid #24354f; }}
    .bairro-table td {{ padding: 4px 5px; border-bottom: 1px solid #19273c; cursor: pointer; }}
    .bairro-table tr:hover td {{ background: #1e2f4a; }}
    .floating-bar {{
      position: absolute; top: 12px; left: 54px; z-index: 900;
      background: rgba(15, 23, 42, 0.92); border: 1px solid #334155; border-radius: 9px;
      padding: 6px 10px; display: flex; gap: 7px; align-items: center;
      box-shadow: 0 4px 16px rgba(0,0,0,0.35);
    }}
    .floating-bar button {{ padding: 6px 11px; white-space: nowrap; flex: unset; }}
    .bairro-label-icon {{
      background: rgba(255,255,255,0.88); border: 1px solid #1e293b; border-radius: 5px;
      padding: 2px 5px; font-size: 11px; font-weight: 700; color: #0f172a;
      text-align: center; white-space: nowrap; box-shadow: 0 1px 4px rgba(0,0,0,0.25);
      pointer-events: none;
    }}
  </style>
</head>
<body>
  <div id="sidebar">
    <div>
      <h1>Mapa Interativo (OpenStreetMap HD) — Ilhas de Calor por Bairro</h1>
      <div class="sub">Zoom até o nível de rua sem perder qualidade • Sem Grades • 22 Bairros</div>
    </div>

    <div class="card">
      <div class="card-title">1. Modo do Mouse no Mapa</div>
      <div class="btn-row">
        <button id="tool-pan" onclick="setInteraction('pan')">🖐️ Navegar / Zoom</button>
        <button id="tool-plant" class="active-green" onclick="setInteraction('plant')">🌳 Plantar (+NDVI)</button>
        <button id="tool-cut" onclick="setInteraction('cut')">🪓 Cortar (-NDVI)</button>
      </div>
      <div style="font-size:0.72rem; color:#94a3b8; line-height:1.3;">
        💡 A <b>roda do mouse dá Zoom</b> a qualquer momento! Para arrastar o mapa enquanto planta árvores, segure o <b>botão direito</b> (ou mude para 🖐️ Navegar).
      </div>
      <label>
        <span>Intensidade do Pincel (ΔNDVI):</span>
        <b id="lbl-ndvi">+0,12</b>
      </label>
      <input type="range" id="slider-ndvi" min="0.03" max="0.25" step="0.01" value="0.12" oninput="updateBrushUI()" />
      <label>
        <span>Raio de Plantio no Mapa:</span>
        <b id="lbl-radius">280 m</b>
      </label>
      <input type="range" id="slider-radius" min="100" max="750" step="25" value="280" oninput="updateBrushUI()" />

      <div style="border-top: 1px solid #24354f; padding-top: 7px; margin-top: 2px;">
        <label style="margin-bottom: 4px;"><span>Aplicar direto em um Bairro inteiro:</span></label>
        <div class="btn-row">
          <select id="sel-bairro"></select>
          <button style="flex:0.68; background:#15803d; border-color:#4ade80;" onclick="applyToSelectedBairro(0.15)">🌳 +0,15 NDVI</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">2. Visualização das Manchas e Ruas</div>
      <div class="btn-row">
        <button id="mode-isobands" class="active-mode" onclick="setRenderMode('isobands')">🗺️ Manchas Orgânicas</button>
        <button id="mode-choropleth" onclick="setRenderMode('choropleth')">🏘️ Média por Bairro</button>
      </div>
      <label>
        <span>Transparência (ver ruas do OSM por baixo):</span>
        <b id="lbl-opacity">62%</b>
      </label>
      <input type="range" id="slider-opacity" min="0" max="92" step="2" value="62" oninput="renderHeatOverlay()" />
    </div>

    <div class="card">
      <div class="card-title">3. Indicadores Térmicos em Tempo Real</div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-lbl">Área em Emergência (&gt; 38,3 °C)</div>
          <div class="kpi-val hot" id="kpi-hot-area">-- ha</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">Variação nas Zonas Quentes</div>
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
      <div class="card-title">4. Cenários Prontos (CDIO)</div>
      <div class="btn-col">
        <button onclick="runPreset('asis')" style="background:#1e3a8a; border-color:#60a5fa;">🔄 Resetar As-Is (Observado Atual)</button>
        <button class="tobe" onclick="runPreset('tobe1')">🌱 To-Be 1: +0,05 NDVI nas Zonas Vermelhas (-0,27 °C)</button>
        <button class="tobe" onclick="runPreset('tobe2')">🌿 To-Be 2: +0,10 NDVI nas Zonas Vermelhas (-0,54 °C)</button>
        <button class="tobe" onclick="runPreset('tobe3')">🌳 To-Be 3: +0,20 NDVI nas Zonas Vermelhas (-1,08 °C)</button>
        <button class="hipa" onclick="runPreset('hipa2')">⚠️ Hipótese A2: -0,10 NDVI nas Áreas Verdes (+0,54 °C)</button>
        <button class="hipa" onclick="runPreset('hipa3')">🔥 Hipótese A3: -0,20 NDVI nas Áreas Verdes (+1,08 °C)</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Faixas de Temperatura Superficial (LST)</div>
      <div class="legend-row"><span class="swatch" style="background:#ffffff;"></span><span>&lt; 34,8 °C — Conforto / Oásis Arborizado</span></div>
      <div class="legend-row"><span class="swatch" style="background:#ffdc3b;"></span><span>34,8 a 36,0 °C — Calor Moderado</span></div>
      <div class="legend-row"><span class="swatch" style="background:#ff8c14;"></span><span>36,0 a 37,2 °C — Calor Elevado</span></div>
      <div class="legend-row"><span class="swatch" style="background:#f20d0d;"></span><span>37,2 a 38,3 °C — Ilha de Calor Intensa</span></div>
      <div class="legend-row"><span class="swatch" style="background:#9e0038;"></span><span>&gt; 38,3 °C — Emergência Térmica (Plantar!)</span></div>
    </div>

    <div class="card">
      <div class="card-title">Ranking por Bairro (Clique p/ Focar no Mapa)</div>
      <table class="bairro-table">
        <thead><tr><th>Bairro</th><th>LST Média</th><th>ΔLST</th></tr></thead>
        <tbody id="bairro-tbody"></tbody>
      </table>
    </div>
  </div>

  <div id="map-wrap">
    <div class="floating-bar">
      <span style="font-size:0.78rem; color:#cbd5e1; font-weight:600;">Mapa Base:</span>
      <button id="base-osm" class="active-nav" onclick="switchBase('osm')">🗺️ OpenStreetMap (Ruas HD)</button>
      <button id="base-sat" onclick="switchBase('sat')">🛰️ Satélite Real HD + Ruas</button>
      <button id="base-clean" onclick="switchBase('clean')">⚪ Mapa Claro Minimalista</button>
    </div>
    <div id="map"></div>
    <canvas id="heat-canvas"></canvas>
  </div>

  <script>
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

    // Inicializar Mapa Leaflet com Zoom até nível 20 (quadras, casas, praças!)
    const isFileProtocol = (window.location.protocol === 'file:');

    // Camada 1: OpenStreetMap Oficial (funciona perfeitamente via http://localhost:8765)
    // Se aberto via file://, usa CARTO Voyager Retina @2x (dados 100% OpenStreetMap que nunca dão 403 em file://)
    const osmUrl = isFileProtocol
      ? 'https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png'
      : 'https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png';

    const osmLayer = L.tileLayer(osmUrl, {{
      maxZoom: 20,
      maxNativeZoom: 19,
      attribution: '© OpenStreetMap contributors'
    }});

    // Fallback automático caso algum tile do OSM oficial falhe
    let switchedFallback = false;
    osmLayer.on('tileerror', () => {{
      if (!switchedFallback && !isFileProtocol) {{
        switchedFallback = true;
        osmLayer.setUrl('https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png');
      }}
    }});

    const satImagery = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 20, maxNativeZoom: 19, attribution: '© Esri World Imagery'
    }});
    const satLabels = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/light_only_labels/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      maxZoom: 20, subdomains: 'abcd'
    }});
    const satHybrid = L.layerGroup([satImagery, satLabels]);

    const cleanLight = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      maxZoom: 20, subdomains: 'abcd', attribution: '© OpenStreetMap © CARTO'
    }});

    const map = L.map('map', {{
      center: [-25.4284, -49.2733],
      zoom: 14,
      minZoom: 12,
      maxZoom: 20,
      layers: [osmLayer],
      zoomControl: true
    }});

    function switchBase(which) {{
      map.removeLayer(osmLayer);
      map.removeLayer(satHybrid);
      map.removeLayer(cleanLight);
      ['base-osm', 'base-sat', 'base-clean'].forEach(id => document.getElementById(id).className = '');
      if (which === 'osm') {{
        osmLayer.addTo(map);
        document.getElementById('base-osm').className = 'active-nav';
      }} else if (which === 'sat') {{
        satHybrid.addTo(map);
        document.getElementById('base-sat').className = 'active-nav';
      }} else {{
        cleanLight.addTo(map);
        document.getElementById('base-clean').className = 'active-nav';
      }}
    }}

    // Camada Vetorial Nítida dos Bairros de Curitiba + Círculo de 3 km (SVG nítido em qualquer zoom!)
    const bairroLayersByName = {{}};
    const bairrosLayer = L.geoJSON(BAIRROS_GEOJSON, {{
      style: {{
        color: '#0f172a',
        weight: 2.0,
        opacity: 0.92,
        fillColor: '#000000',
        fillOpacity: 0.0
      }},
      onEachFeature: (feat, layer) => {{
        bairroLayersByName[feat.properties.nome] = layer;
      }}
    }}).addTo(map);

    L.circle([-25.4284, -49.2733], {{
      radius: 3000, color: '#0f172a', weight: 2.6, fill: false, interactive: false
    }}).addTo(map);

    // Rótulos vetoriais dos bairros
    const labelsGroup = L.layerGroup().addTo(map);

    // Círculo indicador do pincel no Leaflet
    let interactionMode = 'plant'; // 'pan', 'plant', 'cut'
    let renderMode = 'isobands';

    const brushPreview = L.circle([-25.4284, -49.2733], {{
      radius: 280, color: '#16a34a', weight: 2.2, fillColor: '#22c55e', fillOpacity: 0.18, interactive: false
    }}).addTo(map);

    // Popular seletor de bairros
    const selBairro = document.getElementById('sel-bairro');
    BAIRRO_NAMES.forEach((b, idx) => {{
      const opt = document.createElement('option');
      opt.value = idx;
      opt.textContent = b;
      if (b === 'Rebouças') opt.selected = true;
      selBairro.appendChild(opt);
    }});

    // =========================================================================
    // RENDERIZADOR MULTIZOOM COM INTERPOLAÇÃO BILINEAR NA TELA (ZERO PIXELIZAÇÃO!)
    // =========================================================================
    const heatCanvas = document.getElementById('heat-canvas');
    const heatCtx = heatCanvas.getContext('2d');
    const bufCanvas = document.createElement('canvas');
    const bufCtx = bufCanvas.getContext('2d');

    function tempToIsobandRGB(t) {{
      if (t < 34.8) return [255, 255, 255];      // Branco (Conforto / Parques)
      if (t < 36.0) return [255, 220, 59];       // Amarelo
      if (t < 37.2) return [255, 140, 20];       // Laranja
      if (t < 38.3) return [242, 13, 13];        // Vermelho Vivo
      return [158, 0, 56];                       // Vermelho Escuro / Vinho
    }}

    function sampleBilinearLST(lon, lat) {{
      const fx = ((lon - GRID_BOUNDS.west) / (GRID_BOUNDS.east - GRID_BOUNDS.west)) * (N - 1);
      const fy = ((GRID_BOUNDS.north - lat) / (GRID_BOUNDS.north - GRID_BOUNDS.south)) * (N - 1);
      if (fx < 0 || fx >= N - 1 || fy < 0 || fy >= N - 1) return null;

      const x0 = fx | 0;
      const y0 = fy | 0;
      const dx = fx - x0;
      const dy = fy - y0;

      const i00 = y0 * N + x0;
      const i10 = i00 + 1;
      const i01 = i00 + N;
      const i11 = i01 + 1;

      const v00 = lstCur[i00], v10 = lstCur[i10], v01 = lstCur[i01], v11 = lstCur[i11];
      const top = v00 + dx * (v10 - v00);
      const bot = v01 + dx * (v11 - v01);
      return top + dy * (bot - top);
    }}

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
        idx, name,
        mean: counts[idx] > 0 ? sums[idx] / counts[idx] : 36.0,
        mean0: counts[idx] > 0 ? sums0[idx] / counts[idx] : 36.0,
        pixels: counts[idx]
      }}));
    }}

    function renderHeatOverlay(skipStats) {{
      const size = map.getSize();
      if (heatCanvas.width !== size.x || heatCanvas.height !== size.y) {{
        heatCanvas.width = size.x;
        heatCanvas.height = size.y;
      }}
      heatCtx.clearRect(0, 0, size.x, size.y);

      const opacityVal = parseInt(document.getElementById('slider-opacity').value);
      document.getElementById('lbl-opacity').textContent = opacityVal + '%';
      if (opacityVal === 0) return;

      const alphaByte = Math.round((opacityVal / 100.0) * 255);
      const bStats = computeBairroMeans();
      const bMeanLookup = new Float32Array(BAIRRO_NAMES.length);
      bStats.forEach(bs => {{ bMeanLookup[bs.idx] = bs.mean; }});

      // Renderizar em resolução da tela (escala 1:2 com suavização bilinear de subpixel) -> nítido mesmo no Zoom 20!
      const SCALE = 2;
      const bw = Math.ceil(size.x / SCALE);
      const bh = Math.ceil(size.y / SCALE);
      if (bufCanvas.width !== bw || bufCanvas.height !== bh) {{
        bufCanvas.width = bw;
        bufCanvas.height = bh;
      }}
      const imgData = bufCtx.createImageData(bw, bh);
      const data = imgData.data;

      const mPerLon = 111320.0 * Math.cos(-25.4284 * Math.PI / 180.0);
      const mPerLat = 110780.0;

      // Pré-calcular lat por linha e lon por coluna na tela atual (O(W + H) projeções em vez de O(W*H)!)
      const lons = new Float64Array(bw);
      const lats = new Float64Array(bh);
      for (let cx = 0; cx < bw; cx++) {{
        lons[cx] = map.containerPointToLatLng([cx * SCALE, 0]).lng;
      }}
      for (let cy = 0; cy < bh; cy++) {{
        lats[cy] = map.containerPointToLatLng([0, cy * SCALE]).lat;
      }}

      for (let cy = 0; cy < bh; cy++) {{
        const lat = lats[cy];
        const dyM = (lat - (-25.4284)) * mPerLat;
        if (Math.abs(dyM) > 3005.0) continue;
        const fy = ((GRID_BOUNDS.north - lat) / (GRID_BOUNDS.north - GRID_BOUNDS.south)) * (N - 1);
        if (fy < 0 || fy >= N - 1) continue;
        const gyNear = Math.round(fy);

        for (let cx = 0; cx < bw; cx++) {{
          const lon = lons[cx];
          const dxM = (lon - (-49.2733)) * mPerLon;
          if (dxM * dxM + dyM * dyM > 9000000.0) continue; // Fora do círculo exato de 3000 m

          let t;
          if (renderMode === 'choropleth') {{
            const gxNear = Math.round(((lon - GRID_BOUNDS.west) / (GRID_BOUNDS.east - GRID_BOUNDS.west)) * (N - 1));
            const bIdx = BAIRRO_IDX[gyNear * N + gxNear];
            if (bIdx < 0) continue;
            t = bMeanLookup[bIdx];
          }} else {{
            t = sampleBilinearLST(lon, lat);
            if (t === null) continue;
          }}

          const [r, g, b] = tempToIsobandRGB(t);
          const p4 = (cy * bw + cx) * 4;
          data[p4] = r;
          data[p4 + 1] = g;
          data[p4 + 2] = b;
          data[p4 + 3] = alphaByte;
        }}
      }}

      bufCtx.putImageData(imgData, 0, 0);
      heatCtx.imageSmoothingEnabled = true;
      heatCtx.imageSmoothingQuality = 'high';
      heatCtx.drawImage(bufCanvas, 0, 0, size.x, size.y);

      if (!skipStats) {{
        updateMetricsAndLabels(bStats);
      }}
    }}

    // Atualizar rótulos vetoriais no mapa e tabela
    const bairroCentroids = {{}};
    (function computeBairroCentroids() {{
      const sLon = new Float64Array(BAIRRO_NAMES.length);
      const sLat = new Float64Array(BAIRRO_NAMES.length);
      const cnt = new Int32Array(BAIRRO_NAMES.length);
      for (let r = 0; r < N; r++) {{
        const lat = GRID_BOUNDS.north - (r / (N - 1)) * (GRID_BOUNDS.north - GRID_BOUNDS.south);
        for (let c = 0; c < N; c++) {{
          const idx = r * N + c;
          if (!VALID_MASK[idx]) continue;
          const b = BAIRRO_IDX[idx];
          if (b >= 0) {{
            sLon[b] += GRID_BOUNDS.west + (c / (N - 1)) * (GRID_BOUNDS.east - GRID_BOUNDS.west);
            sLat[b] += lat;
            cnt[b]++;
          }}
        }}
      }}
      BAIRRO_NAMES.forEach((name, idx) => {{
        if (cnt[idx] >= 400) {{
          bairroCentroids[idx] = [sLat[idx] / cnt[idx], sLon[idx] / cnt[idx]];
        }}
      }});
    }})();

    function updateMetricsAndLabels(bStats) {{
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
      const deltaHot = initHotCount > 0 ? (sumInitHot - sumInitHot0) / initHotCount : 0;

      document.getElementById('kpi-hot-area').textContent = Math.round(hotCount * haPerPix) + ' ha';
      document.getElementById('kpi-delta-hot').textContent = (deltaHot >= 0 ? '+' : '') + deltaHot.toFixed(2).replace('.', ',') + ' °C';
      document.getElementById('kpi-delta-hot').className = 'kpi-val ' + (deltaHot <= 0 ? 'cool' : 'hot');
      document.getElementById('kpi-mean-lst').textContent = (sumAll / validCount).toFixed(2).replace('.', ',') + ' °C';
      document.getElementById('kpi-cool-area').textContent = Math.round(coolCount * haPerPix) + ' ha';

      // Rótulos vetoriais nítidos nos bairros
      labelsGroup.clearLayers();
      bStats.forEach(bs => {{
        const center = bairroCentroids[bs.idx];
        if (!center) return;
        const colorT = bs.mean >= 37.2 ? '#b91c1c' : '#15803d';
        const icon = L.divIcon({{
          className: '',
          html: `<div class="bairro-label-icon">${{bs.name}}<br><span style="color:${{colorT}}">${{bs.mean.toFixed(1).replace('.', ',')}}°C</span></div>`,
          iconSize: [96, 30],
          iconAnchor: [48, 15]
        }});
        L.marker(center, {{ icon, interactive: false }}).addTo(labelsGroup);
      }});

      // Tabela lateral
      const sorted = [...bStats].filter(b => b.pixels >= 100).sort((a, b) => b.mean - a.mean);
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
        tr.title = 'Clique para dar zoom no bairro ' + b.name;
        tr.onclick = () => {{
          selBairro.value = b.idx;
          const lyr = bairroLayersByName[b.name];
          if (lyr) map.fitBounds(lyr.getBounds(), {{ maxZoom: 16 }});
        }};
        tbody.appendChild(tr);
      }});
    }}

    // =========================================================================
    // INTERAÇÃO DE PLANTIO / CORTE E NAVEGAÇÃO NO MAPA
    // =========================================================================
    function applyBrushAtLatLng(latlng) {{
      if (interactionMode === 'pan') return;
      const delta = parseFloat(document.getElementById('slider-ndvi').value) * (interactionMode === 'plant' ? 1 : -1);
      const radiusM = parseFloat(document.getElementById('slider-radius').value);
      const mPerLon = 111320.0 * Math.cos(-25.4284 * Math.PI / 180.0);
      const mPerLat = 110780.0;

      let changed = false;
      for (let r = 0; r < N; r++) {{
        const lat = GRID_BOUNDS.north - (r / (N - 1)) * (GRID_BOUNDS.north - GRID_BOUNDS.south);
        const dy = (lat - latlng.lat) * mPerLat;
        if (Math.abs(dy) > radiusM) continue;
        for (let c = 0; c < N; c++) {{
          const idx = r * N + c;
          if (!VALID_MASK[idx]) continue;
          const lon = GRID_BOUNDS.west + (c / (N - 1)) * (GRID_BOUNDS.east - GRID_BOUNDS.west);
          const dx = (lon - latlng.lng) * mPerLon;
          const dist = Math.hypot(dx, dy);
          if (dist <= radiusM) {{
            const weight = Math.exp(-0.5 * Math.pow(dist / (radiusM * 0.55), 2));
            const nextNdvi = Math.max(0.05, Math.min(0.85, ndviCur[idx] + delta * weight));
            ndviCur[idx] = nextNdvi;
            lstCur[idx] = lst0[idx] + SLOPE_OLS * (nextNdvi - ndvi0[idx]);
            changed = true;
          }}
        }}
      }}
      if (changed) renderHeatOverlay(false);
    }}

    function setInteraction(mode) {{
      interactionMode = mode;
      document.getElementById('tool-pan').className = mode === 'pan' ? 'active-nav' : '';
      document.getElementById('tool-plant').className = mode === 'plant' ? 'active-green' : '';
      document.getElementById('tool-cut').className = mode === 'cut' ? 'active-red' : '';

      if (mode === 'pan') {{
        map.dragging.enable();
        document.getElementById('map').style.cursor = 'grab';
        brushPreview.setStyle({{ opacity: 0, fillOpacity: 0 }});
      }} else {{
        map.dragging.disable();
        document.getElementById('map').style.cursor = 'crosshair';
        const col = mode === 'plant' ? '#16a34a' : '#dc2626';
        brushPreview.setStyle({{ color: col, fillColor: col, opacity: 0.9, fillOpacity: 0.18 }});
      }}
      updateBrushUI();
    }}

    function updateBrushUI() {{
      const d = parseFloat(document.getElementById('slider-ndvi').value);
      const r = parseInt(document.getElementById('slider-radius').value);
      document.getElementById('lbl-ndvi').textContent = (interactionMode === 'cut' ? '-' : '+') + d.toFixed(2).replace('.', ',');
      document.getElementById('lbl-radius').textContent = r + ' m';
      brushPreview.setRadius(r);
    }}

    function setRenderMode(m) {{
      renderMode = m;
      document.getElementById('mode-isobands').className = m === 'isobands' ? 'active-mode' : '';
      document.getElementById('mode-choropleth').className = m === 'choropleth' ? 'active-mode' : '';
      renderHeatOverlay(false);
    }}

    function applyToSelectedBairro(deltaNdvi) {{
      const targetIdx = parseInt(selBairro.value);
      for (let i = 0; i < TOTAL_PIX; i++) {{
        if (VALID_MASK[i] && BAIRRO_IDX[i] === targetIdx) {{
          ndviCur[i] = Math.max(0.05, Math.min(0.85, ndviCur[i] + deltaNdvi));
          lstCur[i] = lst0[i] + SLOPE_OLS * (ndviCur[i] - ndvi0[i]);
        }}
      }}
      renderHeatOverlay(false);
    }}

    function runPreset(code) {{
      for (let i = 0; i < TOTAL_PIX; i++) {{
        if (!VALID_MASK[i]) continue;
        let nd = ndvi0[i];
        const isHotZone = (lst0[i] >= 38.24 && ndvi0[i] < 0.22) || lst0[i] >= 38.5;
        if (code === 'tobe1' && isHotZone) nd = Math.min(0.85, ndvi0[i] + 0.05);
        else if (code === 'tobe2' && isHotZone) nd = Math.min(0.85, ndvi0[i] + 0.10);
        else if (code === 'tobe3' && isHotZone) nd = Math.min(0.85, ndvi0[i] + 0.20);
        else if (code === 'hipa2' && ndvi0[i] >= 0.35) nd = Math.max(0.05, ndvi0[i] - 0.10);
        else if (code === 'hipa3' && ndvi0[i] >= 0.35) nd = Math.max(0.05, ndvi0[i] - 0.20);

        ndviCur[i] = nd;
        lstCur[i] = lst0[i] + SLOPE_OLS * (nd - ndvi0[i]);
      }}
      renderHeatOverlay(false);
    }}

    let isMouseDown = false;
    let isRightPanning = false;
    let rightPanLast = null;

    map.on('mousemove', (e) => {{
      brushPreview.setLatLng(e.latlng);
      if (isMouseDown && interactionMode !== 'pan') {{
        applyBrushAtLatLng(e.latlng);
      }}
    }});

    map.getContainer().addEventListener('mousedown', (e) => {{
      if (e.button === 2) {{
        isRightPanning = true;
        rightPanLast = {{ x: e.clientX, y: e.clientY }};
      }} else if (e.button === 0 && interactionMode !== 'pan') {{
        isMouseDown = true;
        const rect = map.getContainer().getBoundingClientRect();
        const latlng = map.containerPointToLatLng([e.clientX - rect.left, e.clientY - rect.top]);
        applyBrushAtLatLng(latlng);
      }}
    }});

    window.addEventListener('mousemove', (e) => {{
      if (isRightPanning && rightPanLast) {{
        map.panBy([rightPanLast.x - e.clientX, rightPanLast.y - e.clientY], {{ animate: false }});
        rightPanLast = {{ x: e.clientX, y: e.clientY }};
      }}
    }});

    window.addEventListener('mouseup', () => {{
      isMouseDown = false;
      isRightPanning = false;
    }});
    map.getContainer().addEventListener('contextmenu', e => e.preventDefault());

    // Redesenhar as manchas nítidas sempre que mover ou der zoom no OpenStreetMap!
    map.on('move zoom moveend zoomend resize', () => renderHeatOverlay(true));

    // Inicializar modo pincel e primeira renderização
    setInteraction('plant');
    renderHeatOverlay(false);
  </script>
</body>
</html>
"""

    (BASE_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html").write_text(html_content, encoding="utf-8")
    (MAPAS_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html").write_text(html_content, encoding="utf-8")

    # Criar também um atalho .bat de 1 clique para iniciar o servidor local quando quiser usar no futuro
    bat_content = '@echo off\ncd /d "%~dp0"\nstart "" "http://localhost:8765/Simulador_Interativo_Arborizacao_Curitiba.html"\npython -m http.server 8765\n'
    (BASE_DIR / "Abrir_Simulador_OpenStreetMap.bat").write_text(bat_content, encoding="utf-8")
    print("Simulador Multizoom OpenStreetMap gerado com sucesso!")


if __name__ == "__main__":
    main()

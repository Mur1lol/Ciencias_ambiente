"""
Constrói o Simulador Interativo Web (HTML standalone usando Leaflet.js + leaflet.heat + polígonos interativos):
Permite ao usuário:
1. Alternar entre "Mapa de Calor Contínuo (Heatmap Suave)" e "Quarteirões Prioritários (100x100m)" ou ver ambos sobrepostos ao mapa de ruas / satélite de Curitiba.
2. Modo Interativo "Plantar Árvores" com o mouse:
   - Ao clicar ou arrastar o mouse sobre qualquer área em vermelho (ou qualquer ponto do mapa), planta árvores (+NDVI configurável no slider, com raio de ação de 100 m a 500 m), recalculando instantaneamente a temperatura superficial (LST) pela equação validada (ΔLST = -5,373 * ΔNDVI) e atualizando o Mapa de Calor ao vivo!
   - Possui também botões de simulação rápida:
     * "As-Is (Estado Atual)"
     * "Simular To-Be 1 (+0,05 NDVI nos 82 locais vermelhos)"
     * "Simular To-Be 2 (+0,10 NDVI nos 82 locais vermelhos)"
     * "Simular To-Be 3 (+0,20 NDVI nos 82 locais vermelhos)"
     * "Simular Hipótese A (-0,20 NDVI: Corte de árvores nas áreas verdes)"
3. Painel de métricas em tempo real:
   - Temperatura Média da Região e dos Locais Críticos
   - Quantidade de Locais Críticos Restantes (de 82)
   - Contador de Hectares Revegetados / Árvores Equivalentes Estimadas
"""

import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_100M = BASE_DIR / "data" / "Ilhas_de_Calor_Curitiba_100m.csv"
MAPAS_DIR = BASE_DIR / "resultados" / "mapas"


def main():
    df = pd.read_csv(CSV_100M)
    limiar_p90 = float(df["LST"].quantile(0.90))

    cells_data = []
    for _, r in df.iterrows():
        cells_data.append({
            "id": str(r["id"]),
            "lat": round(float(r["latitude"]), 6),
            "lon": round(float(r["longitude"]), 6),
            "lst0": round(float(r["LST"]), 3),
            "ndvi0": round(float(r["NDVI"]), 4),
            "ndbi0": round(float(r["NDBI"]), 4),
        })

    cells_json = json.dumps(cells_data, ensure_ascii=False)

    html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Simulador Interativo de Ilhas de Calor e Arborização — Curitiba (UTFPR)</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }}
    body {{ display: flex; height: 100vh; width: 100vw; overflow: hidden; background: #0f172a; color: #f8fafc; }}
    #sidebar {{
      width: 400px; min-width: 400px; height: 100vh; overflow-y: auto;
      background: #1e293b; border-right: 1px solid #334155; padding: 18px;
      display: flex; flex-direction: column; gap: 14px; z-index: 1000;
    }}
    #map {{ flex: 1; height: 100vh; cursor: crosshair; }}
    h1 {{ font-size: 1.15rem; font-weight: 700; color: #38bdf8; line-height: 1.3; }}
    .subtitle {{ font-size: 0.8rem; color: #94a3b8; margin-top: 2px; }}
    .card {{
      background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 13px;
      display: flex; flex-direction: column; gap: 9px;
    }}
    .card-title {{ font-size: 0.88rem; font-weight: 700; color: #e2e8f0; text-transform: uppercase; letter-spacing: 0.5px; }}
    .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .kpi {{
      background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 9px 10px;
    }}
    .kpi-label {{ font-size: 0.72rem; color: #94a3b8; }}
    .kpi-val {{ font-size: 1.18rem; font-weight: 700; margin-top: 2px; }}
    .val-hot {{ color: #f87171; }}
    .val-cool {{ color: #4ade80; }}
    .val-neutral {{ color: #38bdf8; }}
    .btn-group {{ display: flex; flex-direction: column; gap: 6px; }}
    .btn-row {{ display: flex; gap: 6px; }}
    button {{
      flex: 1; padding: 8px 10px; border-radius: 7px; border: 1px solid #475569;
      background: #334155; color: #f8fafc; font-size: 0.8rem; font-weight: 600;
      cursor: pointer; transition: all 0.15s;
    }}
    button:hover {{ background: #475569; }}
    button.active-tool {{ background: #16a34a; border-color: #4ade80; color: white; }}
    button.active-cut {{ background: #dc2626; border-color: #f87171; color: white; }}
    button.btn-tobe {{ background: #065f46; border-color: #10b981; }}
    button.btn-tobe:hover {{ background: #047857; }}
    button.btn-hipa {{ background: #7f1d1d; border-color: #ef4444; }}
    button.btn-hipa:hover {{ background: #991b1b; }}
    button.btn-reset {{ background: #1e40af; border-color: #60a5fa; }}
    label {{ font-size: 0.8rem; color: #cbd5e1; display: flex; justify-content: space-between; align-items: center; }}
    input[type="range"] {{ width: 100%; accent-color: #22c55e; cursor: pointer; }}
    .legend-bar {{
      height: 14px; border-radius: 7px;
      background: linear-gradient(90deg, #2b83ba 0%, #abdda4 25%, #ffffbf 50%, #fdae61 75%, #d7191c 100%);
      margin: 4px 0;
    }}
    .legend-labels {{ display: flex; justify-content: space-between; font-size: 0.72rem; color: #94a3b8; }}
    .hint {{
      font-size: 0.78rem; color: #bbf7d0; background: #064e3b; border: 1px solid #10b981;
      padding: 8px 10px; border-radius: 7px; line-height: 1.35;
    }}
    .checkbox-row {{ display: flex; align-items: center; gap: 8px; font-size: 0.82rem; color: #e2e8f0; cursor: pointer; }}
  </style>
</head>
<body>
  <div id="sidebar">
    <div>
      <h1>Simulador Interativo: Ilhas de Calor e Plantio de Árvores em Curitiba</h1>
      <div class="subtitle">UTFPR — Ciências do Ambiente (2.870 células de 100×100 m | Landsat 8/9)</div>
    </div>

    <div class="hint" id="tool-hint">
      🌳 <b>Modo Plantar Árvores Ativo:</b> Clique ou arraste o mouse sobre as <b>manchas vermelhas</b> no mapa para plantar árvores e ver a ilha de calor esfriar em tempo real!
    </div>

    <div class="card">
      <div class="card-title">1. Ferramenta Interativa no Mapa</div>
      <div class="btn-row">
        <button id="btn-mode-plant" class="active-tool" onclick="setBrushMode('plant')">🌳 Plantar Árvores (+NDVI)</button>
        <button id="btn-mode-cut" onclick="setBrushMode('cut')">🪓 Cortar Árvores (-NDVI)</button>
      </div>
      <label>
        <span>Intensidade por clique (ΔNDVI):</span>
        <b id="lbl-delta-ndvi">+0,12</b>
      </label>
      <input type="range" id="slider-ndvi" min="0.02" max="0.25" step="0.01" value="0.12" oninput="updateBrushLabels()" />

      <label>
        <span>Raio do pincel de plantio:</span>
        <b id="lbl-radius">200 m</b>
      </label>
      <input type="range" id="slider-radius" min="100" max="600" step="50" value="200" oninput="updateBrushLabels()" />
    </div>

    <div class="card">
      <div class="card-title">2. Indicadores Térmicos em Tempo Real</div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">LST Média nos 82 Locais Críticos</div>
          <div class="kpi-val val-hot" id="kpi-lst-crit">39,25 °C</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Variação Média nos Críticos</div>
          <div class="kpi-val val-cool" id="kpi-delta-crit">0,00 °C</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Locais Críticos Restantes (P1)</div>
          <div class="kpi-val val-hot" id="kpi-count-crit">82 / 82</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Árvores Equivalentes Plantadas</div>
          <div class="kpi-val val-neutral" id="kpi-trees">0</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">LST Média da Região Central</div>
          <div class="kpi-val val-neutral" id="kpi-lst-all">36,14 °C</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Refúgios Frescos (&lt; 35,0 °C)</div>
          <div class="kpi-val val-cool" id="kpi-refugios">669</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">3. Cenários Prontos do Projeto (CDIO)</div>
      <div class="btn-group">
        <button class="btn-reset" onclick="applyScenario('asis')">🔄 Resetar para As-Is (Observado Atual)</button>
        <button class="btn-tobe" onclick="applyScenario('tobe1')">🌱 To-Be 1: +0,05 NDVI nos 82 Locais Vermelhos (-0,27 °C)</button>
        <button class="btn-tobe" onclick="applyScenario('tobe2')">🌿 To-Be 2: +0,10 NDVI nos 82 Locais Vermelhos (-0,54 °C)</button>
        <button class="btn-tobe" onclick="applyScenario('tobe3')">🌳 To-Be 3: +0,20 NDVI nos 82 Locais Vermelhos (-1,08 °C)</button>
        <button class="btn-hipa" onclick="applyScenario('hipa2')">⚠️ Hipótese A2: -0,10 NDVI nas Áreas Verdes (+0,54 °C)</button>
        <button class="btn-hipa" onclick="applyScenario('hipa3')">🔥 Hipótese A3: -0,20 NDVI nas Áreas Verdes (+1,08 °C)</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title">4. Camadas Visuais do Mapa de Calor</div>
      <label class="checkbox-row">
        <input type="checkbox" id="chk-heatmap" checked onchange="toggleLayers()" />
        <span>Mostrar Mapa de Calor Contínuo (Suave)</span>
      </label>
      <label class="checkbox-row">
        <input type="checkbox" id="chk-hotspots" checked onchange="toggleLayers()" />
        <span>Destacar 82 Locais Críticos (Alvos em Vermelho)</span>
      </label>
      <label>
        <span>Suavização do Mapa de Calor:</span>
        <b id="lbl-heat-radius">18 px</b>
      </label>
      <input type="range" id="slider-heat-radius" min="10" max="35" step="1" value="18" oninput="rebuildHeatLayer()" />
      <div class="legend-bar"></div>
      <div class="legend-labels">
        <span>31 °C (Fresco)</span>
        <span>35 °C</span>
        <span>38,2 °C (P90)</span>
        <span>41+ °C (Extremo)</span>
      </div>
    </div>
  </div>

  <div id="map"></div>

  <script>
    const CELLS = {cells_json};
    const P90_LST = {limiar_p90:.4f};
    const SLOPE_OLS = -5.3730; // °C por unidade de NDVI (validado na grade 100m)

    // Estado mutável da simulação
    CELLS.forEach(c => {{
      c.lst = c.lst0;
      c.ndvi = c.ndvi0;
      c.isInitialCrit = (c.lst0 >= P90_LST && c.ndvi0 < 0.20);
    }});

    const cartoLight = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      subdomains: 'abcd', maxZoom: 20, attribution: '© OpenStreetMap © CARTO'
    }});
    const cartoVoyager = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      subdomains: 'abcd', maxZoom: 20, attribution: '© OpenStreetMap © CARTO'
    }});
    const satLayer = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 19, attribution: '© Esri World Imagery'
    }});

    const map = L.map('map', {{
      center: [-25.4284, -49.2733],
      zoom: 14,
      layers: [cartoVoyager]
    }});

    L.control.layers({{
      "Mapa de Ruas Colorido (CARTO Voyager)": cartoVoyager,
      "Mapa de Ruas Claro (CARTO Positron)": cartoLight,
      "Satélite Real (Esri World Imagery)": satLayer
    }}).addTo(map);

    // Círculo de 3 km da região de estudo
    L.circle([-25.4284, -49.2733], {{
      radius: 3000, color: '#0f172a', weight: 2, fill: false, dashArray: '6,6'
    }}).addTo(map);

    // Círculo indicador do pincel do mouse
    let brushMode = 'plant';
    let brushCircle = L.circle([-25.4284, -49.2733], {{
      radius: 200, color: '#22c55e', weight: 2, fillColor: '#22c55e', fillOpacity: 0.15, interactive: false
    }}).addTo(map);

    let heatLayer = null;
    let hotspotsGroup = L.layerGroup().addTo(map);

    function lstToIntensity(lst) {{
      // Curva não-linear focada nas ilhas de calor acima da média (35.5 °C a 40.5 °C)
      // para evitar que a soma aditiva dos 2.870 pontos sature o círculo todo de vermelho
      if (lst <= 34.8) return 0.03;
      const norm = Math.pow((lst - 34.8) / (40.5 - 34.8), 1.65);
      return Math.max(0.03, Math.min(1.0, norm));
    }}

    function rebuildHeatLayer() {{
      const rPx = parseInt(document.getElementById('slider-heat-radius').value);
      document.getElementById('lbl-heat-radius').innerText = rPx + ' px';
      const pts = CELLS.map(c => [c.lat, c.lon, lstToIntensity(c.lst)]);
      if (heatLayer) {{
        map.removeLayer(heatLayer);
      }}
      heatLayer = L.heatLayer(pts, {{
        radius: rPx,
        blur: Math.round(rPx * 0.85),
        maxZoom: 17,
        max: 2.2,
        minOpacity: 0.12,
        gradient: {{
          0.10: '#2b83ba',
          0.32: '#abdda4',
          0.55: '#ffffbf',
          0.78: '#fdae61',
          0.93: '#d7191c',
          1.00: '#67000d'
        }}
      }});
      if (document.getElementById('chk-heatmap').checked) {{
        heatLayer.addTo(map);
      }}
    }}

    function rebuildHotspots() {{
      hotspotsGroup.clearLayers();
      if (!document.getElementById('chk-hotspots').checked) return;

      CELLS.forEach(c => {{
        const isCurrentlyCrit = (c.lst >= P90_LST && c.ndvi < 0.20);
        if (isCurrentlyCrit || c.isInitialCrit) {{
          const deltaLst = c.lst - c.lst0;
          const color = isCurrentlyCrit ? '#dc2626' : '#16a34a';
          const fillColor = isCurrentlyCrit ? '#ef4444' : '#22c55e';
          const dLat = 0.00045;
          const dLon = 0.00049;
          const bounds = [[c.lat - dLat, c.lon - dLon], [c.lat + dLat, c.lon + dLon]];
          const rect = L.rectangle(bounds, {{
            color: color,
            weight: isCurrentlyCrit ? 1.8 : 1.4,
            fillColor: fillColor,
            fillOpacity: isCurrentlyCrit ? 0.35 : 0.45
          }});
          rect.bindTooltip(
            `<b>Célula 100×100 m (${{c.id}})</b><br>` +
            `Status: <b>${{isCurrentlyCrit ? '🔥 CRÍTICA (Plantar Árvores!)' : '✅ MITIGADA (Arborizada!)'}}</b><br>` +
            `LST Atual: <b>${{c.lst.toFixed(2)}} °C</b> (Original: ${{c.lst0.toFixed(2)}} °C | Δ = ${{deltaLst >= 0 ? '+' : ''}}${{deltaLst.toFixed(2)}} °C)<br>` +
            `NDVI Atual: <b>${{c.ndvi.toFixed(3)}}</b> (Original: ${{c.ndvi0.toFixed(3)}})`,
            {{ sticky: true }}
          );
          rect.on('click', (e) => {{
            applyBrushAt(e.latlng);
          }});
          hotspotsGroup.addLayer(rect);
        }}
      }});
    }}

    function updateKPIs() {{
      let sumAll = 0, sumCrit = 0, countInitialCrit = 0, countRemainingCrit = 0, countRefugios = 0;
      let totalPositiveDeltaNdvi = 0;

      CELLS.forEach(c => {{
        sumAll += c.lst;
        if (c.isInitialCrit) {{
          sumCrit += c.lst;
          countInitialCrit++;
        }}
        if (c.lst >= P90_LST && c.ndvi < 0.20) {{
          countRemainingCrit++;
        }}
        if (c.lst < 35.0) {{
          countRefugios++;
        }}
        if (c.ndvi > c.ndvi0) {{
          totalPositiveDeltaNdvi += (c.ndvi - c.ndvi0);
        }}
      }});

      const meanAll = sumAll / CELLS.length;
      const meanCrit = sumCrit / countInitialCrit;
      const deltaCrit = meanCrit - 39.2464;
      // Estimativa física: +0.10 NDVI em 1 hectare (10.000 m²) ~ 45 árvores adultas de copa média
      const estTrees = Math.round((totalPositiveDeltaNdvi / 0.10) * 45);

      document.getElementById('kpi-lst-crit').innerText = meanCrit.toFixed(2).replace('.', ',') + ' °C';
      document.getElementById('kpi-delta-crit').innerText = (deltaCrit >= 0 ? '+' : '') + deltaCrit.toFixed(2).replace('.', ',') + ' °C';
      document.getElementById('kpi-delta-crit').className = 'kpi-val ' + (deltaCrit <= 0 ? 'val-cool' : 'val-hot');
      document.getElementById('kpi-count-crit').innerText = countRemainingCrit + ' / 82';
      document.getElementById('kpi-count-crit').className = 'kpi-val ' + (countRemainingCrit === 0 ? 'val-cool' : 'val-hot');
      document.getElementById('kpi-trees').innerText = estTrees.toLocaleString('pt-BR');
      document.getElementById('kpi-lst-all').innerText = meanAll.toFixed(2).replace('.', ',') + ' °C';
      document.getElementById('kpi-refugios').innerText = countRefugios;
    }}

    function setBrushMode(mode) {{
      brushMode = mode;
      document.getElementById('btn-mode-plant').className = mode === 'plant' ? 'active-tool' : '';
      document.getElementById('btn-mode-cut').className = mode === 'cut' ? 'active-cut' : '';
      brushCircle.setStyle({{
        color: mode === 'plant' ? '#22c55e' : '#ef4444',
        fillColor: mode === 'plant' ? '#22c55e' : '#ef4444'
      }});
      updateBrushLabels();
    }}

    function updateBrushLabels() {{
      const d = parseFloat(document.getElementById('slider-ndvi').value);
      const r = parseInt(document.getElementById('slider-radius').value);
      const sign = brushMode === 'plant' ? '+' : '-';
      document.getElementById('lbl-delta-ndvi').innerText = sign + d.toFixed(2).replace('.', ',');
      document.getElementById('lbl-radius').innerText = r + ' m';
      brushCircle.setRadius(r);
    }}

    function applyBrushAt(latlng) {{
      const delta = parseFloat(document.getElementById('slider-ndvi').value) * (brushMode === 'plant' ? 1 : -1);
      const radiusM = parseInt(document.getElementById('slider-radius').value);

      let changed = false;
      CELLS.forEach(c => {{
        const dist = map.distance(latlng, [c.lat, c.lon]);
        if (dist <= radiusM) {{
          // Decaimento suave do centro do pincel até a borda
          const weight = Math.max(0.35, 1.0 - (dist / (radiusM * 1.25)));
          const newNdvi = Math.max(0.05, Math.min(0.85, c.ndvi + delta * weight));
          const dNdvi = newNdvi - c.ndvi0;
          c.ndvi = newNdvi;
          c.lst = c.lst0 + SLOPE_OLS * dNdvi;
          changed = true;
        }}
      }});

      if (changed) {{
        if (heatLayer) {{
          heatLayer.setLatLngs(CELLS.map(c => [c.lat, c.lon, lstToIntensity(c.lst)]));
        }}
        rebuildHotspots();
        updateKPIs();
      }}
    }}

    let isDraggingBrush = false;
    map.on('mousemove', (e) => {{
      brushCircle.setLatLng(e.latlng);
      if (isDraggingBrush && e.originalEvent.shiftKey) {{
        applyBrushAt(e.latlng);
      }}
    }});
    map.on('click', (e) => {{
      applyBrushAt(e.latlng);
    }});
    map.on('mousedown', (e) => {{
      if (e.originalEvent.shiftKey) {{
        isDraggingBrush = true;
        map.dragging.disable();
        applyBrushAt(e.latlng);
      }}
    }});
    map.on('mouseup', () => {{
      if (isDraggingBrush) {{
        isDraggingBrush = false;
        map.dragging.enable();
      }}
    }});

    function applyScenario(code) {{
      CELLS.forEach(c => {{
        let targetNdvi = c.ndvi0;
        if (code === 'tobe1' && c.isInitialCrit) targetNdvi = Math.min(0.85, c.ndvi0 + 0.05);
        else if (code === 'tobe2' && c.isInitialCrit) targetNdvi = Math.min(0.85, c.ndvi0 + 0.10);
        else if (code === 'tobe3' && c.isInitialCrit) targetNdvi = Math.min(0.85, c.ndvi0 + 0.20);
        else if (code === 'hipa2' && c.ndvi0 >= 0.35) targetNdvi = Math.max(0.05, c.ndvi0 - 0.10);
        else if (code === 'hipa3' && c.ndvi0 >= 0.35) targetNdvi = Math.max(0.05, c.ndvi0 - 0.20);

        c.ndvi = targetNdvi;
        c.lst = c.lst0 + SLOPE_OLS * (c.ndvi - c.ndvi0);
      }});
      if (heatLayer) {{
        heatLayer.setLatLngs(CELLS.map(c => [c.lat, c.lon, lstToIntensity(c.lst)]));
      }}
      rebuildHotspots();
      updateKPIs();
    }}

    function toggleLayers() {{
      if (document.getElementById('chk-heatmap').checked) {{
        if (heatLayer && !map.hasLayer(heatLayer)) heatLayer.addTo(map);
      }} else {{
        if (heatLayer && map.hasLayer(heatLayer)) map.removeLayer(heatLayer);
      }}
      rebuildHotspots();
    }}

    // Inicializar
    rebuildHeatLayer();
    rebuildHotspots();
    updateKPIs();
  </script>
</body>
</html>
"""

    out_html = MAPAS_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html"
    out_html.write_text(html_content, encoding="utf-8")
    (BASE_DIR / "Simulador_Interativo_Arborizacao_Curitiba.html").write_text(html_content, encoding="utf-8")
    print(f"Simulador interativo salvo em: {out_html}")


if __name__ == "__main__":
    main()

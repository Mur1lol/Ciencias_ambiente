"""
1. Baixa os limites oficiais dos bairros de Curitiba (admin_level=10) via Overpass API (OpenStreetMap / IPPUC)
   na região central e entorno (-25.468, -49.318 a -25.390, -49.228) e converte as relações em polígonos GeoJSON limpos.
2. Baixa um mosaico leve (zoom 14, ~42 tiles) do Esri World Imagery (Satélite) da região central de Curitiba
   para usar tanto na figura estática estilo INMET/Climatempo quanto como fundo garantido sem API Key no simulador!
"""

import io
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def stitch_ways_to_rings(members):
    """Une segmentos (ways) de uma relação OSM multipolygon/boundary em anéis fechados."""
    outer_segments = []
    for m in members:
        if m.get("type") == "way" and m.get("role", "outer") in ("outer", ""):
            geom = m.get("geometry", [])
            if len(geom) >= 2:
                pts = [(round(p["lon"], 6), round(p["lat"], 6)) for p in geom]
                outer_segments.append(pts)

    rings = []
    while outer_segments:
        current = list(outer_segments.pop(0))
        changed = True
        while changed:
            changed = False
            if math.hypot(current[0][0] - current[-1][0], current[0][1] - current[-1][1]) < 1e-5 and len(current) >= 4:
                break
            for i, seg in enumerate(outer_segments):
                if math.hypot(current[-1][0] - seg[0][0], current[-1][1] - seg[0][1]) < 1e-4:
                    current.extend(seg[1:])
                    outer_segments.pop(i)
                    changed = True
                    break
                elif math.hypot(current[-1][0] - seg[-1][0], current[-1][1] - seg[-1][1]) < 1e-4:
                    current.extend(reversed(seg[:-1]))
                    outer_segments.pop(i)
                    changed = True
                    break
                elif math.hypot(current[0][0] - seg[-1][0], current[0][1] - seg[-1][1]) < 1e-4:
                    current = list(seg[:-1]) + current
                    outer_segments.pop(i)
                    changed = True
                    break
                elif math.hypot(current[0][0] - seg[0][0], current[0][1] - seg[0][1]) < 1e-4:
                    current = list(reversed(seg[1:])) + current
                    outer_segments.pop(i)
                    changed = True
                    break
        if current[0] != current[-1]:
            current.append(current[0])
        if len(current) >= 4:
            rings.append(current)
    return rings


def deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def main():
    print("1. Buscando limites dos bairros de Curitiba no Overpass API...")
    query = """
    [out:json][timeout:40];
    (
      relation["boundary"="administrative"]["admin_level"="10"](-25.475,-49.325,-25.385,-49.220);
    );
    out geom;
    """
    req = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        data=("data=" + urllib.parse.quote(query)).encode("utf-8"),
        headers={"User-Agent": "UTFPR-CienciasAmbiente-Curitiba/1.0"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    features = []
    seen_names = set()
    for el in raw.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name", "").strip()
        if not name or name in seen_names:
            continue
        rings = stitch_ways_to_rings(el.get("members", []))
        if not rings:
            continue
        seen_names.add(name)
        # Escolher o maior anel como polígono principal do bairro
        rings.sort(key=lambda r: len(r), reverse=True)
        if len(rings) == 1:
            geom = {"type": "Polygon", "coordinates": [rings[0]]}
        else:
            geom = {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}
        features.append({
            "type": "Feature",
            "properties": {"nome": name, "osm_id": el.get("id")},
            "geometry": geom,
        })

    print(f"Total de bairros extraídos com sucesso: {len(features)}")
    print("Bairros:", sorted([f["properties"]["nome"] for f in features]))

    gj_bairros = {"type": "FeatureCollection", "features": features}
    with open(DATA_DIR / "bairros_curitiba_centro.geojson", "w", encoding="utf-8") as f:
        json.dump(gj_bairros, f, ensure_ascii=False, indent=2)

    print("2. Baixando mosaico de satélite Esri World Imagery (zoom 14) para fundo offline sem API Key...")
    zoom = 14
    x_min, y_min = deg2num(-25.388, -49.322, zoom)
    x_max, y_max = deg2num(-25.470, -49.224, zoom)

    nx = x_max - x_min + 1
    ny = y_max - y_min + 1
    mosaic = Image.new("RGB", (nx * 256, ny * 256))

    for ix, tx in enumerate(range(x_min, x_max + 1)):
        for iy, ty in enumerate(range(y_min, y_max + 1)):
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
            r_tile = urllib.request.Request(url, headers={"User-Agent": "UTFPR-CienciasAmbiente/1.0"})
            with urllib.request.urlopen(r_tile, timeout=15) as resp_t:
                tile_img = Image.open(io.BytesIO(resp_t.read())).convert("RGB")
                mosaic.paste(tile_img, (ix * 256, iy * 256))

    north_lat, west_lon = num2deg(x_min, y_min, zoom)
    south_lat, east_lon = num2deg(x_max + 1, y_max + 1, zoom)

    mosaic_path = DATA_DIR / "satelite_curitiba_z14.jpg"
    mosaic.save(mosaic_path, quality=88)
    bounds_meta = {
        "north": north_lat,
        "south": south_lat,
        "west": west_lon,
        "east": east_lon,
        "width": mosaic.width,
        "height": mosaic.height,
    }
    with open(DATA_DIR / "satelite_curitiba_bounds.json", "w", encoding="utf-8") as f:
        json.dump(bounds_meta, f, indent=2)
    print(f"Mosaico de satélite salvo ({mosaic.width}x{mosaic.height}) com bounds: {bounds_meta}")


if __name__ == "__main__":
    main()

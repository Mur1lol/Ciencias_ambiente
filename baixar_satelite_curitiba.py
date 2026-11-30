import io
import json
import math
import urllib.request
from pathlib import Path
from PIL import Image

OUT_DIR = Path("resultados/canva_slides_100m")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def main():
    zoom = 15
    lon_min, lon_max = -49.3080, -49.2385
    lat_min, lat_max = -25.4590, -25.3975

    x0, y0 = deg2num(lat_max, lon_min, zoom)
    x1, y1 = deg2num(lat_min, lon_max, zoom)

    nx = x1 - x0 + 1
    ny = y1 - y0 + 1
    print(f"Baixando mosaico de satélite zoom {zoom}: {nx}x{ny} = {nx * ny} tiles...")

    mosaic = Image.new("RGB", (nx * 256, ny * 256))
    headers = {"User-Agent": "UTFPR-CienciasAmbiente-CuritibaUHI/1.0"}

    for ix, tx in enumerate(range(x0, x1 + 1)):
        for iy, ty in enumerate(range(y0, y1 + 1)):
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                tile_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
            mosaic.paste(tile_img, (ix * 256, iy * 256))

    lat_top, lon_left = num2deg(x0, y0, zoom)
    lat_bottom, lon_right = num2deg(x1 + 1, y1 + 1, zoom)

    out_png = OUT_DIR / "curitiba_satelite_basemap.png"
    mosaic.save(out_png, optimize=True)

    meta = {
        "zoom": zoom,
        "extent_lon_lat": [lon_left, lon_right, lat_bottom, lat_top],
        "width_px": mosaic.width,
        "height_px": mosaic.height,
        "attribution": "Esri, Maxar, Earthstar Geographics",
    }
    with open(OUT_DIR / "curitiba_satelite_extent.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Mosaico salvo com sucesso:", out_png, meta)


if __name__ == "__main__":
    main()

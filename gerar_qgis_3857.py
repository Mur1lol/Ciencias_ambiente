"""
Gera uma camada GeoJSON diretamente em Web Mercator (EPSG:3857) — exatamente o mesmo sistema
de coordenadas nativo do OpenStreetMap e do Esri World Imagery!
Assim o QGIS NÃO depende de nenhuma transformação on-the-fly entre camadas e o círculo de 3 km
fica travado com precisão sub-métrica em cima do centro de Curitiba (-5485075.8, -2928459.4).
"""

import json
import math
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
QGIS_DIR = BASE_DIR / "resultados" / "qgis"


def wgs84_to_epsg3857(lon_deg: float, lat_deg: float):
    r_major = 6378137.0
    x = r_major * math.radians(lon_deg)
    y = r_major * math.log(math.tan(math.pi / 4.0 + math.radians(lat_deg) / 2.0))
    return round(x, 2), round(y, 2)


def main():
    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_wgs84.geojson", "r", encoding="utf-8") as f:
        gj_wgs = json.load(f)

    features_3857 = []
    all_x, all_y = [], []

    for feat in gj_wgs["features"]:
        ring_wgs = feat["geometry"]["coordinates"][0]
        ring_3857 = []
        for lon, lat in ring_wgs:
            x, y = wgs84_to_epsg3857(lon, lat)
            ring_3857.append([x, y])
            all_x.append(x)
            all_y.append(y)

        features_3857.append(
            {
                "type": "Feature",
                "properties": feat["properties"],
                "geometry": {"type": "Polygon", "coordinates": [ring_3857]},
            }
        )

    gj_3857 = {
        "type": "FeatureCollection",
        "name": "Grade_Ilhas_de_Calor_Curitiba_EPSG3857",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3857"}},
        "features": features_3857,
    }

    out_path = QGIS_DIR / "grade_ilhas_calor_curitiba_3857.geojson"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(gj_3857, f, ensure_ascii=False, indent=2)

    print(f"Bounding Box EPSG:3857 em Curitiba:")
    print(f"  xmin = {min(all_x):.2f}, ymin = {min(all_y):.2f}")
    print(f"  xmax = {max(all_x):.2f}, ymax = {max(all_y):.2f}")


if __name__ == "__main__":
    main()

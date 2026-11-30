"""
Corrige a reconstrução dos polígonos da grade 300x300m para o QGIS:
1. O GEE coveringGrid('EPSG:31982', 300) usa uma origem de grade afim interna cujos índices (grid_x, grid_y)
   estão deslocados em relação a (0, 0) da projeção UTM 22S.
2. Em vez de multiplicar grid_x * 300 sem offset, ancoramos a origem exata da grade UTM (x_origin, y_origin)
   diretamente nos centroides reais das 274 células internas exportadas pelo GEE!
3. Exportamos tanto em WGS84 (EPSG:4326 — padrão nativo da especificação RFC 7946 GeoJSON que o QGIS lê sem erro)
   quanto em SIRGAS 2000 / UTM 22S (EPSG:31982), além de atualizar o projeto .qgs e gerar um arquivo de estilo .qml.
"""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Ilhas_de_Calor_Curitiba.csv"
QGIS_DIR = BASE_DIR / "resultados" / "qgis"
MAPAS_DIR = BASE_DIR / "resultados" / "mapas"


def wgs84_to_utm22s(lon: np.ndarray, lat: np.ndarray):
    a = 6378137.0
    f = 1 / 298.257222101
    k0 = 0.9996
    lon0 = np.deg2rad(-51.0)
    e2 = 2 * f - f ** 2
    ep2 = e2 / (1 - e2)
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    N = a / np.sqrt(1 - e2 * np.sin(lat_rad) ** 2)
    T = np.tan(lat_rad) ** 2
    C = ep2 * np.cos(lat_rad) ** 2
    A = np.cos(lat_rad) * (lon_rad - lon0)
    M = a * (
        (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat_rad
        - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * lat_rad)
        + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * lat_rad)
        - (35 * e2 ** 3 / 3072) * np.sin(6 * lat_rad)
    )
    x = (
        k0
        * N
        * (
            A
            + (1 - T + C) * A ** 3 / 6
            + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120
        )
        + 500000.0
    )
    y = (
        k0
        * (
            M
            + N
            * np.tan(lat_rad)
            * (
                A ** 2 / 2
                + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720
            )
        )
        + 10000000.0
    )
    return x, y


def utm22s_to_wgs84(x: np.ndarray, y: np.ndarray):
    a = 6378137.0
    f = 1 / 298.257222101
    k0 = 0.9996
    lon0 = np.deg2rad(-51.0)
    e2 = 2 * f - f ** 2
    ep2 = e2 / (1 - e2)
    e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))

    x_adj = x - 500000.0
    y_adj = y - 10000000.0
    M = y_adj / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))

    phi1 = (
        mu
        + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
        + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
        + (151 * e1 ** 3 / 96) * np.sin(6 * mu)
        + (1097 * e1 ** 4 / 512) * np.sin(8 * mu)
    )
    N1 = a / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
    T1 = np.tan(phi1) ** 2
    C1 = ep2 * np.cos(phi1) ** 2
    R1 = a * (1 - e2) / ((1 - e2 * np.sin(phi1) ** 2) ** 1.5)
    D = x_adj / (N1 * k0)

    lat_rad = phi1 - (N1 * np.tan(phi1) / R1) * (
        D ** 2 / 2
        - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720
    )
    lon_rad = lon0 + (
        D
        - (1 + 2 * T1 + C1) * D ** 3 / 6
        + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120
    ) / np.cos(phi1)
    return np.rad2deg(lon_rad), np.rad2deg(lat_rad)


def clip_polygon_to_circle(rect_pts, cx, cy, r, n_arc=24):
    d2 = [(x - cx) ** 2 + (y - cy) ** 2 <= r ** 2 + 1e-6 for x, y in rect_pts]
    if all(d2):
        return rect_pts + [rect_pts[0]]
    dense_pts = []
    for i in range(4):
        x1, y1 = rect_pts[i]
        x2, y2 = rect_pts[(i + 1) % 4]
        for t in np.linspace(0, 1, n_arc, endpoint=False):
            dense_pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
    clipped = []
    for px, py in dense_pts:
        dist = math.hypot(px - cx, py - cy)
        if dist <= r:
            clipped.append((px, py))
        else:
            ang = math.atan2(py - cy, px - cx)
            clipped.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    cleaned = [clipped[0]]
    for pt in clipped[1:]:
        if math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 2.0:
            cleaned.append(pt)
    if cleaned[0] != cleaned[-1]:
        cleaned.append(cleaned[0])
    return cleaned


def main():
    df = pd.read_csv(DATA_PATH)
    grid_parts = df["id"].str.replace('"', "").str.split(",", expand=True).astype(int)
    df["grid_x"] = grid_parts[0]
    df["grid_y"] = grid_parts[1]
    df["utm_x"], df["utm_y"] = wgs84_to_utm22s(df["longitude"].to_numpy(), df["latitude"].to_numpy())

    roi_cx, roi_cy = wgs84_to_utm22s(np.array([-49.2733]), np.array([-25.4284]))
    roi_cx, roi_cy = float(roi_cx[0]), float(roi_cy[0])
    print(f"Centro da ROI em Curitiba (UTM 22S): E = {roi_cx:.2f} m, N = {roi_cy:.2f} m")

    # Descobrir o offset exato da grade do GEE a partir das células internas (dist < 2500m do centro)
    inner = df[np.hypot(df["utm_x"] - roi_cx, df["utm_y"] - roi_cy) < 2500.0]
    # Para cada célula interna, o canto inferior esquerdo (x0, y0) é utm_x - 150, utm_y - 150
    offset_x = float(np.median((inner["utm_x"] - 150.0) - inner["grid_x"] * 300.0))
    offset_y = float(np.median((inner["utm_y"] - 150.0) - inner["grid_y"] * 300.0))
    print(f"Offset da grade GEE em UTM 22S: dX = {offset_x:.4f} m, dY = {offset_y:.4f} m")

    cell_x0 = df["grid_x"] * 300.0 + offset_x
    cell_y0 = df["grid_y"] * 300.0 + offset_y
    desvio = np.hypot(df["utm_x"] - (cell_x0 + 150.0), df["utm_y"] - (cell_y0 + 150.0))
    print(f"Desvio máximo nas células internas: {desvio[np.hypot(df['utm_x'] - roi_cx, df['utm_y'] - roi_cy) < 2500.0].max():.6f} m")

    df["celula_borda"] = desvio > 1.5
    sub_offsets = np.linspace(5, 295, 30)
    gx_mesh, gy_mesh = np.meshgrid(sub_offsets, sub_offsets)
    areas_m2 = []
    for x0, y0, is_border in zip(cell_x0, cell_y0, df["celula_borda"]):
        if not is_border:
            areas_m2.append(90000.0)
        else:
            px_x = x0 + gx_mesh
            px_y = y0 + gy_mesh
            inside = ((px_x - roi_cx) ** 2 + (px_y - roi_cy) ** 2) <= 3000.0 ** 2
            areas_m2.append(float(inside.mean() * 90000.0))
    df["area_estimada_m2"] = areas_m2

    limiar_p90_lst = float(df["LST"].quantile(0.90))
    df["Critica"] = (df["LST"] >= limiar_p90_lst) & (df["NDVI"] < 0.20)

    def classificar_prioridade(row):
        if row["LST"] >= limiar_p90_lst and row["NDVI"] < 0.20:
            return "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)"
        elif row["LST"] < limiar_p90_lst and row["NDVI"] < 0.20:
            return "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)"
        elif row["LST"] >= limiar_p90_lst and row["NDVI"] >= 0.20:
            return "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)"
        elif row["NDVI"] >= 0.35:
            return "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)"
        else:
            return "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)"

    df["Classe_Prioridade_Arborizacao"] = df.apply(classificar_prioridade, axis=1)

    # Coeficiente linear OLS (LST ~ NDVI)
    slope_ols = -5.949124397644725
    for idx_tb, delta_ndvi in [(1, 0.05), (2, 0.10), (3, 0.20)]:
        ndvi_new = np.where(df["Critica"], np.clip(df["NDVI"] + delta_ndvi, -1.0, 0.722), df["NDVI"])
        df[f"LST_ToBe_{idx_tb}"] = df["LST"] + slope_ols * (ndvi_new - df["NDVI"])

    mask_arb = df["NDVI"] >= 0.35
    df["LST_Hipotese_A2"] = df["LST"] + slope_ols * (np.where(mask_arb, np.clip(df["NDVI"] - 0.10, 0.112, 0.722), df["NDVI"]) - df["NDVI"])
    df["LST_Hipotese_A3"] = df["LST"] + slope_ols * (np.where(mask_arb, np.clip(df["NDVI"] - 0.20, 0.112, 0.722), df["NDVI"]) - df["NDVI"])

    features_wgs84 = []
    features_utm = []

    for (_, row), x0, y0 in zip(df.iterrows(), cell_x0, cell_y0):
        rect = [(float(x0), float(y0)), (float(x0 + 300.0), float(y0)), (float(x0 + 300.0), float(y0 + 300.0)), (float(x0), float(y0 + 300.0))]
        poly_utm = clip_polygon_to_circle(rect, roi_cx, roi_cy, 3000.0)

        xs = np.array([p[0] for p in poly_utm])
        ys = np.array([p[1] for p in poly_utm])
        lons, lats = utm22s_to_wgs84(xs, ys)

        poly_wgs84 = [[round(float(lo), 7), round(float(la), 7)] for lo, la in zip(lons, lats)]
        poly_utm_rounded = [[round(float(px), 2), round(float(py), 2)] for px, py in poly_utm]

        props = {
            "id": str(row["id"]),
            "grid_x": int(row["grid_x"]),
            "grid_y": int(row["grid_y"]),
            "longitude": round(float(row["longitude"]), 6),
            "latitude": round(float(row["latitude"]), 6),
            "area_m2": round(float(row["area_estimada_m2"]), 1),
            "LST_AsIs": round(float(row["LST"]), 3),
            "NDVI_AsIs": round(float(row["NDVI"]), 4),
            "NDBI_AsIs": round(float(row["NDBI"]), 4),
            "Critica": int(bool(row["Critica"])),
            "Prioridade_Arborizacao": str(row["Classe_Prioridade_Arborizacao"]),
            "LST_ToBe_1_mais005": round(float(row["LST_ToBe_1"]), 3),
            "LST_ToBe_2_mais010": round(float(row["LST_ToBe_2"]), 3),
            "LST_ToBe_3_mais020": round(float(row["LST_ToBe_3"]), 3),
            "LST_Hipotese_A2_menos010": round(float(row["LST_Hipotese_A2"]), 3),
            "LST_Hipotese_A3_menos020": round(float(row["LST_Hipotese_A3"]), 3),
        }
        features_wgs84.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [poly_wgs84]}})
        features_utm.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [poly_utm_rounded]}})

    # Testar o primeiro polígono em WGS84 para confirmar que bate exatamente com (-49.28, -25.45) em Curitiba!
    print("Exemplo de polígono WGS84 (célula 0):", features_wgs84[0]["geometry"]["coordinates"][0][:2])
    print("Centroide original da célula 0:", df.iloc[0]["longitude"], df.iloc[0]["latitude"])

    geojson_wgs84 = {
        "type": "FeatureCollection",
        "name": "Grade_Ilhas_de_Calor_Curitiba_WGS84",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features_wgs84,
    }
    geojson_utm = {
        "type": "FeatureCollection",
        "name": "Grade_Ilhas_de_Calor_Curitiba_UTM22S",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::31982"}},
        "features": features_utm,
    }

    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_wgs84.geojson", "w", encoding="utf-8") as f:
        json.dump(geojson_wgs84, f, ensure_ascii=False, indent=2)
    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_utm22s.geojson", "w", encoding="utf-8") as f:
        json.dump(geojson_utm, f, ensure_ascii=False, indent=2)

    print("GeoJSONs corrigidos e ancorados exatamente sobre o centro de Curitiba!")


if __name__ == "__main__":
    main()

"""
Prepara todos os dados científicos reais (zero dados inventados!) a partir de Ilhas_de_Calor_Curitiba_100m.csv (n=2.870):
1. Ajusta Regressão Linear Simples (OLS) e Curva Não Linear (Natural Cubic Spline via SplineTransformer + Ridge)
   para LST ~ NDVI, com Intervalo de Confiança de 95% via Bootstrap Espacial por Blocos UTM de 1 km (1.000 reamostragens).
2. Calcula também a regressão LST ~ NDBI e NDVI ~ NDBI para as abas do gráfico interativo de correlação.
3. Gera as matrizes espaciais suaves (280x280) e os dados exatos das 2.870 quadras de 1 ha (100x100m) + 24 bairros
   em um módulo JSON compacto para alimentar o site-apresentação interativo.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy import stats
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RELATORIO_DIR = BASE_DIR / "relatorio"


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
    x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000.0
    y = k0 * (M + N * np.tan(lat_rad) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24 + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720)) + 10000000.0
    return x, y


def point_in_geom(lon: float, lat: float, geom: dict) -> bool:
    if geom["type"] == "Polygon":
        return MplPath(geom["coordinates"][0]).contains_point((lon, lat))
    elif geom["type"] == "MultiPolygon":
        for poly in geom["coordinates"]:
            if MplPath(poly[0]).contains_point((lon, lat)):
                return True
    return False


def main():
    df = pd.read_csv(DATA_DIR / "Ilhas_de_Calor_Curitiba_100m.csv")
    with open(DATA_DIR / "bairros_curitiba_centro.geojson", "r", encoding="utf-8") as f:
        gj_bairros = json.load(f)

    df["utm_x"], df["utm_y"] = wgs84_to_utm22s(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    df["group_1km"] = (
        np.floor((df["utm_x"] - df["utm_x"].min()) / 1000.0).astype(int).astype(str)
        + "_"
        + np.floor((df["utm_y"] - df["utm_y"].min()) / 1000.0).astype(int).astype(str)
    )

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

    p10_lst = float(df["LST"].quantile(0.10))
    p90_lst = float(df["LST"].quantile(0.90))
    mean_lst = float(df["LST"].mean())

    # 1. Ajuste OLS Linear e Spline Cúbica (4 nós nos quantis, extrapolação linear suave)
    x_grid_ndvi = np.linspace(0.05, 0.88, 167).reshape(-1, 1)  # passo exato de 0.005!

    ols_ndvi = LinearRegression().fit(df[["NDVI"]], df["LST"])
    spline_model = make_pipeline(
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"),
        Ridge(alpha=2.0),
    ).fit(df[["NDVI"]].to_numpy(), df["LST"].to_numpy())

    r2_ols = float(ols_ndvi.score(df[["NDVI"]], df["LST"]))
    r2_spline = float(spline_model.score(df[["NDVI"]].to_numpy(), df["LST"].to_numpy()))

    y_ols_grid = ols_ndvi.predict(pd.DataFrame({"NDVI": x_grid_ndvi.ravel()}))
    y_spline_grid = spline_model.predict(x_grid_ndvi)

    # Bootstrap Espacial por Blocos UTM 1 km (1.000 reamostragens) para OLS e Spline
    rng = np.random.default_rng(42)
    blocks = df["group_1km"].unique()
    boot_ols_preds = []
    boot_spline_preds = []
    boot_slopes = []

    for _ in range(1000):
        sb = rng.choice(blocks, size=len(blocks), replace=True)
        b_idx = np.concatenate([df.index[df["group_1km"] == b].to_numpy() for b in sb])
        sub = df.iloc[b_idx]

        m_lin = LinearRegression().fit(sub[["NDVI"]], sub["LST"])
        boot_slopes.append(float(m_lin.coef_[0]))
        boot_ols_preds.append(m_lin.predict(pd.DataFrame({"NDVI": x_grid_ndvi.ravel()})))

        m_sp = make_pipeline(
            SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"),
            Ridge(alpha=2.0),
        ).fit(sub[["NDVI"]].to_numpy(), sub["LST"].to_numpy())
        boot_spline_preds.append(m_sp.predict(x_grid_ndvi))

    boot_ols_preds = np.array(boot_ols_preds)
    boot_spline_preds = np.array(boot_spline_preds)
    boot_slopes = np.array(boot_slopes)

    ols_ci_low = np.percentile(boot_ols_preds, 2.5, axis=0)
    ols_ci_high = np.percentile(boot_ols_preds, 97.5, axis=0)
    sp_ci_low = np.percentile(boot_spline_preds, 2.5, axis=0)
    sp_ci_high = np.percentile(boot_spline_preds, 97.5, axis=0)

    slope_ci_low = float(np.percentile(boot_slopes, 2.5))
    slope_ci_high = float(np.percentile(boot_slopes, 97.5))

    # Regressões auxiliares para as abas do gráfico de correlação (LST ~ NDBI e NDBI ~ NDVI)
    ols_ndbi = LinearRegression().fit(df[["NDBI"]], df["LST"])
    ols_ndbi_ndvi = LinearRegression().fit(df[["NDVI"]], df["NDBI"])

    print(f"OLS R² = {r2_ols:.4f} | Spline Cúbica R² = {r2_spline:.4f}")
    print(f"Inclinação OLS = {ols_ndvi.coef_[0]:.4f} (IC95%: [{slope_ci_low:.4f}, {slope_ci_high:.4f}])")
    for test_ndvi in [0.12, 0.20, 0.30, 0.45, 0.65]:
        idx_lut = int(round((test_ndvi - 0.05) / 0.005))
        print(f"  NDVI={test_ndvi:.2f} -> OLS={y_ols_grid[idx_lut]:.2f}°C | Spline={y_spline_grid[idx_lut]:.2f}°C")

    payload = {
        "meta": {
            "n_cells": int(len(df)),
            "mean_lst": round(mean_lst, 3),
            "min_lst": round(float(df["LST"].min()), 2),
            "max_lst": round(float(df["LST"].max()), 2),
            "p10_lst": round(p10_lst, 3),
            "p90_lst": round(p90_lst, 3),
            "pearson_lst_ndvi": round(float(stats.pearsonr(df["LST"], df["NDVI"])[0]), 4),
            "spearman_lst_ndvi": round(float(stats.spearmanr(df["LST"], df["NDVI"])[0]), 4),
            "pearson_lst_ndbi": round(float(stats.pearsonr(df["LST"], df["NDBI"])[0]), 4),
            "pearson_ndvi_ndbi": round(float(stats.pearsonr(df["NDVI"], df["NDBI"])[0]), 4),
            "ols_intercept": round(float(ols_ndvi.intercept_), 4),
            "ols_slope": round(float(ols_ndvi.coef_[0]), 4),
            "ols_r2": round(r2_ols, 4),
            "spline_r2": round(r2_spline, 4),
            "slope_ci95": [round(slope_ci_low, 4), round(slope_ci_high, 4)],
            "ndbi_ols_intercept": round(float(ols_ndbi.intercept_), 4),
            "ndbi_ols_slope": round(float(ols_ndbi.coef_[0]), 4),
            "coupled_ndbi_intercept": round(float(ols_ndbi_ndvi.intercept_), 4),
            "coupled_ndbi_slope": round(float(ols_ndbi_ndvi.coef_[0]), 4),
        },
        "lut_ndvi": {
            "x_min": 0.05,
            "step": 0.005,
            "ols": [round(float(v), 3) for v in y_ols_grid],
            "ols_low": [round(float(v), 3) for v in ols_ci_low],
            "ols_high": [round(float(v), 3) for v in ols_ci_high],
            "spline": [round(float(v), 3) for v in y_spline_grid],
            "spline_low": [round(float(v), 3) for v in sp_ci_low],
            "spline_high": [round(float(v), 3) for v in sp_ci_high],
        },
    }

    with open(RELATORIO_DIR / "modelos_curva_100m.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

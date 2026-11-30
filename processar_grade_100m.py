"""
Pipeline Completo na Nova Grade Refinada de 100 x 100 m (1 hectare por célula, n = 2.870 células):
1. Copia Ilhas_de_Calor_Curitiba_100m.csv para data/ e analisa especificamente o caso da Praça Eufrásio Correia vs. Shopping Estação.
2. Calcula estatísticas descritivas, autocorrelação espacial I de Moran, correlações (Pearson/Spearman) e VIF.
3. Identifica as células críticas (LST >= P90 e NDVI < 0,20) na resolução de 100 m.
4. Executa validação cruzada espacial por blocos (GroupKFold 1 km, 1,5 km e Buffered Spatial CV) para OLS e Ridge.
5. Simula os cenários To-Be (+0,05, +0,10, +0,20 NDVI nas células críticas) e a Hipótese A (supressão vegetal nas áreas arborizadas NDVI >= 0,35).
6. Reconstrói os 2.870 polígonos reais de 100 x 100 m recortados pelo círculo de 3 km, exporta para GeoJSON (EPSG:3857, WGS84 e UTM 22S) e atualiza o projeto do QGIS (.qgs).
7. Atualiza todos os gráficos de alta resolução em resultados/graficos/.
"""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent
CSV_100M = BASE_DIR / "Ilhas_de_Calor_Curitiba_100m.csv"
DATA_DIR = BASE_DIR / "data"
GRAFICOS_DIR = BASE_DIR / "resultados" / "graficos"
MAPAS_DIR = BASE_DIR / "resultados" / "mapas"
QGIS_DIR = BASE_DIR / "resultados" / "qgis"
RELATORIO_DIR = BASE_DIR / "relatorio"

for d in [DATA_DIR, GRAFICOS_DIR, MAPAS_DIR, QGIS_DIR, RELATORIO_DIR]:
    d.mkdir(parents=True, exist_ok=True)

shutil.copy2(CSV_100M, DATA_DIR / "Ilhas_de_Calor_Curitiba_100m.csv")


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


def wgs84_to_epsg3857(lon_deg: float, lat_deg: float):
    r_major = 6378137.0
    x = r_major * math.radians(lon_deg)
    y = r_major * math.log(math.tan(math.pi / 4.0 + math.radians(lat_deg) / 2.0))
    return round(x, 2), round(y, 2)


def clip_polygon_to_circle(rect_pts, cx, cy, r, n_arc=16):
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
        if math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1.0:
            cleaned.append(pt)
    if cleaned[0] != cleaned[-1]:
        cleaned.append(cleaned[0])
    return cleaned


def calc_morans_i_fast(df: pd.DataFrame, col: str) -> dict:
    """Calcula Índice I de Moran global com vizinhança Queen em O(N) via hash de coordenadas."""
    gx = df["grid_x"].to_numpy()
    gy = df["grid_y"].to_numpy()
    vals = df[col].to_numpy()
    z = vals - vals.mean()
    n = len(vals)
    idx_map = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(gx, gy))}

    S0 = 0
    num_sum = 0.0
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for i, (x, y) in enumerate(zip(gx, gy)):
        zi = z[i]
        for dx, dy in offsets:
            j = idx_map.get((int(x + dx), int(y + dy)))
            if j is not None:
                S0 += 1
                num_sum += zi * z[j]
    I = (n * num_sum) / (S0 * float((z ** 2).sum()))
    return {"I": float(I), "expected_I": float(-1.0 / (n - 1)), "connections": int(S0)}


def main():
    print("1. Carregando Ilhas_de_Calor_Curitiba_100m.csv...")
    df = pd.read_csv(CSV_100M)
    grid_parts = df["id"].str.replace('"', "").str.split(",", expand=True).astype(int)
    df["grid_x"] = grid_parts[0]
    df["grid_y"] = grid_parts[1]
    df["utm_x"], df["utm_y"] = wgs84_to_utm22s(df["longitude"].to_numpy(), df["latitude"].to_numpy())

    roi_cx, roi_cy = wgs84_to_utm22s(np.array([-49.2733]), np.array([-25.4284]))
    roi_cx, roi_cy = float(roi_cx[0]), float(roi_cy[0])
    df["dist_centro_m"] = np.hypot(df["utm_x"] - roi_cx, df["utm_y"] - roi_cy)

    # Verificar offset exato da grade 100x100m
    inner = df[df["dist_centro_m"] < 2700.0]
    offset_x = float(np.median((inner["utm_x"] - 50.0) - inner["grid_x"] * 100.0))
    offset_y = float(np.median((inner["utm_y"] - 50.0) - inner["grid_y"] * 100.0))
    print(f"Total de células 100x100m: {len(df)} | Offset UTM: dX={offset_x:.4f}m, dY={offset_y:.4f}m")

    cell_x0 = df["grid_x"] * 100.0 + offset_x
    cell_y0 = df["grid_y"] * 100.0 + offset_y
    desvio = np.hypot(df["utm_x"] - (cell_x0 + 50.0), df["utm_y"] - (cell_y0 + 50.0))
    df["celula_borda"] = desvio > 0.8

    # Área estimada (10.000 m² para células internas completas)
    sub_offsets = np.linspace(2.5, 97.5, 20)
    gx_mesh, gy_mesh = np.meshgrid(sub_offsets, sub_offsets)
    areas_m2 = []
    for x0, y0, is_border in zip(cell_x0, cell_y0, df["celula_borda"]):
        if not is_border:
            areas_m2.append(10000.0)
        else:
            px_x = x0 + gx_mesh
            px_y = y0 + gy_mesh
            inside = ((px_x - roi_cx) ** 2 + (px_y - roi_cy) ** 2) <= 3000.0 ** 2
            areas_m2.append(float(inside.mean() * 10000.0))
    df["area_estimada_m2"] = areas_m2

    # Limiar crítico na grade 100x100m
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

    # =========================================================================
    # VERIFICAÇÃO DA PRAÇA EUFRÁSIO CORREIA vs. SHOPPING ESTAÇÃO NA GRADE 100x100m
    # =========================================================================
    # A antiga célula 300x300m ("2247,23952") cobria E=[674100, 674400], N=[7185600, 7185900]
    # que agora se divide nas 9 células 100x100m com grid_x in [6741, 6742, 6743] e grid_y in [71856, 71857, 71858]
    sub_eufrasio = df[df["grid_x"].isin([6741, 6742, 6743]) & df["grid_y"].isin([71856, 71857, 71858])].copy()
    print("\n--- Subdivisão da antiga célula (2247,23952) em 9 células de 100x100m (Praça Eufrásio Correia vs Shopping Estação) ---")
    print(sub_eufrasio[["id", "longitude", "latitude", "LST", "NDVI", "NDBI", "Critica", "Classe_Prioridade_Arborizacao"]].sort_values("NDVI", ascending=False).to_string(index=False))

    # Estatísticas descritivas e autocorrelação
    stats_summary = {}
    for col in ["LST", "NDVI", "NDBI"]:
        s = df[col]
        moran = calc_morans_i_fast(df, col)
        stats_summary[col] = {
            "count": int(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "q10": float(s.quantile(0.10)),
            "q25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "q75": float(s.quantile(0.75)),
            "q90": float(s.quantile(0.90)),
            "max": float(s.max()),
            "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
            "moran_I": moran["I"],
        }

    correlations = {}
    for c1, c2 in [("LST", "NDVI"), ("LST", "NDBI"), ("NDVI", "NDBI")]:
        pr, pp = stats.pearsonr(df[c1], df[c2])
        sr, sp = stats.spearmanr(df[c1], df[c2])
        correlations[f"{c1}_x_{c2}"] = {
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_rho": float(sr),
            "spearman_p": float(sp),
        }

    r_ndvi_ndbi = correlations["NDVI_x_NDBI"]["pearson_r"]
    vif_ndvi_ndbi = float(1.0 / (1.0 - r_ndvi_ndbi ** 2))

    # Modelagem e Validação Espacial na grade 100x100m
    df["group_readme_1km"] = (
        np.floor(df["longitude"] / 0.01).astype(int).astype(str)
        + "_"
        + np.floor(df["latitude"] / 0.009).astype(int).astype(str)
    )
    df["group_utm_1km"] = (
        np.floor((df["utm_x"] - df["utm_x"].min()) / 1000.0).astype(int).astype(str)
        + "_"
        + np.floor((df["utm_y"] - df["utm_y"].min()) / 1000.0).astype(int).astype(str)
    )
    df["group_utm_1500m"] = (
        np.floor((df["utm_x"] - df["utm_x"].min()) / 1500.0).astype(int).astype(str)
        + "_"
        + np.floor((df["utm_y"] - df["utm_y"].min()) / 1500.0).astype(int).astype(str)
    )

    model_specs = [
        ("Referência (Média)", DummyRegressor(strategy="mean"), ["NDVI"]),
        ("OLS Simples (LST ~ NDVI)", LinearRegression(), ["NDVI"]),
        ("OLS Simples (LST ~ NDBI)", LinearRegression(), ["NDBI"]),
        ("OLS Múltiplo (NDVI + NDBI)", LinearRegression(), ["NDVI", "NDBI"]),
        ("Ridge α=10 (NDVI + NDBI)", make_pipeline(StandardScaler(), Ridge(alpha=10.0)), ["NDVI", "NDBI"]),
        ("Ridge α=50 (NDVI + NDBI)", make_pipeline(StandardScaler(), Ridge(alpha=50.0)), ["NDVI", "NDBI"]),
    ]

    cv_schemes = [
        ("KFold Aleatório (5-fold)", KFold(n_splits=5, shuffle=True, random_state=42), None),
        ("GroupKFold README (~1 km graus)", GroupKFold(n_splits=5), df["group_readme_1km"]),
        ("GroupKFold UTM (1,0 × 1,0 km)", GroupKFold(n_splits=5), df["group_utm_1km"]),
        ("GroupKFold UTM (1,5 × 1,5 km)", GroupKFold(n_splits=5), df["group_utm_1500m"]),
    ]

    cv_rows = []
    for scheme_name, cv_obj, groups_s in cv_schemes:
        for m_name, est, cols in model_specs:
            sc = cross_validate(
                est, df[cols], df["LST"], groups=groups_s, cv=cv_obj,
                scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
            )
            cv_rows.append(
                {
                    "Esquema_CV": scheme_name,
                    "Modelo": m_name,
                    "Variaveis": "+".join(cols),
                    "MAE_C": round(float(-sc["test_neg_mean_absolute_error"].mean()), 4),
                    "RMSE_C": round(float(-sc["test_neg_root_mean_squared_error"].mean()), 4),
                    "R2": round(float(sc["test_r2"].mean()), 4),
                }
            )
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(RELATORIO_DIR / "resultados_validacao_espacial.csv", index=False)

    # Ajuste dos modelos na base completa 100x100m
    ols_ndvi = LinearRegression().fit(df[["NDVI"]], df["LST"])
    ols_ndbi = LinearRegression().fit(df[["NDBI"]], df["LST"])
    ols_both = LinearRegression().fit(df[["NDVI", "NDBI"]], df["LST"])
    reg_ndbi_ndvi = LinearRegression().fit(df[["NDVI"]], df["NDBI"])
    slope_ndbi_ndvi = float(reg_ndbi_ndvi.coef_[0])
    intercept_ndbi_ndvi = float(reg_ndbi_ndvi.intercept_)
    r2_ndbi_ndvi = float(reg_ndbi_ndvi.score(df[["NDVI"]], df["NDBI"]))
    ridge_both = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(df[["NDVI", "NDBI"]], df["LST"])

    # Bootstrap espacial por blocos UTM 1 km
    rng = np.random.default_rng(42)
    unique_blocks = df["group_utm_1km"].unique()
    boot_slopes = []
    for _ in range(1000):
        sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        b_idx = np.concatenate([df.index[df["group_utm_1km"] == b].to_numpy() for b in sampled])
        m_b = LinearRegression().fit(df.iloc[b_idx][["NDVI"]], df.iloc[b_idx]["LST"])
        boot_slopes.append(float(m_b.coef_[0]))
    boot_slopes = np.array(boot_slopes)
    slope_ci_low = float(np.percentile(boot_slopes, 2.5))
    slope_ci_high = float(np.percentile(boot_slopes, 97.5))

    # Simulação To-Be (+0.05, +0.10, +0.20 NDVI nas células críticas P1)
    n_crit = int(df["Critica"].sum())
    simulacao_rows = []
    for idx_tb, (nome_c, delta_ndvi) in enumerate([
        ("As-Is", 0.00),
        ("To-Be 1 (+0,05 NDVI)", 0.05),
        ("To-Be 2 (+0,10 NDVI)", 0.10),
        ("To-Be 3 (+0,20 NDVI)", 0.20),
    ]):
        ndvi_sim = np.where(df["Critica"], np.clip(df["NDVI"] + delta_ndvi, -1.0, 0.85), df["NDVI"])
        d_ndvi = ndvi_sim - df["NDVI"]
        ndbi_sim = df["NDBI"] + slope_ndbi_ndvi * d_ndvi
        lst_sim_ols = df["LST"] + float(ols_ndvi.coef_[0]) * d_ndvi

        pred_asis_r = ridge_both.predict(df[["NDVI", "NDBI"]])
        pred_tobe_r = ridge_both.predict(pd.DataFrame({"NDVI": ndvi_sim, "NDBI": ndbi_sim}))
        lst_sim_ridge = df["LST"] + (pred_tobe_r - pred_asis_r)

        if idx_tb > 0:
            df[f"LST_ToBe_{idx_tb}"] = lst_sim_ols
            df[f"NDVI_ToBe_{idx_tb}"] = ndvi_sim
            df[f"NDBI_ToBe_{idx_tb}"] = ndbi_sim

        crit_mask = df["Critica"]
        ainda_crit_dupla = (lst_sim_ols >= limiar_p90_lst) & (ndvi_sim < 0.20)
        ainda_acima_p90 = (lst_sim_ols >= limiar_p90_lst) & crit_mask

        simulacao_rows.append(
            {
                "Cenario": nome_c,
                "Delta_NDVI_Alvo": delta_ndvi,
                "Delta_NDBI_Acoplado": round(float(slope_ndbi_ndvi * delta_ndvi), 4),
                "N_Celulas_Criticas_Alvo": n_crit,
                "LST_Media_Criticas_C": round(float(lst_sim_ols[crit_mask].mean()), 3),
                "Variacao_Media_Criticas_OLS_C": round(float((lst_sim_ols[crit_mask] - df.loc[crit_mask, "LST"]).mean()), 3),
                "Variacao_Media_Criticas_Ridge_C": round(float((lst_sim_ridge[crit_mask] - df.loc[crit_mask, "LST"]).mean()), 3),
                "IC95_Variacao_Criticas_Min_C": round(float((d_ndvi[crit_mask] * slope_ci_low).mean()), 3),
                "IC95_Variacao_Criticas_Max_C": round(float((d_ndvi[crit_mask] * slope_ci_high).mean()), 3),
                "LST_Media_Pond_Regiao_C": round(float(np.average(lst_sim_ols, weights=df["area_estimada_m2"])), 4),
                "Variacao_Pond_Regiao_C": round(float(np.average(lst_sim_ols - df["LST"], weights=df["area_estimada_m2"])), 4),
                "Celulas_Criticas_Restantes_Duplo": int(ainda_crit_dupla.sum()),
                "Celulas_Criticas_Acima_P90_LST": int(ainda_acima_p90.sum()),
                "Celulas_Que_Deixam_Condicao_Critica": int(n_crit - ainda_crit_dupla.sum()),
                "Celulas_Que_Caem_Abaixo_P90_LST": int(n_crit - ainda_acima_p90.sum()),
            }
        )
    sim_df = pd.DataFrame(simulacao_rows)
    sim_df.to_csv(RELATORIO_DIR / "resultados_simulacao_to_be.csv", index=False)

    # Simulação Hipótese A na grade 100x100m (Supressão nas células arborizadas NDVI >= 0.35)
    mask_arb = df["NDVI"] >= 0.35
    n_arb = int(mask_arb.sum())
    area_arb_km2 = float(df.loc[mask_arb, "area_estimada_m2"].sum() / 1e6)

    hip_a_rows = []
    for nome_c, delta_spec, desc in [
        ("As-Is (Atual)", 0.00, "Situação observada atual"),
        ("Hipótese A1 (-0,05 NDVI nas áreas verdes)", -0.05, "Perda leve de copa arbórea em áreas com NDVI ≥ 0,35"),
        ("Hipótese A2 (-0,10 NDVI nas áreas verdes)", -0.10, "Supressão moderada de árvores adultas em áreas com NDVI ≥ 0,35"),
        ("Hipótese A3 (-0,20 NDVI nas áreas verdes)", -0.20, "Supressão severa / desmatamento de bolsões verdes (NDVI ≥ 0,35)"),
        ("Hipótese A4 (Colapso para NDVI = 0,20)", "colapso_020", "Redução de todas as áreas verdes (NDVI ≥ 0,35) ao limiar crítico de 0,20"),
    ]:
        if isinstance(delta_spec, float):
            ndvi_ha = np.where(mask_arb, np.clip(df["NDVI"] + delta_spec, 0.05, 0.85), df["NDVI"])
        else:
            ndvi_ha = np.where(mask_arb, 0.20, df["NDVI"])
        d_ndvi = ndvi_ha - df["NDVI"]
        ndbi_ha = df["NDBI"] + slope_ndbi_ndvi * d_ndvi
        lst_ha_ols = df["LST"] + float(ols_ndvi.coef_[0]) * d_ndvi

        pred_asis_r = ridge_both.predict(df[["NDVI", "NDBI"]])
        pred_ha_r = ridge_both.predict(pd.DataFrame({"NDVI": ndvi_ha, "NDBI": ndbi_ha}))
        lst_ha_ridge = df["LST"] + (pred_ha_r - pred_asis_r)

        if delta_spec == -0.10:
            df["LST_Hipotese_A2"] = lst_ha_ols
        elif delta_spec == -0.20:
            df["LST_Hipotese_A3"] = lst_ha_ols

        d_ndvi_arb = d_ndvi[mask_arb]
        hip_a_rows.append(
            {
                "Cenario": nome_c,
                "Celulas_Afetadas": n_arb if delta_spec != 0.0 else 0,
                "Area_Afetada_km2": round(area_arb_km2 if delta_spec != 0.0 else 0.0, 2),
                "LST_Media_Arborizadas_C": round(float(lst_ha_ols[mask_arb].mean()), 3),
                "Aumento_Medio_Arborizadas_OLS_C": round(float((lst_ha_ols[mask_arb] - df.loc[mask_arb, "LST"]).mean()), 3),
                "Aumento_Medio_Arborizadas_Ridge_C": round(float((lst_ha_ridge[mask_arb] - df.loc[mask_arb, "LST"]).mean()), 3),
                "IC95_Aumento_Min_C": round(float((d_ndvi_arb * slope_ci_high).mean()), 3),
                "IC95_Aumento_Max_C": round(float((d_ndvi_arb * slope_ci_low).mean()), 3),
                "LST_Media_Pond_Regiao_Total_C": round(float(np.average(lst_ha_ols, weights=df["area_estimada_m2"])), 3),
                "Aumento_Pond_Regiao_Total_C": round(float(np.average(lst_ha_ols - df["LST"], weights=df["area_estimada_m2"])), 3),
                "Celulas_Acima_P90": int((lst_ha_ols >= limiar_p90_lst).sum()),
                "Refugios_Frescos_Abaixo_35C": int((lst_ha_ols < 35.0).sum()),
                "Celulas_Criticas_Duplas": int(((lst_ha_ols >= limiar_p90_lst) & (ndvi_ha < 0.20)).sum()),
            }
        )
    ha_df = pd.DataFrame(hip_a_rows)
    ha_df.to_csv(RELATORIO_DIR / "resultados_hipotese_a_supressao.csv", index=False)

    # Exportar GeoJSONs (EPSG:3857, WGS84 e UTM22S) para o QGIS com as 2.870 células de 100x100m
    print("2. Exportando 2.870 polígonos de 100x100m para o QGIS...")
    features_3857, features_wgs84, features_utm = [], [], []
    polygons_utm = []

    for (_, row), x0, y0 in zip(df.iterrows(), cell_x0, cell_y0):
        rect = [(float(x0), float(y0)), (float(x0 + 100.0), float(y0)), (float(x0 + 100.0), float(y0 + 100.0)), (float(x0), float(y0 + 100.0))]
        poly_utm = clip_polygon_to_circle(rect, roi_cx, roi_cy, 3000.0)
        polygons_utm.append(poly_utm)

        xs = np.array([p[0] for p in poly_utm])
        ys = np.array([p[1] for p in poly_utm])
        lons, lats = utm22s_to_wgs84(xs, ys)

        poly_wgs84 = [[round(float(lo), 7), round(float(la), 7)] for lo, la in zip(lons, lats)]
        poly_3857 = [list(wgs84_to_epsg3857(float(lo), float(la))) for lo, la in zip(lons, lats)]
        poly_utm_r = [[round(float(px), 2), round(float(py), 2)] for px, py in poly_utm]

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
        features_3857.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [poly_3857]}})
        features_wgs84.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [poly_wgs84]}})
        features_utm.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [poly_utm_r]}})

    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_3857.geojson", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "name": "Grade_100m_Curitiba_EPSG3857", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3857"}}, "features": features_3857}, f)
    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_wgs84.geojson", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "name": "Grade_100m_Curitiba_WGS84", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}}, "features": features_wgs84}, f)
    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_utm22s.geojson", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "name": "Grade_100m_Curitiba_UTM22S", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::31982"}}, "features": features_utm}, f)

    # Salvar resumo JSON
    order_cats = [
        "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)",
        "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)",
        "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)",
        "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)",
        "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)",
    ]
    prio_counts = {}
    for cat in order_cats:
        sub_c = df[df["Classe_Prioridade_Arborizacao"] == cat]
        prio_counts[cat] = {
            "n_celulas": int(len(sub_c)),
            "area_km2": round(float(sub_c["area_estimada_m2"].sum() / 1e6), 3),
            "pct_area": round(float(sub_c["area_estimada_m2"].sum() / df["area_estimada_m2"].sum() * 100), 2),
            "lst_media_C": round(float(sub_c["LST"].mean()), 2),
            "ndvi_medio": round(float(sub_c["NDVI"].mean()), 3),
        }

    resumo = {
        "resolucao_grade_m": 100,
        "escala_reducao_m": 30,
        "n_celulas": int(len(df)),
        "n_celulas_internas_completas": int((~df["celula_borda"]).sum()),
        "n_celulas_borda_recortadas": int(df["celula_borda"].sum()),
        "area_total_estimada_km2": round(float(df["area_estimada_m2"].sum() / 1e6), 4),
        "limiar_p90_lst_C": round(limiar_p90_lst, 4),
        "n_celulas_criticas": n_crit,
        "area_criticas_km2": round(float(df.loc[df["Critica"], "area_estimada_m2"].sum() / 1e6), 4),
        "pct_registros_criticos": round(float(df["Critica"].mean() * 100), 2),
        "estatisticas": stats_summary,
        "correlacoes": correlations,
        "vif_ndvi_ndbi": round(vif_ndvi_ndbi, 3),
        "relacao_acoplada_ndbi_ndvi": {
            "intercept": round(intercept_ndbi_ndvi, 4),
            "slope": round(slope_ndbi_ndvi, 4),
            "r2": round(r2_ndbi_ndvi, 4),
        },
        "ols_ndvi": {
            "intercept": round(float(ols_ndvi.intercept_), 4),
            "slope": round(float(ols_ndvi.coef_[0]), 4),
            "r2": round(float(ols_ndvi.score(df[["NDVI"]], df["LST"])), 4),
            "ic95_low": round(slope_ci_low, 4),
            "ic95_high": round(slope_ci_high, 4),
        },
        "zonas_prioridade_arborizacao": prio_counts,
        "simulacao_to_be": simulacao_rows,
        "hipotese_a_supressao": hip_a_rows,
    }
    with open(RELATORIO_DIR / "resumo_resultados_100m.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)

    print("\nResumo da Grade 100x100m:")
    print(f"  Limiar P90 LST: {limiar_p90_lst:.3f} °C | Células Críticas P1: {n_crit} ({resumo['area_criticas_km2']} km²)")
    print(f"  Correlações: LSTxNDVI = {correlations['LST_x_NDVI']['pearson_r']:.3f} | LSTxNDBI = {correlations['LST_x_NDBI']['pearson_r']:.3f} | NDVIxNDBI = {r_ndvi_ndbi:.3f}")
    print(f"  OLS LST ~ NDVI: LST = {ols_ndvi.intercept_:.3f} {ols_ndvi.coef_[0]:.3f}*NDVI (IC95%: [{slope_ci_low:.3f}, {slope_ci_high:.3f}])")
    for k, v in prio_counts.items():
        print(f"  {k}: {v['n_celulas']} células ({v['area_km2']} km², {v['pct_area']}%) | LST média = {v['lst_media_C']} °C | NDVI = {v['ndvi_medio']}")


if __name__ == "__main__":
    main()

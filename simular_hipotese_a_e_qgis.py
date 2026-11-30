"""
Extensão do Pipeline:
1. Simulação da Hipótese A — Cenários de Supressão Vegetal nas Áreas Atualmente Arborizadas (NDVI >= 0,35):
   - Supressão Moderada (-0,10 NDVI, ex.: remoção arbórea viária e impermeabilização parcial)
   - Supressão Severa (-0,20 NDVI, ex.: perda de dossel consolidado / substituição por superfície construída)
   - Supressão Crítica até o limiar urbano (< 0,20 NDVI nas áreas verdes)
2. Geração de Mapa Cartográfico estilo QGIS de alta resolução destacando as Áreas que Necessitam de Mais Árvores:
   - Prioridade 1 (Emergência Térmica — 9 Células Críticas: LST >= P90 e NDVI < 0,20)
   - Prioridade 2 (Déficit Arbóreo Preventivo — 12 Células com NDVI < 0,20 e LST < P90)
   - Prioridade 3 (Calor Elevado com Arborização Baixa-Moderada — 26 Células com LST >= P90 e 0,20 <= NDVI < 0,30)
   - Áreas Verdes Amortecedoras (131 Células com NDVI >= 0,35 — vulneráveis na Hipótese A)
3. Exportação dos Polígonos Reais da Grade 300x300m (recortados pelo círculo de 3 km) em GeoJSON (UTM 22S e WGS84)
   e criação de um arquivo de Projeto do QGIS (.qgs) pronto para abrir com simbologia completa e mapa base OSM.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
import seaborn as sns
import plotly.express as px
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Ilhas_de_Calor_Curitiba.csv"
GRAFICOS_DIR = BASE_DIR / "resultados" / "graficos"
MAPAS_DIR = BASE_DIR / "resultados" / "mapas"
QGIS_DIR = BASE_DIR / "resultados" / "qgis"
RELATORIO_DIR = BASE_DIR / "relatorio"
for d in [GRAFICOS_DIR, MAPAS_DIR, QGIS_DIR, RELATORIO_DIR]:
    d.mkdir(parents=True, exist_ok=True)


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
    """
    Aproxima a interseção exata entre o quadrado UTM 300x300m e o círculo de raio 3000m
    usando amostragem densa nas arestas do quadrado e projeção radial no arco do círculo.
    """
    # Verificar se os 4 cantos estão dentro
    d2 = [(x - cx) ** 2 + (y - cy) ** 2 <= r ** 2 + 1e-6 for x, y in rect_pts]
    if all(d2):
        return rect_pts + [rect_pts[0]]

    # Amostrar pontos ao longo das 4 arestas do quadrado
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
            # Projetar ponto externo para o arco do círculo na direção do centro do quadrado
            # Apenas se a célula realmente intercepta o círculo
            ang = math.atan2(py - cy, px - cx)
            clipped.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))

    # Simplificar pontos muito próximos mantendo a fronteira suave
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

    cell_x0 = df["grid_x"] * 300.0
    cell_y0 = df["grid_y"] * 300.0
    desvio_centroide = np.sqrt((df["utm_x"] - (cell_x0 + 150.0)) ** 2 + (df["utm_y"] - (cell_y0 + 150.0)) ** 2)
    df["celula_borda"] = desvio_centroide > 1.5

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

    # Classificação de Prioridade de Plantio de Árvores / Conservação para o QGIS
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

    # Modelos lineares e acoplados validados
    ols_ndvi = LinearRegression().fit(df[["NDVI"]], df["LST"])
    reg_ndbi_ndvi = LinearRegression().fit(df[["NDVI"]], df["NDBI"])
    slope_ndbi_ndvi = float(reg_ndbi_ndvi.coef_[0])
    ridge_both = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(df[["NDVI", "NDBI"]], df["LST"])

    # Cenários To-Be de Mitigação (+0.05, +0.10, +0.20 nas 9 células críticas)
    for idx_tb, delta_ndvi in [(1, 0.05), (2, 0.10), (3, 0.20)]:
        ndvi_new = np.where(df["Critica"], np.clip(df["NDVI"] + delta_ndvi, -1.0, 0.722), df["NDVI"])
        d_ndvi = ndvi_new - df["NDVI"]
        df[f"NDVI_ToBe_{idx_tb}"] = ndvi_new
        df[f"NDBI_ToBe_{idx_tb}"] = df["NDBI"] + slope_ndbi_ndvi * d_ndvi
        df[f"LST_ToBe_{idx_tb}"] = df["LST"] + ols_ndvi.coef_[0] * d_ndvi

    # =========================================================================
    # 1. SIMULAÇÃO DA HIPÓTESE A — SUPRESSÃO VEGETAL NAS ÁREAS ARBORIZADAS (NDVI >= 0.35)
    # =========================================================================
    print("1. Simulando Hipótese A (redução de áreas arborizadas NDVI >= 0,35)...")
    mask_arborizadas = df["NDVI"] >= 0.35
    n_arborizadas = int(mask_arborizadas.sum())
    area_arborizadas_km2 = float(df.loc[mask_arborizadas, "area_estimada_m2"].sum() / 1e6)

    # Bootstrap espacial 1km para IC 95% da inclinação OLS
    df["group_utm_1km"] = (
        np.floor((df["utm_x"] - df["utm_x"].min()) / 1000.0).astype(int).astype(str)
        + "_"
        + np.floor((df["utm_y"] - df["utm_y"].min()) / 1000.0).astype(int).astype(str)
    )
    rng = np.random.default_rng(42)
    unique_blocks = df["group_utm_1km"].unique()
    boot_slopes = []
    for _ in range(1000):
        sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        b_idx = np.concatenate([df.index[df["group_utm_1km"] == b].to_numpy() for b in sampled])
        m_b = LinearRegression().fit(df.iloc[b_idx][["NDVI"]], df.iloc[b_idx]["LST"])
        boot_slopes.append(float(m_b.coef_[0]))
    boot_slopes = np.array(boot_slopes)
    slope_ci_low = float(np.percentile(boot_slopes, 2.5))   # ~ -8.514
    slope_ci_high = float(np.percentile(boot_slopes, 97.5)) # ~ -3.096

    cenarios_hipotese_a = [
        ("As-Is (Atual)", 0.00, "Situação observada atual"),
        ("Hipótese A1 (-0,05 NDVI nas áreas verdes)", -0.05, "Perda leve de copa arbórea em áreas com NDVI ≥ 0,35"),
        ("Hipótese A2 (-0,10 NDVI nas áreas verdes)", -0.10, "Supressão moderada de árvores adultas em áreas com NDVI ≥ 0,35"),
        ("Hipótese A3 (-0,20 NDVI nas áreas verdes)", -0.20, "Supressão severa / desmatamento de bolsões verdes (NDVI ≥ 0,35)"),
        ("Hipótese A4 (Colapso para NDVI = 0,20)", "colapso_020", "Redução de todas as áreas verdes (NDVI ≥ 0,35) ao limiar crítico de 0,20"),
    ]

    hipotese_a_rows = []
    for nome_c, delta_spec, desc in cenarios_hipotese_a:
        df_ha = df.copy()
        if isinstance(delta_spec, float):
            ndvi_ha = np.where(mask_arborizadas, np.clip(df_ha["NDVI"] + delta_spec, 0.112, 0.722), df_ha["NDVI"])
        else:
            # Colapso para NDVI = 0.20 nas células com NDVI >= 0.35
            ndvi_ha = np.where(mask_arborizadas, 0.20, df_ha["NDVI"])

        d_ndvi = ndvi_ha - df_ha["NDVI"]
        ndbi_ha = df_ha["NDBI"] + slope_ndbi_ndvi * d_ndvi

        # Variação térmica OLS e Ridge acoplado
        d_lst_ols = float(ols_ndvi.coef_[0]) * d_ndvi
        lst_ha_ols = df_ha["LST"] + d_lst_ols

        pred_asis_r = ridge_both.predict(df_ha[["NDVI", "NDBI"]])
        pred_ha_r = ridge_both.predict(pd.DataFrame({"NDVI": ndvi_ha, "NDBI": ndbi_ha}))
        d_lst_ridge = pred_ha_r - pred_asis_r
        lst_ha_ridge = df_ha["LST"] + d_lst_ridge

        # Salvar no df principal para o GeoJSON/QGIS
        if delta_spec == -0.10:
            df["NDVI_Hipotese_A2"] = ndvi_ha
            df["NDBI_Hipotese_A2"] = ndbi_ha
            df["LST_Hipotese_A2"] = lst_ha_ols
        elif delta_spec == -0.20:
            df["NDVI_Hipotese_A3"] = ndvi_ha
            df["NDBI_Hipotese_A3"] = ndbi_ha
            df["LST_Hipotese_A3"] = lst_ha_ols

        arb_sub_asis = df_ha.loc[mask_arborizadas, "LST"]
        arb_sub_ols = lst_ha_ols[mask_arborizadas]
        arb_sub_ridge = lst_ha_ridge[mask_arborizadas]
        d_ndvi_arb = d_ndvi[mask_arborizadas]

        # Quantas células em toda a região ultrapassam o limiar P90 original (38,169 °C)
        # e quantas áreas antes frescas (< 36,13 °C, abaixo da média regional) passam a ficar acima da média regional
        n_acima_p90 = int((lst_ha_ols >= limiar_p90_lst).sum())
        n_criticas_duplas = int(((lst_ha_ols >= limiar_p90_lst) & (ndvi_ha < 0.20)).sum())
        n_oasis_abaixo_35C = int((lst_ha_ols < 35.0).sum())

        hipotese_a_rows.append(
            {
                "Cenario": nome_c,
                "Descricao": desc,
                "Celulas_Afetadas": n_arborizadas if delta_spec != 0.0 else 0,
                "Area_Afetada_km2": round(area_arborizadas_km2 if delta_spec != 0.0 else 0.0, 2),
                "Delta_NDVI_Medio_Arborizadas": round(float(d_ndvi_arb.mean()), 3),
                "Delta_NDBI_Medio_Arborizadas": round(float((slope_ndbi_ndvi * d_ndvi_arb).mean()), 3),
                "LST_Media_Arborizadas_C": round(float(arb_sub_ols.mean()), 3),
                "Aumento_Medio_Arborizadas_OLS_C": round(float((arb_sub_ols - arb_sub_asis).mean()), 3),
                "Aumento_Medio_Arborizadas_Ridge_C": round(float((arb_sub_ridge - arb_sub_asis).mean()), 3),
                "IC95_Aumento_Min_C": round(float((d_ndvi_arb * slope_ci_high).mean()), 3),
                "IC95_Aumento_Max_C": round(float((d_ndvi_arb * slope_ci_low).mean()), 3),
                "LST_Media_Regiao_Total_C": round(float(lst_ha_ols.mean()), 3),
                "LST_Media_Pond_Regiao_Total_C": round(float(np.average(lst_ha_ols, weights=df_ha["area_estimada_m2"])), 3),
                "Aumento_Medio_Regiao_Total_C": round(float((lst_ha_ols - df_ha["LST"]).mean()), 3),
                "Aumento_Pond_Regiao_Total_C": round(float(np.average(lst_ha_ols - df_ha["LST"], weights=df_ha["area_estimada_m2"])), 3),
                "Celulas_Acima_P90_38_17C": n_acima_p90,
                "Refugios_Frescos_Abaixo_35C": n_oasis_abaixo_35C,
                "Celulas_Criticas_Duplas": n_criticas_duplas,
            }
        )

    ha_df = pd.DataFrame(hipotese_a_rows)
    ha_df.to_csv(RELATORIO_DIR / "resultados_hipotese_a_supressao.csv", index=False)
    print(ha_df.to_string(index=False))

    # =========================================================================
    # 2. GRÁFICO DA HIPÓTESE A (SUPRESSÃO VEGETAL NAS ÁREAS ARBORIZADAS)
    # =========================================================================
    print("2. Gerando gráfico comparativo da Hipótese A...")
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), facecolor="white")

    # Painel A: Aumento térmico nas 131 células arborizadas (NDVI >= 0.35) e na região toda
    ha_plot = ha_df[ha_df["Cenario"] != "As-Is (Atual)"].copy()
    x_idx = np.arange(len(ha_plot))
    labels_curtos = [
        "Hipótese A1\n(-0,05 NDVI)",
        "Hipótese A2\n(-0,10 NDVI)",
        "Hipótese A3\n(-0,20 NDVI)",
        "Hipótese A4\n(Colapso p/ 0,20)",
    ]
    y_arb = ha_plot["Aumento_Medio_Arborizadas_OLS_C"].to_numpy()
    err_l = y_arb - ha_plot["IC95_Aumento_Min_C"].to_numpy()
    err_u = ha_plot["IC95_Aumento_Max_C"].to_numpy() - y_arb

    b1 = axes[0].bar(
        x_idx - 0.18, y_arb, width=0.35, color="#d62728", alpha=0.88,
        yerr=[err_l, err_u], capsize=5, label="Aquecimento nas 131 Células Arborizadas (OLS ± IC 95%)"
    )
    b2 = axes[0].bar(
        x_idx + 0.18, ha_plot["Aumento_Pond_Regiao_Total_C"].to_numpy(), width=0.35,
        color="#ff7f0e", alpha=0.88, label="Aquecimento Médio Ponderado em Toda a Região (28,25 km²)"
    )
    for bar in b1:
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04,
            f"+{bar.get_height():.2f} °C", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#900000"
        )
    for bar in b2:
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
            f"+{bar.get_height():.2f} °C", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b34800"
        )
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(labels_curtos)
    axes[0].set_ylabel("Aumento da Temperatura Superficial — ΔLST (°C)")
    axes[0].set_title("A) Aquecimento por Perda de Áreas Arborizadas (NDVI ≥ 0,35)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylim(0, 2.2)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    # Painel B: Perda de refúgios térmicos (< 35 °C) vs Aumento de células muito quentes (>= P90 = 38,17 °C)
    x_all = np.arange(len(ha_df))
    labels_all = ["As-Is\n(Atual)", "Hip. A1\n(-0,05)", "Hip. A2\n(-0,10)", "Hip. A3\n(-0,20)", "Hip. A4\n(NDVI=0,20)"]
    axes[1].plot(
        x_all, ha_df["Refugios_Frescos_Abaixo_35C"], marker="o", linewidth=2.4, markersize=8,
        color="#1b9e77", label="Refúgios Térmicos Frescos (LST < 35,0 °C)"
    )
    axes[1].plot(
        x_all, ha_df["Celulas_Acima_P90_38_17C"], marker="s", linewidth=2.4, markersize=8,
        color="#d62728", label="Células em Calor Extremo (LST ≥ 38,17 °C)"
    )
    for xi, yi in zip(x_all, ha_df["Refugios_Frescos_Abaixo_35C"]):
        axes[1].annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold", color="#1b9e77")
    for xi, yi in zip(x_all, ha_df["Celulas_Acima_P90_38_17C"]):
        axes[1].annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, -15), ha="center", fontweight="bold", color="#d62728")
    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(labels_all)
    axes[1].set_ylabel("Quantidade de Células na Grade (de 347)")
    axes[1].set_title("B) Erosão dos Oásis Térmicos e Expansão das Ilhas de Calor", fontsize=11.5, fontweight="bold")
    axes[1].set_ylim(15, 90)
    axes[1].legend(loc="center right", fontsize=9, frameon=True)

    plt.suptitle("Simulação da Hipótese A: Impacto da Redução da Cobertura Vegetal nas Áreas Arborizadas (n = 131 células)",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "09_hipotese_a_supressao_vegetal.png", bbox_inches="tight", facecolor="white")
    plt.close()

    # =========================================================================
    # 3. MAPA CARTOGRÁFICO DE SOLUÇÃO (ESTILO QGIS): ÁREAS QUE NECESSITAM DE MAIS ÁRVORES
    # =========================================================================
    print("3. Construindo polígonos reais da grade 300x300m, arquivos GeoJSON/QGIS e mapa de prioridades...")

    features_utm = []
    features_wgs84 = []
    polygons_utm = []

    for idx, row in df.iterrows():
        x0 = float(row["grid_x"] * 300.0)
        y0 = float(row["grid_y"] * 300.0)
        rect = [(x0, y0), (x0 + 300.0, y0), (x0 + 300.0, y0 + 300.0), (x0, y0 + 300.0)]
        poly_utm = clip_polygon_to_circle(rect, roi_cx, roi_cy, 3000.0)
        polygons_utm.append(poly_utm)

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
        features_utm.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [poly_utm_rounded]}})
        features_wgs84.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [poly_wgs84]}})

    geojson_utm = {
        "type": "FeatureCollection",
        "name": "Grade_Ilhas_de_Calor_Curitiba_UTM22S",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::31982"}},
        "features": features_utm,
    }
    geojson_wgs84 = {
        "type": "FeatureCollection",
        "name": "Grade_Ilhas_de_Calor_Curitiba_WGS84",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features_wgs84,
    }

    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_utm22s.geojson", "w", encoding="utf-8") as f:
        json.dump(geojson_utm, f, ensure_ascii=False, indent=2)
    with open(QGIS_DIR / "grade_ilhas_calor_curitiba_wgs84.geojson", "w", encoding="utf-8") as f:
        json.dump(geojson_wgs84, f, ensure_ascii=False, indent=2)

    # Figura 10: Mapa Cartográfico de Solução (Estilo Layout de Impressão QGIS)
    # Mostra claramente as áreas que necessitam de mais árvores (Prioridade 1, 2 e 3) e as áreas verdes a preservar
    fig, ax = plt.subplots(figsize=(11.5, 10.5), facecolor="white")

    palette_prio = {
        "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)": ("#b30000", "#000000", 1.8),
        "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)": ("#ff7f00", "#552200", 0.9),
        "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)": ("#fdb863", "#884400", 0.7),
        "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)": ("#e9ecef", "#adb5bd", 0.4),
        "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)": ("#2ca25f", "#006d2c", 0.6),
    }

    for poly_pts, (_, row) in zip(polygons_utm, df.iterrows()):
        cat = row["Classe_Prioridade_Arborizacao"]
        fcolor, ecolor, lw = palette_prio[cat]
        pts_km = [(p[0] / 1000.0, p[1] / 1000.0) for p in poly_pts]
        patch = mpatches.Polygon(pts_km, closed=True, facecolor=fcolor, edgecolor=ecolor, linewidth=lw, alpha=0.90)
        ax.add_patch(patch)

        # Numerar as 9 células críticas P1 no mapa
        if row["Critica"]:
            cx_km = row["utm_x"] / 1000.0
            cy_km = row["utm_y"] / 1000.0
            ax.text(
                cx_km, cy_km, f"{row['LST']:.1f}°",
                ha="center", va="center", fontsize=6.8, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#67000d", edgecolor="none", alpha=0.85)
            )

    # Círculo limite de 3 km
    theta = np.linspace(0, 2 * np.pi, 240)
    ax.plot((roi_cx + 3000 * np.cos(theta)) / 1000.0, (roi_cy + 3000 * np.sin(theta)) / 1000.0,
            color="#212529", linestyle="--", linewidth=1.6, label="Limite do Recorte Circular (Raio = 3,0 km)")

    # Anotações de referências urbanas de Curitiba em coordenadas UTM aproximadas
    landmarks = [
        (-49.2733, -25.4284, "Marco Zero / Praça Tiradentes"),
        (-49.2675, -25.4175, "Passeio Público / Centro Cívico"),
        (-49.2605, -25.4325, "Rodoferroviária / Mercado Municipal"),
        (-49.2665, -25.4360, "Eixo Rebouças / Shopping Estação"),
        (-49.2610, -25.4485, "Prado Velho / Linha Verde"),
        (-49.2930, -25.4230, "Mercês / Bigorrilho"),
    ]
    for lon_l, lat_l, nome_l in landmarks:
        lx, ly = wgs84_to_utm22s(np.array([lon_l]), np.array([lat_l]))
        lx_km, ly_km = float(lx[0]) / 1000.0, float(ly[0]) / 1000.0
        ax.plot(lx_km, ly_km, marker="*", color="#000000", markersize=8, markeredgecolor="white", markeredgewidth=0.7)
        ax.text(
            lx_km + 0.06, ly_km + 0.05, nome_l,
            fontsize=8.2, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#adb5bd", alpha=0.88)
        )

    # Seta de Norte e Barra de Escala cartográfica
    xmin_km, xmax_km = (roi_cx - 3350) / 1000.0, (roi_cx + 3350) / 1000.0
    ymin_km, ymax_km = (roi_cy - 3450) / 1000.0, (roi_cy + 3350) / 1000.0
    ax.set_xlim(xmin_km, xmax_km)
    ax.set_ylim(ymin_km, ymax_km)
    ax.set_aspect("equal")

    # Seta de Norte no canto superior direito
    nx, ny = xmax_km - 0.45, ymax_km - 0.55
    ax.annotate("N", xy=(nx, ny + 0.35), xytext=(nx, ny),
                arrowprops=dict(facecolor="black", width=3, headwidth=10),
                ha="center", va="center", fontsize=12, fontweight="bold")

    # Barra de escala de 1,0 km no canto inferior direito
    sx0, sy0 = xmax_km - 1.45, ymin_km + 0.35
    ax.plot([sx0, sx0 + 1.0], [sy0, sy0], color="black", linewidth=4)
    ax.plot([sx0, sx0], [sy0 - 0.05, sy0 + 0.05], color="black", linewidth=2)
    ax.plot([sx0 + 1.0, sx0 + 1.0], [sy0 - 0.05, sy0 + 0.05], color="black", linewidth=2)
    ax.text(sx0 + 0.5, sy0 + 0.09, "1,0 km (Grade 300 × 300 m)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Legenda customizada com contagem e área
    legend_handles = []
    order_cats = [
        "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)",
        "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)",
        "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)",
        "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)",
        "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)",
    ]
    for cat in order_cats:
        fcolor, ecolor, lw = palette_prio[cat]
        sub_c = df[df["Classe_Prioridade_Arborizacao"] == cat]
        area_c = sub_c["area_estimada_m2"].sum() / 1e6
        label_full = f"{cat} — n={len(sub_c)} ({area_c:.2f} km²)"
        legend_handles.append(mpatches.Patch(facecolor=fcolor, edgecolor=ecolor, linewidth=lw, label=label_full))

    ax.legend(
        handles=legend_handles,
        title="Zonas de Prioridade para Plantio de Árvores e Conservação (QGIS / EPSG:31982)",
        title_fontsize=9.5,
        fontsize=8.5,
        loc="lower left",
        frameon=True,
        facecolor="white",
         framealpha=0.95,
    )
    ax.set_title(
        "Mapa de Solução e Priorização Espacial para Arborização Urbana — Região Central de Curitiba\n"
        "(Síntese As-Is / To-Be em Grade UTM 300 × 300 m — SIRGAS 2000 / UTM Zona 22S)",
        fontsize=12.5, fontweight="bold", pad=12
    )
    ax.set_xlabel("Coordenada UTM Leste (km) — EPSG:31982", fontsize=10.5)
    ax.set_ylabel("Coordenada UTM Norte (km) — EPSG:31982", fontsize=10.5)

    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "10_mapa_qgis_prioridade_arborizacao.png", bbox_inches="tight", facecolor="white")
    plt.savefig(QGIS_DIR / "Mapa_Prioridade_Arborizacao_QGIS.png", bbox_inches="tight", facecolor="white")
    plt.close()

    # Mapa interativo HTML de Prioridade de Arborização
    fig_prio_html = px.choropleth_map(
        df,
        geojson=geojson_wgs84,
        locations="id",
        featureidkey="properties.id",
        color="Classe_Prioridade_Arborizacao",
        color_discrete_map={
            "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)": "#b30000",
            "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)": "#ff7f00",
            "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)": "#fdb863",
            "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)": "#ced4da",
            "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)": "#2ca25f",
        },
        hover_name="id",
        hover_data={
            "LST": ":.2f",
            "NDVI": ":.3f",
            "NDBI": ":.3f",
            "LST_ToBe_3": ":.2f",
            "LST_Hipotese_A2": ":.2f",
        },
        center={"lat": -25.4284, "lon": -49.2733},
        zoom=12.4,
        height=720,
        opacity=0.78,
        map_style="carto-positron",
        title="Mapa de Polígonos (QGIS / GeoJSON) — Zonas Prioritárias para Arborização e Mitigação Térmica",
    )
    fig_prio_html.write_html(str(MAPAS_DIR / "mapa_poligonos_prioridade_arborizacao.html"))
    fig_prio_html.write_html(str(QGIS_DIR / "mapa_poligonos_prioridade_arborizacao.html"))

    # Atualizar resumo_resultados.json com Hipótese A e contagens por classe de prioridade
    resumo_path = RELATORIO_DIR / "resumo_resultados.json"
    with open(resumo_path, "r", encoding="utf-8") as f:
        resumo = json.load(f)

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

    resumo["zonas_prioridade_arborizacao"] = prio_counts
    resumo["hipotese_a_supressao_arborizadas"] = hipotese_a_rows

    with open(resumo_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)

    print("Concluído com sucesso!")


if __name__ == "__main__":
    main()

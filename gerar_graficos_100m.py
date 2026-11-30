"""
Gera todos os gráficos de alta resolução (resultados/graficos/) para a nova grade de 100 x 100 m (n = 2.870 células),
incluindo o painel espacial As-Is, regressões, validação espacial, simulação To-Be, Hipótese A e Mapa Cartográfico QGIS.
"""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent
CSV_100M = BASE_DIR / "data" / "Ilhas_de_Calor_Curitiba_100m.csv"
GRAFICOS_DIR = BASE_DIR / "resultados" / "graficos"
QGIS_DIR = BASE_DIR / "resultados" / "qgis"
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


def main():
    df = pd.read_csv(CSV_100M)
    df["utm_x"], df["utm_y"] = wgs84_to_utm22s(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    roi_cx, roi_cy = wgs84_to_utm22s(np.array([-49.2733]), np.array([-25.4284]))
    roi_cx, roi_cy = float(roi_cx[0]), float(roi_cy[0])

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

    with open(RELATORIO_DIR / "resumo_resultados_100m.json", "r", encoding="utf-8") as f:
        resumo = json.load(f)

    # 1. Heatmap de Correlação (n = 2870)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="white")
    sns.heatmap(df[["LST", "NDVI", "NDBI"]].corr(method="pearson"), annot=True, fmt=".3f", vmin=-1, vmax=1, cmap="coolwarm", ax=axes[0], cbar=False, annot_kws={"size": 12, "weight": "bold"})
    axes[0].set_title("Correlação Linear de Pearson (r)", fontsize=12, fontweight="bold")
    sns.heatmap(df[["LST", "NDVI", "NDBI"]].corr(method="spearman"), annot=True, fmt=".3f", vmin=-1, vmax=1, cmap="coolwarm", ax=axes[1], annot_kws={"size": 12, "weight": "bold"})
    axes[1].set_title("Correlação de Postos de Spearman (ρ)", fontsize=12, fontweight="bold")
    plt.suptitle("Matriz de Correlação — Grade Refinada 100 × 100 m (n = 2.870 células)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "01_heatmap_correlacao.png", bbox_inches="tight", facecolor="white")
    plt.close()

    # 2. Dispersão e Regressão LST x NDVI e LST x NDBI (n = 2870)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), facecolor="white")
    crit = df[df["Critica"]]
    non_crit = df[~df["Critica"]]

    sns.regplot(data=df, x="NDVI", y="LST", ax=axes[0], scatter=False, color="#1f77b4", line_kws={"linewidth": 2.2, "label": "Tendência Linear (OLS)"})
    axes[0].scatter(non_crit["NDVI"], non_crit["LST"], alpha=0.35, c="#2b5c8f", s=14, label=f"Células regulares (n={len(non_crit)})")
    axes[0].scatter(crit["NDVI"], crit["LST"], c="#d62728", s=28, marker="D", edgecolors="black", linewidth=0.4, zorder=5, label=f"Células críticas P1 (n={len(crit)})")
    axes[0].axhline(limiar_p90_lst, color="#d62728", linestyle="--", linewidth=1.2, label=f"P90 LST ({limiar_p90_lst:.2f} °C)")
    axes[0].axvline(0.20, color="#2ca02c", linestyle="--", linewidth=1.2, label="Limiar NDVI = 0,20")
    axes[0].set_xlabel("NDVI (Resolução 30 m agregada em grade 100 × 100 m)")
    axes[0].set_ylabel("Temperatura Superficial — LST (°C)")
    axes[0].set_title(f"LST × NDVI (r = {resumo['correlacoes']['LST_x_NDVI']['pearson_r']:.3f}, n = 2.870)", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)

    sns.regplot(data=df, x="NDBI", y="LST", ax=axes[1], scatter=False, color="#ff7f0e", line_kws={"linewidth": 2.2, "label": "Tendência Linear (OLS)"})
    axes[1].scatter(non_crit["NDBI"], non_crit["LST"], alpha=0.35, c="#2b5c8f", s=14, label=f"Células regulares (n={len(non_crit)})")
    axes[1].scatter(crit["NDBI"], crit["LST"], c="#d62728", s=28, marker="D", edgecolors="black", linewidth=0.4, zorder=5, label=f"Células críticas P1 (n={len(crit)})")
    axes[1].axhline(limiar_p90_lst, color="#d62728", linestyle="--", linewidth=1.2, label=f"P90 LST ({limiar_p90_lst:.2f} °C)")
    axes[1].set_xlabel("NDBI (Índice de Área Construída — Grade 100 × 100 m)")
    axes[1].set_ylabel("Temperatura Superficial — LST (°C)")
    axes[1].set_title(f"LST × NDBI (r = +{resumo['correlacoes']['LST_x_NDBI']['pearson_r']:.3f}, n = 2.870)", fontsize=12, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.suptitle("Relações entre Temperatura Superficial (LST), Vegetação (NDVI) e Urbanização (NDBI) — Grade 100 × 100 m", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "02_dispersao_regressao_lst.png", bbox_inches="tight", facecolor="white")
    plt.close()

    # 3. Painel Espacial As-Is 100x100m
    fig, axes = plt.subplots(2, 2, figsize=(13, 11.5), facecolor="white")
    theta = np.linspace(0, 2 * np.pi, 200)
    circ_x = (roi_cx + 3000 * np.cos(theta)) / 1000.0
    circ_y = (roi_cy + 3000 * np.sin(theta)) / 1000.0
    utm_x_km = df["utm_x"] / 1000.0
    utm_y_km = df["utm_y"] / 1000.0

    for ax, col, cmap, title, clabel in [
        (axes[0, 0], "LST", "YlOrRd", "A) Temperatura Superficial — LST (°C)", "LST (°C)"),
        (axes[0, 1], "NDVI", "YlGn", "B) Índice de Vegetação — NDVI", "NDVI"),
        (axes[1, 0], "NDBI", "PuOr_r", "C) Índice de Área Construída — NDBI", "NDBI"),
    ]:
        im = ax.scatter(utm_x_km, utm_y_km, c=df[col], cmap=cmap, s=14, marker="s", edgecolors="none")
        ax.plot(circ_x, circ_y, "k--", linewidth=1.1)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(clabel)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("UTM Leste (km) — EPSG:31982")
        ax.set_ylabel("UTM Norte (km) — EPSG:31982")
        ax.set_aspect("equal")

    ax_d = axes[1, 1]
    cat_colors = {
        "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)": "#dee2e6",
        "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)": "#2ca25f",
        "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)": "#fdb863",
        "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)": "#ff7f00",
        "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)": "#b30000",
    }
    for cat, color in cat_colors.items():
        sub = df[df["Classe_Prioridade_Arborizacao"] == cat]
        ax_d.scatter(sub["utm_x"] / 1000.0, sub["utm_y"] / 1000.0, c=color, s=14, marker="s", label=f"{cat.split(' (')[0]} (n={len(sub)})")
    ax_d.plot(circ_x, circ_y, "k--", linewidth=1.1)
    ax_d.set_title("D) Zonas de Prioridade (Grade 100 × 100 m)", fontsize=12, fontweight="bold")
    ax_d.set_xlabel("UTM Leste (km) — EPSG:31982")
    ax_d.set_ylabel("UTM Norte (km) — EPSG:31982")
    ax_d.set_aspect("equal")
    ax_d.legend(loc="lower left", fontsize=7.8, frameon=True)

    plt.suptitle("Diagnóstico Espacial As-Is em Alta Resolução — Grade 100 × 100 m (n = 2.870 células)", fontsize=14.5, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "05_painel_espacial_as_is.png", bbox_inches="tight", facecolor="white")
    plt.close()

    # 4. Gráfico de Simulação To-Be (nas 82 células críticas P1)
    sim_df = pd.read_csv(RELATORIO_DIR / "resultados_simulacao_to_be.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor="white")
    cenas_plot = sim_df[sim_df["Delta_NDVI_Alvo"] > 0].copy()
    x_pos = np.arange(len(cenas_plot))
    y_red = -cenas_plot["Variacao_Media_Criticas_OLS_C"].to_numpy()
    err_low = y_red - (-cenas_plot["IC95_Variacao_Criticas_Max_C"].to_numpy())
    err_high = (-cenas_plot["IC95_Variacao_Criticas_Min_C"].to_numpy()) - y_red

    bars = axes[0].bar(x_pos - 0.17, y_red, width=0.34, color="#2ca02c", alpha=0.88, yerr=[err_low, err_high], capsize=6, label="Modelo OLS (LST ~ NDVI) ± IC 95%")
    axes[0].bar(x_pos + 0.17, -cenas_plot["Variacao_Media_Criticas_Ridge_C"].to_numpy(), width=0.34, color="#1f77b4", alpha=0.88, label="Modelo Ridge α=10 (NDVI + NDBI acoplado)")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"-{b.get_height():.2f} °C", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["To-Be 1\n(+0,05 NDVI)", "To-Be 2\n(+0,10 NDVI)", "To-Be 3\n(+0,20 NDVI)"])
    axes[0].set_ylabel("Redução Térmica nas 82 Células Críticas (°C)")
    axes[0].set_title("A) Redução Média de LST nas 82 Células Críticas (100×100 m)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylim(0, 1.55)
    axes[0].legend(loc="upper left", fontsize=8.8)

    # Painel B: Quantidade de células críticas restantes (de 82)
    x_all = np.arange(len(sim_df))
    labels_all = ["As-Is", "To-Be 1\n(+0,05)", "To-Be 2\n(+0,10)", "To-Be 3\n(+0,20)"]
    axes[1].plot(x_all, sim_df["Celulas_Criticas_Restantes_Duplo"], marker="o", linewidth=2.5, markersize=8, color="#d62728", label="Células Críticas Duplas (LST ≥ P90 e NDVI < 0,20)")
    axes[1].plot(x_all, sim_df["Celulas_Criticas_Acima_P90_LST"], marker="s", linewidth=2.5, markersize=8, color="#ff7f0e", label="Células Alvo Acima do Limiar P90 (38,24 °C)")
    for xi, yi in zip(x_all, sim_df["Celulas_Criticas_Restantes_Duplo"]):
        axes[1].annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold", color="#d62728")
    for xi, yi in zip(x_all, sim_df["Celulas_Criticas_Acima_P90_LST"]):
        axes[1].annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, -15), ha="center", fontweight="bold", color="#b34800")
    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(labels_all)
    axes[1].set_ylabel("Número de Células Críticas Restantes (de 82)")
    axes[1].set_title("B) Eliminação de Hotspots Críticos por Cenário To-Be", fontsize=11.5, fontweight="bold")
    axes[1].set_ylim(-6, 95)
    axes[1].legend(loc="upper right", fontsize=8.8)

    plt.suptitle("Simulação de Mitigação Térmica por Arborização — Grade 100 × 100 m (82 Células Críticas = 0,82 km²)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "07_simulacao_cenarios_to_be.png", bbox_inches="tight", facecolor="white")
    plt.close()

    # 5. Gráfico da Hipótese A (1.061 células arborizadas de 100x100m = 10,19 km²)
    ha_df = pd.read_csv(RELATORIO_DIR / "resultados_hipotese_a_supressao.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), facecolor="white")
    ha_plot = ha_df[ha_df["Cenario"] != "As-Is (Atual)"].copy()
    x_idx = np.arange(len(ha_plot))
    labels_curtos = ["Hipótese A1\n(-0,05 NDVI)", "Hipótese A2\n(-0,10 NDVI)", "Hipótese A3\n(-0,20 NDVI)", "Hipótese A4\n(Colapso p/ 0,20)"]
    y_arb = ha_plot["Aumento_Medio_Arborizadas_OLS_C"].to_numpy()
    err_l = y_arb - ha_plot["IC95_Aumento_Min_C"].to_numpy()
    err_u = ha_plot["IC95_Aumento_Max_C"].to_numpy() - y_arb

    b1 = axes[0].bar(x_idx - 0.18, y_arb, width=0.35, color="#d62728", alpha=0.88, yerr=[err_l, err_u], capsize=5, label="Aquecimento nas 1.061 Células Arborizadas (OLS ± IC 95%)")
    b2 = axes[0].bar(x_idx + 0.18, ha_plot["Aumento_Pond_Regiao_Total_C"].to_numpy(), width=0.35, color="#ff7f0e", alpha=0.88, label="Aquecimento Médio Ponderado na Região Toda (27,92 km²)")
    for bar in b1:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03, f"+{bar.get_height():.2f} °C", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#900000")
    for bar in b2:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"+{bar.get_height():.2f} °C", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b34800")
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(labels_curtos)
    axes[0].set_ylabel("Aumento da Temperatura Superficial — ΔLST (°C)")
    axes[0].set_title("A) Aquecimento por Supressão Vegetal (NDVI ≥ 0,35)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylim(0, 2.0)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    x_all = np.arange(len(ha_df))
    labels_all = ["As-Is\n(Atual)", "Hip. A1\n(-0,05)", "Hip. A2\n(-0,10)", "Hip. A3\n(-0,20)", "Hip. A4\n(NDVI=0,20)"]
    axes[1].plot(x_all, ha_df["Refugios_Frescos_Abaixo_35C"], marker="o", linewidth=2.4, markersize=8, color="#1b9e77", label="Refúgios Térmicos Frescos (LST < 35,0 °C)")
    axes[1].plot(x_all, ha_df["Celulas_Acima_P90"], marker="s", linewidth=2.4, markersize=8, color="#d62728", label=f"Células em Calor Extremo (LST ≥ {limiar_p90_lst:.2f} °C)")
    for xi, yi in zip(x_all, ha_df["Refugios_Frescos_Abaixo_35C"]):
        axes[1].annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold", color="#1b9e77")
    for xi, yi in zip(x_all, ha_df["Celulas_Acima_P90"]):
        axes[1].annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, -15), ha="center", fontweight="bold", color="#d62728")
    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(labels_all)
    axes[1].set_ylabel("Quantidade de Células de 100×100 m (de 2.870)")
    axes[1].set_title("B) Perda de Oásis Térmicos e Expansão das Ilhas de Calor", fontsize=11.5, fontweight="bold")
    axes[1].set_ylim(200, 800)
    axes[1].legend(loc="center right", fontsize=8.8, frameon=True)

    plt.suptitle("Simulação da Hipótese A na Grade 100 × 100 m: Redução das Áreas Arborizadas (n = 1.061 células = 10,19 km²)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "09_hipotese_a_supressao_vegetal.png", bbox_inches="tight", facecolor="white")
    plt.close()

    # 6. Mapa Cartográfico QGIS de Alta Resolução (2.870 células de 100x100m)
    fig, ax = plt.subplots(figsize=(11.5, 10.5), facecolor="white")
    palette_prio = {
        "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)": "#e9ecef",
        "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)": "#2ca25f",
        "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)": "#fdb863",
        "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)": "#ff7f00",
        "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)": "#b30000",
    }
    for cat, color in palette_prio.items():
        sub = df[df["Classe_Prioridade_Arborizacao"] == cat]
        ax.scatter(
            sub["utm_x"] / 1000.0, sub["utm_y"] / 1000.0,
            c=color, s=22, marker="s", edgecolors="black" if "P1" in cat else "none", linewidth=0.35
        )
    ax.plot(circ_x, circ_y, color="#212529", linestyle="--", linewidth=1.6)

    landmarks = [
        (-49.2733, -25.4284, "Praça Tiradentes (Marco Zero)"),
        (-49.2675, -25.4175, "Passeio Público / Centro Cívico"),
        (-49.2605, -25.4325, "Rodoferroviária / Mercado Municipal"),
        (-49.2672, -25.4350, "Praça Eufrásio Correia / Shopping Estação"),
        (-49.2610, -25.4485, "Prado Velho / Linha Verde"),
    ]
    for lon_l, lat_l, nome_l in landmarks:
        lx, ly = wgs84_to_utm22s(np.array([lon_l]), np.array([lat_l]))
        lx_km, ly_km = float(lx[0]) / 1000.0, float(ly[0]) / 1000.0
        ax.plot(lx_km, ly_km, marker="*", color="black", markersize=8, markeredgecolor="white", markeredgewidth=0.7)
        ax.text(lx_km + 0.06, ly_km + 0.05, nome_l, fontsize=8.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#adb5bd", alpha=0.88))

    xmin_km, xmax_km = (roi_cx - 3350) / 1000.0, (roi_cx + 3350) / 1000.0
    ymin_km, ymax_km = (roi_cy - 3450) / 1000.0, (roi_cy + 3350) / 1000.0
    ax.set_xlim(xmin_km, xmax_km)
    ax.set_ylim(ymin_km, ymax_km)
    ax.set_aspect("equal")

    order_cats = [
        "P1 - Emergência Térmica (LST ≥ P90 e NDVI < 0,20)",
        "P2 - Déficit Arbóreo Severo (NDVI < 0,20 e LST < P90)",
        "P3 - Ilha de Calor Moderada-Vegetada (LST ≥ P90 e NDVI ≥ 0,20)",
        "Urbano Intermediário (0,20 ≤ NDVI < 0,35 e LST < P90)",
        "Área Verde Consolidada / Amortecedora (NDVI ≥ 0,35)",
    ]
    legend_handles = []
    for cat in order_cats:
        v = resumo["zonas_prioridade_arborizacao"][cat]
        legend_handles.append(mpatches.Patch(facecolor=palette_prio[cat], edgecolor="black" if "P1" in cat else "gray", label=f"{cat} — n={v['n_celulas']} ({v['area_km2']:.2f} km²)"))

    ax.legend(handles=legend_handles, title="Zonamento de Prioridade para Plantio de Árvores (Grade 100 × 100 m)", title_fontsize=9.5, fontsize=8.3, loc="lower left", frameon=True, facecolor="white", framealpha=0.95)
    ax.set_title("Mapa de Solução e Priorização Espacial para Arborização Urbana — Grade Refinada 100 × 100 m\n(2.870 células de 1 hectare em SIRGAS 2000 / UTM Zona 22S — EPSG:31982)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Coordenada UTM Leste (km) — EPSG:31982")
    ax.set_ylabel("Coordenada UTM Norte (km) — EPSG:31982")

    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "10_mapa_qgis_prioridade_arborizacao.png", bbox_inches="tight", facecolor="white")
    plt.savefig(QGIS_DIR / "Mapa_Prioridade_Arborizacao_QGIS.png", bbox_inches="tight", facecolor="white")
    plt.close()
    print("Todos os gráficos da grade 100x100m foram gerados com sucesso!")


if __name__ == "__main__":
    main()

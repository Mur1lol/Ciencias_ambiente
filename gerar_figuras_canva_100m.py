"""
Gera 6 figuras widescreen (alta resolução, estilo escuro limpo idêntico ao site Apresentacao_Ilhas_de_Calor_Curitiba.html)
usando exclusivamente os dados reais da grade 100 x 100 m (n = 2.870 quadras) para incorporar na apresentação do Canva:
1. slide_01_mapa_termico_asis.png — Mapa térmico As-Is com divisas de bairros, isotermas, 82 pontos críticos, Passeio Público e Praça Tiradentes.
2. slide_02_correlacao_nao_linear.png — Dispersão LST × NDVI (n=2.870) com Reta OLS, Spline Cúbica Não Linear + IC 95% Bootstrap Espacial.
3. slide_03_correlacoes_e_validacao.png — Matriz de Correlação (LST, NDVI, NDBI) + Desempenho na Validação Cruzada Espacial (GroupKFold 1 km).
4. slide_04_comparativo_split_mapas.png — Comparação visual estilo "ATUAL | CENÁRIO" (As-Is vs. To-Be 3 vs. Hipótese A3).
5. slide_05_resultados_tobe_hipa.png — Variação de Temperatura (ΔLST ± IC 95%) e Pontos Críticos nos cenários To-Be e Hipótese A.
6. slide_06_bairros_prioritarios.png — Ranking térmico e concentração dos 82 ha críticos por Bairro de Curitiba (Centro 46 ha e Rebouças 20 ha).
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as MplPath
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RELATORIO_DIR = BASE_DIR / "relatorio"
OUT_DIR = BASE_DIR / "resultados" / "canva_slides_100m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Tema escuro idêntico ao site
BG_DARK = "#0d1117"
PANEL_DARK = "#151a22"
GRID_LINE = "#232b36"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#8b949e"
MINT = "#5eead4"
BLUE = "#60a5fa"
AMBER = "#f59e0b"
ORANGE = "#f97316"
RED = "#f87171"

plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.edgecolor"] = GRID_LINE
plt.rcParams["axes.linewidth"] = 1.0


def style_dark_ax(ax):
    ax.set_facecolor(PANEL_DARK)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax.xaxis.label.set_color(TEXT_MAIN)
    ax.yaxis.label.set_color(TEXT_MAIN)
    ax.title.set_color(TEXT_MAIN)
    for spine in ax.spines.values():
        spine.set_color(GRID_LINE)
    ax.grid(True, color=GRID_LINE, linewidth=0.7, alpha=0.7)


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
    with open(RELATORIO_DIR / "modelos_curva_100m.json", "r", encoding="utf-8") as f:
        mod = json.load(f)
    with open(RELATORIO_DIR / "resumo_resultados_100m.json", "r", encoding="utf-8") as f:
        res100 = json.load(f)

    p90 = float(df["LST"].quantile(0.90))
    df["Critica"] = (df["LST"] >= p90) & (df["NDVI"] < 0.20)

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

    # Paleta divergente perceptual idêntica ao site (Azul gelo -> Ardósia escuro em 36,14°C -> Terracota/Laranja quente)
    thermal_cmap = LinearSegmentedColormap.from_list(
        "site_thermal",
        [
            (0.00, "#93c5fd"),
            (0.22, "#3b82f6"),
            (0.48, "#1e293b"),
            (0.72, "#d97706"),
            (0.88, "#ea580c"),
            (1.00, "#f87171"),
        ],
    )

    # Interpolação suave 300x300 para os mapas
    cx_lon, cy_lat = -49.2733, -25.4284
    lon_min, lon_max = -49.3055, -49.2411
    lat_min, lat_max = -25.4568, -25.4000
    N_G = 300
    glon = np.linspace(lon_min, lon_max, N_G)
    glat = np.linspace(lat_min, lat_max, N_G)
    gx, gy = np.meshgrid(glon, glat)

    m_lat = 110780.0
    m_lon = 111320.0 * math.cos(math.radians(cy_lat))
    circle_mask = np.hypot((gx - cx_lon) * m_lon, (gy - cy_lat) * m_lat) <= 3000.0

    def interp_field(vals):
        zc = griddata((df["longitude"], df["latitude"]), vals, (gx, gy), method="cubic")
        zn = griddata((df["longitude"], df["latitude"]), vals, (gx, gy), method="nearest")
        z = gaussian_filter(np.where(np.isnan(zc), zn, zc), sigma=2.2)
        return np.where(circle_mask, z, np.nan)

    z_asis = interp_field(df["LST"].to_numpy())

    # Avaliar Spline Cúbica em array
    lut = mod["lut_ndvi"]
    lut_x = np.linspace(0.05, 0.05 + 0.005 * (len(lut["spline"]) - 1), len(lut["spline"]))

    def eval_spline_vec(ndvi_arr):
        return np.interp(ndvi_arr, lut_x, lut["spline"])

    slope_ols = res100["ols_ndvi"]["slope"]
    ndvi_tb3 = np.where(df["Critica"], np.clip(df["NDVI"] + 0.20, 0.06, 0.85), df["NDVI"])
    lst_tb3 = df["LST"] + slope_ols * (ndvi_tb3 - df["NDVI"])
    z_tb3 = interp_field(lst_tb3)

    ndvi_ha3 = np.where(df["NDVI"] >= 0.35, np.clip(df["NDVI"] - 0.20, 0.06, 0.85), df["NDVI"])
    lst_ha3 = df["LST"] + slope_ols * (ndvi_ha3 - df["NDVI"])
    z_ha3 = interp_field(lst_ha3)

    def draw_bairro_lines(ax):
        for feat in bairros_feats:
            geom = feat["geometry"]
            polys = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
            for ring in polys:
                ax.plot([p[0] for p in ring], [p[1] for p in ring], color="#cbd5e1", linewidth=0.65, alpha=0.45)
        th = np.linspace(0, 2 * np.pi, 240)
        ax.plot(cx_lon + (3000.0 / m_lon) * np.cos(th), cy_lat + (3000.0 / m_lat) * np.sin(th), color="#e2e8f0", linewidth=1.5, alpha=0.85)

    # =========================================================================
    # FIGURA 1: MAPA TÉRMICO AS-IS (100x100m, 82 PONTOS CRÍTICOS E MARCOS REAIS)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10.5, 8.2), facecolor=BG_DARK)
    style_dark_ax(ax)
    ax.grid(False)
    im = ax.imshow(z_asis, origin="lower", extent=[lon_min, lon_max, lat_min, lat_max], cmap=thermal_cmap, vmin=32.0, vmax=40.5, aspect=1.0 / math.cos(math.radians(cy_lat)))
    ax.contour(gx, gy, z_asis, levels=[34.5, 36.0, 37.5, 39.0], colors="#e2e8f0", linewidths=0.55, alpha=0.4)
    draw_bairro_lines(ax)

    crit_df = df[df["Critica"]]
    ax.scatter(crit_df["longitude"], crit_df["latitude"], facecolors="none", edgecolors="#fffbeb", marker="s", s=26, linewidths=0.9, label="82 Pontos Críticos (1 ha: LST ≥ 38,24 °C e NDVI < 0,20)")

    # Anotar Passeio Público e Praça Tiradentes
    ax.annotate("Passeio Público\n(32,2 °C · Oásis Verde)", xy=(-49.2673, -25.4252), xytext=(-49.2575, -25.4145),
                color=MINT, fontsize=9, fontweight="bold", arrowprops=dict(arrowstyle="->", color=MINT, lw=1.3),
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=MINT, alpha=0.92))
    ax.annotate("Praça Tiradentes\n(38,6 °C · NDVI 0,14)", xy=(-49.2733, -25.4284), xytext=(-49.3015, -25.4150),
                color=AMBER, fontsize=9, fontweight="bold", arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3),
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=AMBER, alpha=0.92))

    ax.set_xlim(lon_min - 0.002, lon_max + 0.002)
    ax.set_ylim(lat_min - 0.002, lat_max + 0.002)
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Temperatura Superficial — LST (°C)", color=TEXT_MAIN, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED, labelcolor=TEXT_MUTED)
    ax.legend(loc="lower left", facecolor=BG_DARK, edgecolor=GRID_LINE, labelcolor=TEXT_MAIN, fontsize=9)
    ax.set_title("Estado Atual (As-Is): Temperatura Superficial e 82 Pontos Críticos em Curitiba\n(Grade 100 × 100 m · n = 2.870 quadras · Landsat 8/9 Verão 2025–2026)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_01_mapa_termico_asis.png", bbox_inches="tight", facecolor=BG_DARK)
    plt.close()

    # =========================================================================
    # FIGURA 2: GRÁFICO DE CORRELAÇÃO E CURVA NÃO LINEAR (SPLINE vs OLS)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11.2, 6.6), facecolor=BG_DARK)
    style_dark_ax(ax)

    reg_df = df[~df["Critica"]]
    ax.scatter(reg_df["NDVI"], reg_df["LST"], c=BLUE, alpha=0.28, s=14, edgecolors="none", label="Quadras regulares (n = 2.788)")
    ax.scatter(crit_df["NDVI"], crit_df["LST"], c=ORANGE, s=28, edgecolors="#111", linewidths=0.5, zorder=4, label="82 Pontos críticos (LST ≥ 38,24 °C e NDVI < 0,20)")

    ax.fill_between(lut_x, lut["spline_low"], lut["spline_high"], color=MINT, alpha=0.18, zorder=3, label="IC 95% (Bootstrap Espacial em blocos de 1 km)")
    ax.plot(lut_x, lut["ols"], color="#e2e8f0", linestyle="--", linewidth=2.0, zorder=5, label="Modelo Linear OLS: LST = 37,92 − 5,37·NDVI (R² = 0,170)")
    ax.plot(lut_x, lut["spline"], color=MINT, linewidth=3.0, zorder=6, label="Curva Não Linear (Spline Cúbica, R² = 0,190)")

    ax.axhline(p90, color=AMBER, linestyle=":", linewidth=1.2, alpha=0.75)
    ax.axvline(0.20, color=AMBER, linestyle=":", linewidth=1.2, alpha=0.75)

    # Anotações das inclinações por regime espectral
    ax.text(0.275, 42.4, "Platô Urbano Misto\n(NDVI 0,20–0,35)\nInclinação: −1,87 °C/NDVI", color=TEXT_MAIN, fontsize=8.8, ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=GRID_LINE))
    ax.text(0.64, 38.6, "Dossel Arbóreo Denso\n(NDVI > 0,45)\nInclinação: −9,80 °C/NDVI", color=MINT, fontsize=8.8, ha="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK, edgecolor=MINT))

    ax.set_xlim(0.04, 0.88)
    ax.set_ylim(28.8, 45.6)
    ax.set_xlabel("NDVI — Índice de Vegetação por Diferença Normalizada (Resolução 30 m)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Temperatura Superficial — LST (°C)", fontsize=10.5, fontweight="bold")
    ax.set_title("Evidência Empírica: Relação Não Linear entre Cobertura Vegetal (NDVI) e Temperatura (LST)\n(Pearson r = −0,412, p = 4,1 × 10⁻¹¹⁸ · n = 2.870 quadras de 1 ha)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower left", facecolor=BG_DARK, edgecolor=GRID_LINE, labelcolor=TEXT_MAIN, fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_02_correlacao_nao_linear.png", bbox_inches="tight", facecolor=BG_DARK)
    plt.close()

    # =========================================================================
    # FIGURA 3: MATRIZ DE CORRELAÇÕES + VALIDAÇÃO ESPACIAL GROUPKFOLD 1 KM
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), facecolor=BG_DARK)
    for a in axes:
        style_dark_ax(a)

    corr_mat = df[["LST", "NDVI", "NDBI"]].corr()
    axes[0].grid(False)
    im_c = axes[0].imshow(corr_mat, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_yticks([0, 1, 2])
    axes[0].set_xticklabels(["LST (°C)", "NDVI", "NDBI"], color=TEXT_MAIN, fontweight="bold")
    axes[0].set_yticklabels(["LST (°C)", "NDVI", "NDBI"], color=TEXT_MAIN, fontweight="bold")
    for i in range(3):
        for j in range(3):
            val = corr_mat.iloc[i, j]
            axes[0].text(j, i, f"{val:+.3f}".replace(".", ","), ha="center", va="center", color="white" if abs(val) > 0.45 else "#111", fontsize=12, fontweight="bold")
    axes[0].set_title("A) Correlações de Pearson (VIF NDVI×NDBI = 5,98)", fontsize=11.5, fontweight="bold", pad=10)

    # Validação Cruzada Espacial GroupKFold (~1 km)
    cv_df = pd.read_csv(RELATORIO_DIR / "resultados_validacao_espacial.csv")
    sub_cv = cv_df[cv_df["Esquema_CV"] == "GroupKFold README (~1 km graus)"].iloc[[0, 1, 2, 4]]
    nomes_m = ["Referência\n(Média)", "OLS Simples\n(NDVI)", "OLS Simples\n(NDBI)", "Ridge α=10\n(NDVI+NDBI)"]
    rmses = sub_cv["RMSE_C"].to_numpy()
    r2s = sub_cv["R2"].to_numpy()

    y_pos = np.arange(len(nomes_m))
    bars = axes[1].barh(y_pos, rmses, height=0.52, color=["#475569", BLUE, AMBER, MINT], alpha=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(nomes_m, color=TEXT_MAIN, fontweight="bold")
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 2.05)
    axes[1].set_xlabel("Erro RMSE nos Blocos Espaciais de Teste (°C — menor é melhor)", fontsize=10)
    for b, r2v in zip(bars, r2s):
        axes[1].text(b.get_width() + 0.04, b.get_y() + b.get_height() / 2,
                     f"RMSE: {b.get_width():.2f} °C  |  R²: {r2v:+.3f}".replace(".", ","),
                     va="center", color=TEXT_MAIN, fontsize=9.2, fontweight="bold")
    axes[1].set_title("B) Validação Cruzada Espacial (GroupKFold 1 km)", fontsize=11.5, fontweight="bold", pad=10)

    plt.suptitle("Diagnóstico Espectral e Validação sob Autocorrelação Espacial (I de Moran = +0,732)", fontsize=13, fontweight="bold", color=TEXT_MAIN, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_03_correlacoes_e_validacao.png", bbox_inches="tight", facecolor=BG_DARK)
    plt.close()

    # =========================================================================
    # FIGURA 4: MAPAS COMPARATIVOS ANTES | DEPOIS (SPLIT SCREEN TO-BE 3 E HIPÓTESE A3)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.3), facecolor=BG_DARK)
    mid_col = N_G // 2

    # Painel A: Esquerda = ATUAL (As-Is) | Direita = TO-BE 3 (+0,20 NDVI nos 82 críticos)
    split_tb3 = np.where(np.arange(N_G)[None, :] < mid_col, z_asis, z_tb3)
    # Painel B: Esquerda = ATUAL (As-Is) | Direita = HIPÓTESE A3 (-0,20 NDVI nas áreas verdes)
    split_ha3 = np.where(np.arange(N_G)[None, :] < mid_col, z_asis, z_ha3)

    for ax, z_sp, tit, right_lbl, r_col in [
        (axes[0], split_tb3, "A) Mitigação: Estado Atual vs. Cenário To-Be 3\n(+0,20 NDVI nos 82 Pontos Críticos → −1,08 °C)", "TO-BE 3", MINT),
        (axes[1], split_ha3, "B) Supressão: Estado Atual vs. Hipótese A3\n(−0,20 NDVI nas Áreas Verdes → +1,08 °C)", "HIPÓTESE A3", RED),
    ]:
        style_dark_ax(ax)
        ax.grid(False)
        im_s = ax.imshow(z_sp, origin="lower", extent=[lon_min, lon_max, lat_min, lat_max], cmap=thermal_cmap, vmin=32.0, vmax=40.5, aspect=1.0 / math.cos(math.radians(cy_lat)))
        draw_bairro_lines(ax)
        ax.set_xlim(lon_min - 0.002, lon_max + 0.002)
        ax.set_ylim(lat_min - 0.002, lat_max + 0.002)
        ax.axvline(cx_lon, color="white", linewidth=2.2)
        ax.text(cx_lon - 0.0018, lat_max - 0.0025, "ATUAL", ha="right", va="top", color=TEXT_MAIN, fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_DARK, edgecolor=GRID_LINE, alpha=0.92))
        ax.text(cx_lon + 0.0018, lat_max - 0.0025, right_lbl, ha="left", va="top", color=r_col, fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_DARK, edgecolor=r_col, alpha=0.92))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(tit, fontsize=11, fontweight="bold", pad=10)

    cbar = fig.colorbar(im_s, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("LST (°C)", color=TEXT_MAIN)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED, labelcolor=TEXT_MUTED)
    plt.savefig(OUT_DIR / "slide_04_comparativo_split_mapas.png", bbox_inches="tight", facecolor=BG_DARK)
    plt.close()

    # =========================================================================
    # FIGURA 5: GRÁFICO SÍNTESE DOS CENÁRIOS TO-BE E HIPÓTESE A
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), facecolor=BG_DARK)
    for a in axes:
        style_dark_ax(a)

    # Painel A: Variação de Temperatura com IC 95%
    c_labels = ["To-Be 1\n(+0,05)", "To-Be 2\n(+0,10)", "To-Be 3\n(+0,20)", "Hip. A1\n(−0,05)", "Hip. A2\n(−0,10)", "Hip. A3\n(−0,20)", "Hip. A4\n(até 0,20)"]
    vals_d = np.array([-0.269, -0.537, -1.075, 0.269, 0.537, 1.075, 1.387])
    ci_min = np.array([-0.347, -0.694, -1.388, 0.183, 0.367, 0.733, 0.946])
    ci_max = np.array([-0.183, -0.367, -0.733, 0.347, 0.694, 1.388, 1.792])
    yerr_low = vals_d - ci_min
    yerr_high = ci_max - vals_d
    bar_cols = [BLUE, BLUE, MINT, AMBER, ORANGE, RED, RED]

    x_p = np.arange(len(c_labels))
    b_p = axes[0].bar(x_p, vals_d, width=0.58, color=bar_cols, yerr=[yerr_low, yerr_high], capsize=4, error_kw=dict(ecolor="#cbd5e1", lw=1.2))
    axes[0].axhline(0, color="#cbd5e1", linewidth=1.0)
    axes[0].set_xticks(x_p)
    axes[0].set_xticklabels(c_labels, fontsize=8.5, color=TEXT_MAIN)
    axes[0].set_ylim(-1.75, 2.15)
    axes[0].set_ylabel("ΔLST Média na Área Alterada (°C)", fontsize=10)
    for bar, v in zip(b_p, vals_d):
        off = -0.22 if v < 0 else 0.14
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}°C".replace(".", ","),
                     ha="center", va="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")
    axes[0].set_title("A) Variação Térmica Local (± IC 95% Bootstrap Espacial)", fontsize=11, fontweight="bold", pad=10)

    # Painel B: Evolução de Quadras Críticas Duplas e Quadras Quentes >= P90
    scen_short = ["As-Is", "To-Be 1", "To-Be 2", "To-Be 3", "Hip. A2", "Hip. A3"]
    crit_vals = [82, 39, 4, 0, 82, 162]
    p90_vals = [287, 271, 257, 234, 322, 392]
    x_s = np.arange(len(scen_short))
    axes[1].plot(x_s, p90_vals, marker="s", linewidth=2.3, color=AMBER, label="Quadras ≥ P90 (38,24 °C)")
    axes[1].plot(x_s, crit_vals, marker="o", linewidth=2.5, color=MINT, label="Pontos Críticos (≥ P90 e NDVI < 0,20)")
    for xi, y1, y2 in zip(x_s, p90_vals, crit_vals):
        axes[1].annotate(str(y1), (xi, y1), textcoords="offset points", xytext=(0, 7), ha="center", color=AMBER, fontsize=8.8, fontweight="bold")
        axes[1].annotate(str(y2), (xi, y2), textcoords="offset points", xytext=(0, -14), ha="center", color=MINT, fontsize=8.8, fontweight="bold")
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(scen_short, color=TEXT_MAIN, fontsize=9)
    axes[1].set_ylim(-25, 445)
    axes[1].set_ylabel("Quantidade de Quadras de 1 ha", fontsize=10)
    axes[1].legend(loc="upper left", facecolor=BG_DARK, edgecolor=GRID_LINE, labelcolor=TEXT_MAIN, fontsize=8.8)
    axes[1].set_title("B) Impacto no Total de Pontos Críticos e Quadras Quentes", fontsize=11, fontweight="bold", pad=10)

    plt.suptitle("Síntese Quantitativa: Potencial de Resfriamento (To-Be) vs. Risco de Supressão Arbórea (Hipótese A)", fontsize=12.8, fontweight="bold", color=TEXT_MAIN, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_05_resultados_tobe_hipa.png", bbox_inches="tight", facecolor=BG_DARK)
    plt.close()

    # =========================================================================
    # FIGURA 6: RANKING DOS BAIRROS DE CURITIBA (TEMPERATURA E PONTOS CRÍTICOS)
    # =========================================================================
    b_df = pd.read_csv(RELATORIO_DIR / "estatisticas_por_bairro_curitiba.csv")
    b_main = b_df[b_df["Hectares_Analisados"] >= 45].sort_values("LST_Media_C", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), facecolor=BG_DARK)
    for a in axes:
        style_dark_ax(a)

    # Painel A: LST Média por Bairro
    cols_b = [RED if v >= 37.2 else (AMBER if v >= 36.2 else MINT) for v in b_main["LST_Media_C"]]
    axes[0].barh(b_main["Bairro"], b_main["LST_Media_C"] - 33.0, left=33.0, color=cols_b, height=0.68, alpha=0.9)
    axes[0].axvline(36.14, color="white", linestyle="--", linewidth=1.2, label="Média Regional (36,14 °C)")
    axes[0].set_xlim(33.0, 38.8)
    axes[0].set_xlabel("LST Média do Bairro (°C)", fontsize=10)
    for idx_r, (_, r) in enumerate(b_main.iterrows()):
        axes[0].text(r["LST_Media_C"] + 0.08, idx_r, f"{r['LST_Media_C']:.2f} °C".replace(".", ","), va="center", color=TEXT_MAIN, fontsize=8.2, fontweight="bold")
    axes[0].legend(loc="lower right", facecolor=BG_DARK, edgecolor=GRID_LINE, labelcolor=TEXT_MAIN, fontsize=8.5)
    axes[0].set_title("A) Temperatura Superficial Média por Bairro (≥ 45 ha)", fontsize=11, fontweight="bold", pad=10)

    # Painel B: Concentração dos 82 Hectares Críticos (P1) por Bairro
    b_crit = b_df[b_df["Hectares_Criticos_P1"] > 0].sort_values("Hectares_Criticos_P1", ascending=True)
    b_bars = axes[1].barh(b_crit["Bairro"], b_crit["Hectares_Criticos_P1"], color=ORANGE, height=0.58)
    axes[1].set_xlim(0, 54)
    axes[1].set_xlabel("Quadras Críticas de 1 ha (LST ≥ 38,24 °C e NDVI < 0,20)", fontsize=10)
    for bar in b_bars:
        w = int(bar.get_width())
        pct = (w / 82.0) * 100.0
        axes[1].text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w} ha ({pct:.1f}%)".replace(".", ","), va="center", color=TEXT_MAIN, fontsize=9, fontweight="bold")
    axes[1].set_title("B) Onde Agir: 80,5% dos Pontos Críticos em 2 Bairros", fontsize=11, fontweight="bold", pad=10)

    plt.suptitle("Diagnóstico Territorial por Bairro — Priorização Espacial de Arborização em Curitiba", fontsize=12.8, fontweight="bold", color=TEXT_MAIN, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_06_bairros_prioritarios.png", bbox_inches="tight", facecolor=BG_DARK)
    plt.close()

    print("6 figuras widescreen geradas com sucesso em resultados/canva_slides_100m/!")


if __name__ == "__main__":
    main()

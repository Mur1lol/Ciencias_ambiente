import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
RELATORIO_DIR = BASE_DIR / "relatorio"
SAT_DIR = BASE_DIR / "resultados" / "canva_slides_100m"
OUT_DIR = BASE_DIR / "resultados" / "canva_slides_claro_100m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Paleta clara de alto contraste otimizada para projetor em sala de aula
BG_SLIDE = "#F8FAFC"
BG_PANEL = "#FFFFFF"
GRID_LINE = "#CBD5E1"
BORDER_LINE = "#94A3B8"
TEXT_MAIN = "#0F172A"
TEXT_MUTED = "#334155"
TEAL = "#0F766E"
EMERALD = "#047857"
BLUE = "#1D4ED8"
AMBER = "#B45309"
ORANGE = "#C2410C"
RED = "#B91C1C"

plt.rcParams.update(
    {
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.facecolor": BG_PANEL,
        "figure.facecolor": BG_SLIDE,
        "text.color": TEXT_MAIN,
        "axes.labelcolor": TEXT_MAIN,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "axes.edgecolor": BORDER_LINE,
        "grid.color": GRID_LINE,
    }
)


def point_in_ring(lon, lat, ring):
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def point_in_geom(lon, lat, geom):
    t = geom["type"]
    if t == "Polygon":
        return point_in_ring(lon, lat, geom["coordinates"][0])
    if t == "MultiPolygon":
        return any(point_in_ring(lon, lat, poly[0]) for poly in geom["coordinates"])
    return False


def style_light_ax(ax):
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(BORDER_LINE)
        sp.set_linewidth(1.0)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.65, color=GRID_LINE)


def main():
    df = pd.read_csv(DATA_DIR / "Ilhas_de_Calor_Curitiba_100m.csv")
    with open(DATA_DIR / "bairros_curitiba_centro.geojson", "r", encoding="utf-8") as f:
        gj_bairros = json.load(f)
    with open(RELATORIO_DIR / "modelos_curva_100m.json", "r", encoding="utf-8") as f:
        mod = json.load(f)
    with open(RELATORIO_DIR / "resumo_resultados_100m.json", "r", encoding="utf-8") as f:
        res100 = json.load(f)

    sat_img = np.asarray(Image.open(SAT_DIR / "curitiba_satelite_basemap.png").convert("RGB"))
    with open(SAT_DIR / "curitiba_satelite_extent.json", "r", encoding="utf-8") as f:
        sat_meta = json.load(f)
    sat_extent = sat_meta["extent_lon_lat"]  # [lon_left, lon_right, lat_bottom, lat_top]

    p90 = float(df["LST"].quantile(0.90))
    df["Critica"] = (df["LST"] >= p90) & (df["NDVI"] < 0.20)
    crit_df = df[df["Critica"]]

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

    # Paleta térmica vibrante sobre imagem de satélite (Azul -> Amarelo -> Laranja -> Vermelho escuro)
    thermal_cmap = LinearSegmentedColormap.from_list(
        "sat_thermal",
        [
            (0.00, "#0284c7"),
            (0.24, "#38bdf8"),
            (0.48, "#fde047"),
            (0.72, "#f97316"),
            (0.88, "#dc2626"),
            (1.00, "#7f1d1d"),
        ],
    )

    cx_lon, cy_lat = -49.2733, -25.4284
    lon_min, lon_max = -49.3055, -49.2411
    lat_min, lat_max = -25.4568, -25.4000
    N_G = 320
    glon = np.linspace(lon_min, lon_max, N_G)
    glat = np.linspace(lat_min, lat_max, N_G)
    gx, gy = np.meshgrid(glon, glat)

    m_lat = 110780.0
    m_lon = 111320.0 * math.cos(math.radians(cy_lat))
    circle_mask = np.hypot((gx - cx_lon) * m_lon, (gy - cy_lat) * m_lat) <= 3000.0

    def interp_field(vals):
        zc = griddata((df["longitude"], df["latitude"]), vals, (gx, gy), method="cubic")
        zn = griddata((df["longitude"], df["latitude"]), vals, (gx, gy), method="nearest")
        z = gaussian_filter(np.where(np.isnan(zc), zn, zc), sigma=2.0)
        return np.where(circle_mask, z, np.nan)

    z_asis = interp_field(df["LST"].to_numpy())

    slope_ols = res100["ols_ndvi"]["slope"]
    ndvi_tb3 = np.where(df["Critica"], np.clip(df["NDVI"] + 0.20, 0.06, 0.85), df["NDVI"])
    lst_tb3 = df["LST"] + slope_ols * (ndvi_tb3 - df["NDVI"])
    z_tb3 = interp_field(lst_tb3)

    ndvi_ha3 = np.where(df["NDVI"] >= 0.35, np.clip(df["NDVI"] - 0.20, 0.06, 0.85), df["NDVI"])
    lst_ha3 = df["LST"] + slope_ols * (ndvi_ha3 - df["NDVI"])
    z_ha3 = interp_field(lst_ha3)

    def draw_sat_and_bairros(ax, sat_alpha=1.0):
        ax.imshow(
            sat_img,
            extent=sat_extent,
            origin="upper",
            aspect=1.0 / math.cos(math.radians(cy_lat)),
            alpha=sat_alpha,
            zorder=1,
        )
        for feat in bairros_feats:
            geom = feat["geometry"]
            polys = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
            for ring in polys:
                ax.plot(
                    [p[0] for p in ring],
                    [p[1] for p in ring],
                    color="#ffffff",
                    linewidth=0.9,
                    alpha=0.72,
                    zorder=3,
                    path_effects=[pe.Stroke(linewidth=1.7, foreground="#0f172a", alpha=0.55), pe.Normal()],
                )
        th = np.linspace(0, 2 * np.pi, 240)
        ax.plot(
            cx_lon + (3000.0 / m_lon) * np.cos(th),
            cy_lat + (3000.0 / m_lat) * np.sin(th),
            color="#ffffff",
            linewidth=2.2,
            zorder=4,
            path_effects=[pe.Stroke(linewidth=3.8, foreground="#0f172a", alpha=0.85), pe.Normal()],
        )
        ax.set_xlim(lon_min - 0.0022, lon_max + 0.0022)
        ax.set_ylim(lat_min - 0.0022, lat_max + 0.0022)
        ax.set_xticks([])
        ax.set_yticks([])

    SOURCE_STR = "Fonte: Google Earth Engine (GEE) · Satélites USGS/NASA Landsat 8 e Landsat 9 (Verão 2025/12 – 2026/02) · Imagem base: Esri/Maxar"

    # =========================================================================
    # FIGURA 1 (CAPA): MAPA DE CALOR SOBRE IMAGEM DE SATÉLITE DE CURITIBA
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10.2, 8.3), facecolor=BG_SLIDE)
    style_light_ax(ax)
    ax.grid(False)
    draw_sat_and_bairros(ax, sat_alpha=0.95)
    im1 = ax.imshow(
        z_asis,
        origin="lower",
        extent=[lon_min, lon_max, lat_min, lat_max],
        cmap=thermal_cmap,
        vmin=32.0,
        vmax=40.5,
        alpha=0.60,
        aspect=1.0 / math.cos(math.radians(cy_lat)),
        zorder=2,
    )
    ax.scatter(
        crit_df["longitude"],
        crit_df["latitude"],
        facecolors="none",
        edgecolors="#111827",
        marker="s",
        s=34,
        linewidths=1.5,
        zorder=5,
    )
    ax.scatter(
        crit_df["longitude"],
        crit_df["latitude"],
        facecolors="none",
        edgecolors="#ffffff",
        marker="s",
        s=28,
        linewidths=0.9,
        zorder=6,
        label="82 Quadras Críticas (1 ha: LST ≥ 38,24 °C e NDVI < 0,20)",
    )

    ax.annotate(
        "Passeio Público\n(32,2 °C · Oásis Arbóreo)",
        xy=(-49.2673, -25.4252),
        xytext=(-49.2575, -25.4125),
        color="#065f46",
        fontsize=9.5,
        fontweight="bold",
        zorder=8,
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=2.0),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669", lw=1.5, alpha=0.96),
    )
    ax.annotate(
        "Praça Tiradentes\n(38,6 °C · NDVI 0,14)",
        xy=(-49.2733, -25.4284),
        xytext=(-49.3025, -25.4135),
        color="#991b1b",
        fontsize=9.5,
        fontweight="bold",
        zorder=8,
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=2.0),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.5, alpha=0.96),
    )

    cbar1 = plt.colorbar(im1, ax=ax, fraction=0.042, pad=0.028)
    cbar1.set_label("Temperatura Superficial — LST (°C)", color=TEXT_MAIN, fontsize=10.5, fontweight="bold")
    cbar1.ax.yaxis.set_tick_params(color=TEXT_MAIN, labelcolor=TEXT_MAIN)
    ax.legend(loc="lower left", facecolor="#ffffff", edgecolor=TEXT_MAIN, labelcolor=TEXT_MAIN, framealpha=0.94, fontsize=9.2)
    ax.set_title(
        "Temperatura Superficial (LST) sobre Imagem de Satélite — Curitiba\n(Grade 100 × 100 m · n = 2.870 quadras · Landsat 8 e 9 via GEE · Verão 2025/12–2026/02)",
        fontsize=11.5,
        fontweight="bold",
        pad=11,
        color=TEXT_MAIN,
    )
    fig.text(0.5, 0.008, SOURCE_STR, ha="center", fontsize=8.2, color=TEXT_MUTED, style="italic")
    plt.tight_layout(rect=[0, 0.025, 1, 1])
    plt.savefig(OUT_DIR / "slide_01_capa_satelite_lst.png", bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close()

    # =========================================================================
    # FIGURA 3 (SLIDE 3): LADO A LADO — SATÉLITE REAL vs. MAPA TÉRMICO ORBITAL
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.3), facecolor=BG_SLIDE)

    # Painel A: Satélite puro mostrando árvores x concreto
    axes[0].grid(False)
    draw_sat_and_bairros(axes[0], sat_alpha=1.0)
    for lbl, lx, ly, col_bg, col_fg in [
        ("Bigorrilho\n(34,5 °C)", -49.2955, -25.4325, "#ecfdf5", "#065f46"),
        ("Passeio Público\n(32,2 °C)", -49.2673, -25.4252, "#ecfdf5", "#065f46"),
        ("Centro\n(46 ha críticos)", -49.2725, -25.4335, "#fef2f2", "#991b1b"),
        ("Rebouças\n(20 ha críticos)", -49.2675, -25.4435, "#fef2f2", "#991b1b"),
        ("Jardim Botânico /\nRodoferroviária (37,7 °C)", -49.2535, -25.4385, "#fffbeb", "#92400e"),
    ]:
        axes[0].text(
            lx,
            ly,
            lbl,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=col_fg,
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.24", facecolor=col_bg, edgecolor=col_fg, lw=1.1, alpha=0.92),
        )
    axes[0].set_title("A) Imagem de Satélite Real (Cobertura Urbana e Áreas Verdes)", fontsize=11.2, fontweight="bold", pad=9)

    # Painel B: LST sobre satélite + 82 pontos críticos
    axes[1].grid(False)
    draw_sat_and_bairros(axes[1], sat_alpha=0.92)
    im3 = axes[1].imshow(
        z_asis,
        origin="lower",
        extent=[lon_min, lon_max, lat_min, lat_max],
        cmap=thermal_cmap,
        vmin=32.0,
        vmax=40.5,
        alpha=0.62,
        aspect=1.0 / math.cos(math.radians(cy_lat)),
        zorder=2,
    )
    axes[1].scatter(crit_df["longitude"], crit_df["latitude"], facecolors="none", edgecolors="#111827", marker="s", s=26, linewidths=1.3, zorder=5)
    axes[1].scatter(
        crit_df["longitude"],
        crit_df["latitude"],
        facecolors="none",
        edgecolors="#ffffff",
        marker="s",
        s=21,
        linewidths=0.8,
        zorder=6,
        label="82 Pontos Críticos (LST ≥ 38,24 °C e NDVI < 0,20)",
    )
    axes[1].legend(loc="lower left", facecolor="#ffffff", edgecolor=TEXT_MAIN, framealpha=0.94, fontsize=8.3)
    axes[1].set_title("B) Temperatura Superficial (LST Landsat 8/9) sobre Satélite", fontsize=11.2, fontweight="bold", pad=9)

    cbar3 = fig.colorbar(im3, ax=axes.ravel().tolist(), fraction=0.024, pad=0.02)
    cbar3.set_label("LST (°C)", color=TEXT_MAIN, fontweight="bold")
    fig.text(0.5, 0.01, SOURCE_STR, ha="center", fontsize=8.4, color=TEXT_MUTED, style="italic")
    plt.savefig(OUT_DIR / "slide_03_satelite_vs_mapa_termico.png", bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close()

    # =========================================================================
    # FIGURA 4 (SLIDE 4): GRÁFICO DE CORRELAÇÃO E CURVA NÃO LINEAR (FUNDO CLARO)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11.2, 6.5), facecolor=BG_SLIDE)
    style_light_ax(ax)

    reg_df = df[~df["Critica"]]
    ax.scatter(reg_df["NDVI"], reg_df["LST"], c="#2563eb", s=11, alpha=0.32, edgecolors="none", label="Quadras regulares de 1 ha (n = 2.788)")
    ax.scatter(crit_df["NDVI"], crit_df["LST"], c="#dc2626", s=24, alpha=0.92, edgecolors="#7f1d1d", linewidths=0.4, label="82 Pontos Críticos (LST ≥ 38,24 °C e NDVI < 0,20)")

    lut = mod["lut_ndvi"]
    xg = np.linspace(0.05, 0.05 + 0.005 * (len(lut["spline"]) - 1), len(lut["spline"]))
    ax.fill_between(xg, lut["spline_low"], lut["spline_high"], color="#0d9488", alpha=0.22, label="IC 95% (Bootstrap Espacial em blocos de 1 km)")
    ax.plot(xg, lut["ols"], color="#1e293b", linestyle="--", linewidth=2.2, label="Modelo Linear OLS: LST = 37,92 − 5,37·NDVI (R² = 0,170)")
    ax.plot(xg, lut["spline"], color="#0f766e", linewidth=3.3, label="Curva Não Linear (Spline Cúbica, R² = 0,190)")

    ax.axhline(p90, color="#b45309", linestyle=":", linewidth=1.5, alpha=0.85)
    ax.axvline(0.20, color="#b45309", linestyle=":", linewidth=1.5, alpha=0.85)

    ax.text(
        0.28,
        42.5,
        "Platô Urbano Misto\n(NDVI 0,20–0,35)\nInclinação: −1,87 °C/NDVI",
        color=TEXT_MAIN,
        fontsize=9.0,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor=BORDER_LINE, lw=1.2),
    )
    ax.text(
        0.64,
        38.7,
        "Dossel Arbóreo Denso\n(NDVI > 0,45)\nInclinação: −9,80 °C/NDVI",
        color="#065f46",
        fontsize=9.2,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669", lw=1.5),
    )

    ax.set_xlim(0.04, 0.88)
    ax.set_ylim(28.8, 45.6)
    ax.set_xlabel("NDVI — Índice de Vegetação por Diferença Normalizada (Landsat 8/9 · 30 m)", fontsize=10.8, fontweight="bold")
    ax.set_ylabel("Temperatura Superficial — LST (°C · TIRS 100 m)", fontsize=10.8, fontweight="bold")
    ax.set_title(
        "Evidência Empírica: Relação Não Linear entre Cobertura Vegetal (NDVI) e Temperatura (LST)\n(Pearson r = −0,412, p = 4,1 × 10⁻¹¹⁸ · n = 2.870 quadras · GEE Verão 2025/12–2026/02)",
        fontsize=11.8,
        fontweight="bold",
        pad=11,
    )
    ax.legend(loc="lower left", facecolor="#ffffff", edgecolor=BORDER_LINE, labelcolor=TEXT_MAIN, framealpha=0.96, fontsize=9.2)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_04_correlacao_nao_linear.png", bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close()

    # =========================================================================
    # FIGURA 5 (SLIDE 5): MATRIZ DE CORRELAÇÕES + VALIDAÇÃO ESPACIAL (CLARO)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), facecolor=BG_SLIDE)
    for a in axes:
        style_light_ax(a)

    corr_mat = df[["LST", "NDVI", "NDBI"]].corr()
    axes[0].grid(False)
    axes[0].imshow(corr_mat, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_yticks([0, 1, 2])
    axes[0].set_xticklabels(["LST (°C)", "NDVI", "NDBI"], color=TEXT_MAIN, fontweight="bold", fontsize=10.5)
    axes[0].set_yticklabels(["LST (°C)", "NDVI", "NDBI"], color=TEXT_MAIN, fontweight="bold", fontsize=10.5)
    for i in range(3):
        for j in range(3):
            val = corr_mat.iloc[i, j]
            axes[0].text(
                j,
                i,
                f"{val:+.3f}".replace(".", ","),
                ha="center",
                va="center",
                color="white" if abs(val) > 0.55 else TEXT_MAIN,
                fontsize=12.5,
                fontweight="bold",
            )
    axes[0].set_title("A) Correlações de Pearson (VIF NDVI×NDBI = 5,98)", fontsize=11.5, fontweight="bold", pad=10)

    cv_df = pd.read_csv(RELATORIO_DIR / "resultados_validacao_espacial.csv")
    sub_cv = cv_df[cv_df["Esquema_CV"] == "GroupKFold README (~1 km graus)"].iloc[[0, 1, 2, 4]]
    nomes_m = ["Referência\n(Média)", "OLS Simples\n(NDVI)", "OLS Simples\n(NDBI)", "Ridge α=10\n(NDVI+NDBI)"]
    rmses = sub_cv["RMSE_C"].to_numpy()
    r2s = sub_cv["R2"].to_numpy()

    y_pos = np.arange(len(nomes_m))
    bars = axes[1].barh(y_pos, rmses, height=0.52, color=["#64748b", "#2563eb", "#d97706", "#0f766e"], alpha=0.92, edgecolor=TEXT_MAIN, linewidth=0.7)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(nomes_m, color=TEXT_MAIN, fontweight="bold", fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 2.22)
    axes[1].set_xlabel("Erro RMSE nos Blocos Espaciais de Teste (°C — menor é melhor)", fontsize=10.2, fontweight="bold")
    for b, r2v in zip(bars, r2s):
        axes[1].text(
            b.get_width() + 0.04,
            b.get_y() + b.get_height() / 2,
            f"RMSE: {b.get_width():.2f} °C  |  R²: {r2v:+.3f}".replace(".", ","),
            va="center",
            color=TEXT_MAIN,
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_title("B) Validação Cruzada Espacial (GroupKFold 1 km)", fontsize=11.5, fontweight="bold", pad=10)

    plt.suptitle("Diagnóstico Espectral e Validação sob Autocorrelação Espacial (I de Moran = +0,732 · Landsat 8/9 GEE)", fontsize=12.8, fontweight="bold", color=TEXT_MAIN, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_05_correlacoes_e_validacao.png", bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close()

    # =========================================================================
    # FIGURA 6 (SLIDE 6): MAPAS COMPARATIVOS ANTES | DEPOIS SOBRE SATÉLITE
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.3), facecolor=BG_SLIDE)
    mid_col = N_G // 2
    split_tb3 = np.where(np.arange(N_G)[None, :] < mid_col, z_asis, z_tb3)
    split_ha3 = np.where(np.arange(N_G)[None, :] < mid_col, z_asis, z_ha3)

    for ax, z_sp, tit, right_lbl, r_bg, r_fg in [
        (axes[0], split_tb3, "A) Mitigação: Estado Atual vs. Cenário To-Be 3\n(+0,20 NDVI nos 82 Pontos Críticos → −1,08 °C)", "TO-BE 3", "#ecfdf5", "#065f46"),
        (axes[1], split_ha3, "B) Supressão: Estado Atual vs. Hipótese A3\n(−0,20 NDVI nas Áreas Verdes → +1,08 °C)", "HIPÓTESE A3", "#fef2f2", "#991b1b"),
    ]:
        ax.grid(False)
        draw_sat_and_bairros(ax, sat_alpha=0.92)
        im_s = ax.imshow(
            z_sp,
            origin="lower",
            extent=[lon_min, lon_max, lat_min, lat_max],
            cmap=thermal_cmap,
            vmin=32.0,
            vmax=40.5,
            alpha=0.62,
            aspect=1.0 / math.cos(math.radians(cy_lat)),
            zorder=2,
        )
        ax.axvline(cx_lon, color="#0f172a", linewidth=4.2, zorder=6)
        ax.axvline(cx_lon, color="#ffffff", linewidth=2.2, zorder=7)
        ax.text(
            cx_lon - 0.0018,
            lat_max - 0.0025,
            "ATUAL",
            ha="right",
            va="top",
            color=TEXT_MAIN,
            fontsize=9.2,
            fontweight="bold",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff", edgecolor=TEXT_MAIN, lw=1.2, alpha=0.95),
        )
        ax.text(
            cx_lon + 0.0018,
            lat_max - 0.0025,
            right_lbl,
            ha="left",
            va="top",
            color=r_fg,
            fontsize=9.2,
            fontweight="bold",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=r_bg, edgecolor=r_fg, lw=1.4, alpha=0.95),
        )
        ax.set_title(tit, fontsize=11.2, fontweight="bold", pad=9)

    cbar6 = fig.colorbar(im_s, ax=axes.ravel().tolist(), fraction=0.024, pad=0.02)
    cbar6.set_label("LST (°C)", color=TEXT_MAIN, fontweight="bold")
    fig.text(0.5, 0.01, SOURCE_STR, ha="center", fontsize=8.4, color=TEXT_MUTED, style="italic")
    plt.savefig(OUT_DIR / "slide_06_comparativo_split_satelite.png", bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close()

    # =========================================================================
    # FIGURA 7 (SLIDE 7): GRÁFICO SÍNTESE DOS CENÁRIOS TO-BE E HIPÓTESE A (CLARO)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), facecolor=BG_SLIDE)
    for a in axes:
        style_light_ax(a)

    c_labels = ["To-Be 1\n(+0,05)", "To-Be 2\n(+0,10)", "To-Be 3\n(+0,20)", "Hip. A1\n(−0,05)", "Hip. A2\n(−0,10)", "Hip. A3\n(−0,20)", "Hip. A4\n(até 0,20)"]
    vals_d = np.array([-0.269, -0.537, -1.075, 0.269, 0.537, 1.075, 1.387])
    ci_min = np.array([-0.347, -0.694, -1.388, 0.183, 0.367, 0.733, 0.946])
    ci_max = np.array([-0.183, -0.367, -0.733, 0.347, 0.694, 1.388, 1.792])
    yerr_low = vals_d - ci_min
    yerr_high = ci_max - vals_d

    bar_cols = ["#2563eb", "#1d4ed8", "#0f766e", "#d97706", "#ea580c", "#dc2626", "#991b1b"]
    x_p = np.arange(len(c_labels))
    axes[0].bar(x_p, vals_d, color=bar_cols, width=0.56, alpha=0.92, edgecolor=TEXT_MAIN, linewidth=0.8)
    axes[0].errorbar(x_p, vals_d, yerr=[yerr_low, yerr_high], fmt="none", ecolor=TEXT_MAIN, elinewidth=1.6, capsize=4)
    axes[0].axhline(0, color=TEXT_MAIN, linewidth=1.2)
    axes[0].set_xticks(x_p)
    axes[0].set_xticklabels(c_labels, fontsize=8.8, fontweight="bold")
    axes[0].set_ylim(-1.82, 2.22)
    axes[0].set_ylabel("ΔLST Média na Área Alterada (°C)", fontsize=10.2, fontweight="bold")
    for xi, v in enumerate(vals_d):
        offset = -0.25 if v < 0 else 0.18
        axes[0].text(xi, v + offset, f"{v:+.2f} °C".replace(".", ","), ha="center", va="center", color=TEXT_MAIN, fontsize=8.8, fontweight="bold")
    axes[0].set_title("A) Variação Térmica Local (± IC 95% Bootstrap Espacial)", fontsize=11.3, fontweight="bold", pad=10)

    scen_n = ["As-Is", "To-Be 1", "To-Be 2", "To-Be 3", "Hip. A2", "Hip. A3"]
    crit_counts = [82, 39, 4, 0, 82, 162]
    hot_counts = [287, 271, 257, 234, 322, 392]
    x2 = np.arange(len(scen_n))
    axes[1].plot(x2, hot_counts, marker="s", color="#d97706", linewidth=2.6, markersize=7, label="Quadras ≥ P90 (38,24 °C)")
    axes[1].plot(x2, crit_counts, marker="o", color="#0f766e", linewidth=2.9, markersize=7, label="Pontos Críticos (≥ P90 e NDVI < 0,20)")
    for xi, (hc, cc) in enumerate(zip(hot_counts, crit_counts)):
        axes[1].text(xi, hc + 14, str(hc), ha="center", color="#92400e", fontsize=9.2, fontweight="bold")
        axes[1].text(xi, max(cc - 28, -22), str(cc), ha="center", color="#065f46", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(scen_n, fontweight="bold")
    axes[1].set_ylim(-38, 450)
    axes[1].set_ylabel("Quantidade de Quadras de 1 ha", fontsize=10.2, fontweight="bold")
    axes[1].legend(loc="upper left", facecolor="#ffffff", edgecolor=BORDER_LINE, labelcolor=TEXT_MAIN, fontsize=9)
    axes[1].set_title("B) Impacto no Total de Pontos Críticos e Quadras Quentes", fontsize=11.3, fontweight="bold", pad=10)

    plt.suptitle("Síntese Quantitativa: Potencial de Resfriamento (To-Be) vs. Risco de Supressão Arbórea (Hipótese A)", fontsize=12.8, fontweight="bold", color=TEXT_MAIN, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_07_resultados_tobe_hipa.png", bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close()

    # =========================================================================
    # FIGURA 8 (SLIDE 8): RANKING POR BAIRRO DE CURITIBA (CLARO)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), facecolor=BG_SLIDE)
    for a in axes:
        style_light_ax(a)

    b_df = pd.read_csv(RELATORIO_DIR / "estatisticas_por_bairro_curitiba.csv")
    b_big = b_df[b_df["Hectares_Analisados"] >= 45].sort_values("LST_Media_C", ascending=True)

    cols_b = ["#0f766e" if v < 36.2 else ("#d97706" if v < 37.2 else "#dc2626") for v in b_big["LST_Media_C"]]
    axes[0].barh(b_big["Bairro"], b_big["LST_Media_C"] - 33.0, left=33.0, color=cols_b, height=0.68, alpha=0.92, edgecolor=TEXT_MAIN, linewidth=0.6)
    axes[0].axvline(36.137, color=TEXT_MAIN, linestyle="--", linewidth=1.4, label="Média Regional (36,14 °C)")
    axes[0].set_xlim(33.0, 39.1)
    axes[0].set_xlabel("LST Média do Bairro (°C)", fontsize=10.2, fontweight="bold")
    for idx_b, (_, r_b) in enumerate(b_big.iterrows()):
        axes[0].text(r_b["LST_Media_C"] + 0.08, idx_b, f"{r_b['LST_Media_C']:.2f} °C".replace(".", ","), va="center", color=TEXT_MAIN, fontsize=8.4, fontweight="bold")
    axes[0].legend(loc="lower right", facecolor="#ffffff", edgecolor=BORDER_LINE, labelcolor=TEXT_MAIN, fontsize=8.8)
    axes[0].set_title("A) Temperatura Superficial Média por Bairro (≥ 45 ha)", fontsize=11.3, fontweight="bold", pad=10)

    b_crit = b_df[b_df["Hectares_Criticos_P1"] > 0].sort_values("Hectares_Criticos_P1", ascending=True)
    axes[1].barh(b_crit["Bairro"], b_crit["Hectares_Criticos_P1"], color="#ea580c", height=0.6, alpha=0.92, edgecolor=TEXT_MAIN, linewidth=0.7)
    axes[1].set_xlim(0, 56)
    axes[1].set_xlabel("Quadras Críticas de 1 ha (LST ≥ 38,24 °C e NDVI < 0,20)", fontsize=10.2, fontweight="bold")
    for idx_b, (_, r_b) in enumerate(b_crit.iterrows()):
        pct_c = 100.0 * r_b["Hectares_Criticos_P1"] / 82.0
        axes[1].text(r_b["Hectares_Criticos_P1"] + 0.8, idx_b, f"{int(r_b['Hectares_Criticos_P1'])} ha ({pct_c:.1f}%)".replace(".", ","), va="center", color=TEXT_MAIN, fontsize=9.2, fontweight="bold")
    axes[1].set_title("B) Onde Agir: 80,5% dos Pontos Críticos em 2 Bairros", fontsize=11.3, fontweight="bold", pad=10)

    plt.suptitle("Diagnóstico Territorial por Bairro — Priorização Espacial de Arborização em Curitiba", fontsize=12.8, fontweight="bold", color=TEXT_MAIN, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide_08_bairros_prioritarios.png", bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close()

    print("6 figuras claras com satélite geradas com sucesso em resultados/canva_slides_claro_100m/!")


if __name__ == "__main__":
    main()

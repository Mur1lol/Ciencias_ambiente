"""
Gera:
1. Mapas de Calor Contínuos (Superfície Termal Suavizada por Interpolação Gaussiana / Kernel no espaço UTM 10 m)
   - Imagem GeoPNG georreferenciada (.png + .pgw world file + .aux.xml) em EPSG:3857 para abrir diretamente no QGIS como Mapa de Calor contínuo (sem bordas de grade!)
   - Imagem estática de alta resolução do Mapa de Calor Contínuo As-Is vs. To-Be.
2. Camada de Pontos (Centroides em EPSG:3857) configurada com renderizador nativo de Mapa de Calor / Gradiente Contínuo no QGIS.
"""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
import matplotlib.cm as cm

BASE_DIR = Path(__file__).resolve().parent
CSV_100M = BASE_DIR / "data" / "Ilhas_de_Calor_Curitiba_100m.csv"
QGIS_DIR = BASE_DIR / "resultados" / "qgis"
GRAFICOS_DIR = BASE_DIR / "resultados" / "graficos"


def wgs84_to_epsg3857_vec(lon_deg: np.ndarray, lat_deg: np.ndarray):
    r_major = 6378137.0
    x = r_major * np.radians(lon_deg)
    y = r_major * np.log(np.tan(np.pi / 4.0 + np.radians(lat_deg) / 2.0))
    return x, y


def write_continuous_heatmap_raster(xs, ys, vals, cx, cy, r_3857, out_png: Path, vmin=31.0, vmax=41.5, cmap_name="Spectral_r"):
    """
    Interpola uma superfície contínua suave (resolução de ~10 m em EPSG:3857) dentro do círculo de 3 km
    e salva como PNG RGBA transparente + World File (.pgw) + CRS (.png.aux.xml) para o QGIS carregar
    como camada Raster de Mapa de Calor Contínuo.
    """
    pixel_size = 10.0  # 10 metros em Web Mercator
    xmin = cx - r_3857 - 150.0
    xmax = cx + r_3857 + 150.0
    ymin = cy - r_3857 - 150.0
    ymax = cy + r_3857 + 150.0

    grid_x = np.arange(xmin, xmax, pixel_size)
    grid_y = np.arange(ymax, ymin, -pixel_size)  # De cima (Norte) para baixo (Sul)
    gx, gy = np.meshgrid(grid_x, grid_y)

    # Interpolação cúbica + preenchimento nearest nas bordas + suavização Gaussiana (sigma = 65 m)
    z_cubic = griddata((xs, ys), vals, (gx, gy), method="cubic")
    z_near = griddata((xs, ys), vals, (gx, gy), method="nearest")
    z = np.where(np.isnan(z_cubic), z_near, z_cubic)
    z_smooth = gaussian_filter(z, sigma=6.5)

    # Máscara circular suave da região de estudo
    dist = np.hypot(gx - cx, gy - cy)
    inside_mask = dist <= r_3857

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(norm(z_smooth))
    # Transparência: 0.72 dentro do círculo, 0.0 fora do círculo
    rgba[..., 3] = np.where(inside_mask, 0.72, 0.0)

    plt.imsave(out_png, rgba)

    # World file (.pgw) para georreferenciamento exato no QGIS
    pgw_path = out_png.with_suffix(".pgw")
    with open(pgw_path, "w", encoding="utf-8") as f:
        f.write(f"{pixel_size:.6f}\n0.000000\n0.000000\n{-pixel_size:.6f}\n{xmin + pixel_size / 2.0:.6f}\n{ymax - pixel_size / 2.0:.6f}\n")

    # Arquivo auxiliar GDAL (.png.aux.xml) declarando EPSG:3857 para o QGIS não perguntar CRS
    aux_path = Path(str(out_png) + ".aux.xml")
    wkt_3857 = (
        'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",'
        'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
        'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
        'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],'
        'PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],'
        'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
        'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","3857"]]'
    )
    with open(aux_path, "w", encoding="utf-8") as f:
        f.write(f"<PAMDataset>\n  <SRS>{wkt_3857}</SRS>\n</PAMDataset>\n")

    return z_smooth, inside_mask, (xmin, xmax, ymin, ymax)


def main():
    df = pd.read_csv(CSV_100M)
    xs, ys = wgs84_to_epsg3857_vec(df["longitude"].to_numpy(), df["latitude"].to_numpy())
    cx, cy = wgs84_to_epsg3857_vec(np.array([-49.2733]), np.array([-25.4284]))
    cx, cy = float(cx[0]), float(cy[0])
    # Raio de 3000m reais em Curitiba (lat -25.4284) equivale a 3000 / cos(25.4284°) = 3321.5 m em EPSG:3857
    r_3857 = 3000.0 / math.cos(math.radians(-25.4284))

    limiar_p90 = float(df["LST"].quantile(0.90))
    df["Critica"] = (df["LST"] >= limiar_p90) & (df["NDVI"] < 0.20)
    slope_ols = -5.3730
    ndvi_tobe3 = np.where(df["Critica"], np.clip(df["NDVI"] + 0.20, -1.0, 0.85), df["NDVI"])
    df["LST_ToBe_3"] = df["LST"] + slope_ols * (ndvi_tobe3 - df["NDVI"])

    print("1. Gerando Rasters de Mapa de Calor Contínuo (As-Is e To-Be 3) para o QGIS...")
    z_asis, mask, extent = write_continuous_heatmap_raster(
        xs, ys, df["LST"].to_numpy(), cx, cy, r_3857,
        QGIS_DIR / "mapa_calor_continuo_LST_AsIs.png", vmin=31.5, vmax=41.0, cmap_name="RdYlBu_r"
    )
    z_tobe3, _, _ = write_continuous_heatmap_raster(
        xs, ys, df["LST_ToBe_3"].to_numpy(), cx, cy, r_3857,
        QGIS_DIR / "mapa_calor_continuo_LST_ToBe3.png", vmin=31.5, vmax=41.0, cmap_name="RdYlBu_r"
    )

    # Salvar também camada de pontos em EPSG:3857 para uso com o renderizador Heatmap nativo do QGIS
    features_pts = []
    for (_, row), x, y in zip(df.iterrows(), xs, ys):
        features_pts.append({
            "type": "Feature",
            "properties": {
                "id": str(row["id"]),
                "LST": round(float(row["LST"]), 3),
                "NDVI": round(float(row["NDVI"]), 4),
                "NDBI": round(float(row["NDBI"]), 4),
                "Critica": int(bool(row["Critica"])),
                "Excesso_Calor": round(max(0.0, float(row["LST"]) - 34.0), 3),
            },
            "geometry": {"type": "Point", "coordinates": [round(float(x), 2), round(float(y), 2)]}
        })
    with open(QGIS_DIR / "pontos_ilhas_calor_3857.geojson", "w", encoding="utf-8") as f:
        json.dump({
            "type": "FeatureCollection",
            "name": "Pontos_Ilhas_de_Calor_Curitiba_3857",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3857"}},
            "features": features_pts
        }, f)

    # Figura Comparativa do Mapa de Calor Contínuo (Sem Grades!)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), facecolor="white")
    z_a_plot = np.where(mask, z_asis, np.nan)
    z_t_plot = np.where(mask, z_tobe3, np.nan)

    for ax, z_data, tit in [
        (axes[0], z_a_plot, "A) Mapa de Calor Contínuo As-Is (Observado)"),
        (axes[1], z_t_plot, "B) Mapa de Calor Contínuo To-Be 3 (+0,20 NDVI nos Hotspots Críticos)"),
    ]:
        im = ax.imshow(z_data, cmap="RdYlBu_r", vmin=31.5, vmax=41.0, extent=[extent[0]/1000, extent[1]/1000, extent[2]/1000, extent[3]/1000])
        ax.contour(
            np.linspace(extent[0]/1000, extent[1]/1000, z_data.shape[1]),
            np.linspace(extent[3]/1000, extent[2]/1000, z_data.shape[0]),
            z_data, levels=[35.0, 37.0, 38.24, 39.5], colors="black", linewidths=0.6, alpha=0.45
        )
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Temperatura Superficial — LST (°C)")
        ax.set_title(tit, fontsize=12, fontweight="bold")
        ax.set_xlabel("Web Mercator X (km)")
        ax.set_ylabel("Web Mercator Y (km)")

    plt.suptitle("Superfície Térmica Contínua (Mapa de Calor Interpolado + Isotermas) — Região Central de Curitiba", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "11_mapa_calor_continuo_isotermas.png", bbox_inches="tight", facecolor="white")
    plt.close()
    print("Rasters de Mapa de Calor Contínuo gerados com sucesso!")


if __name__ == "__main__":
    main()

import os
import glob
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

# Configuración Global
DATA_DIR = "output/data"
RESULTS_DIR = "output/results"
CURRENT_CLIMATE_DIR = os.path.join(DATA_DIR, "current")
FUTURE_CLIMATE_DIR = os.path.join(DATA_DIR, "future")

def setup_directories():
    os.makedirs(RESULTS_DIR, exist_ok=True)

def load_area_shapefile(filepath):
    if not os.path.exists(filepath): return None
    try:
        gdf = gpd.read_file(filepath)
        if gdf.crs != "EPSG:4326": gdf = gdf.to_crs("EPSG:4326")
        return gdf
    except: return None

def extract_bio_number(filename):
    match = re.search(r'bio_?(\d+)', filename)
    if match: return int(match.group(1))
    return 0

def get_raster_files(directory):
    files = glob.glob(os.path.join(directory, "*.tif"))
    return sorted(files, key=lambda f: extract_bio_number(os.path.basename(f)))

def simulate_ndvi(bio1_temp, bio12_precip):
    # Modelo NDVI simplificado
    p_norm = np.clip(bio12_precip / 3000.0, 0, 1)
    veg_p = 1 / (1 + np.exp(-10 * (p_norm - 0.2)))
    t_opt = 25
    veg_t = np.exp(-((bio1_temp - t_opt)**2) / (2 * 10**2))
    ndvi = veg_p * veg_t
    return 0.1 + (0.8 * ndvi)

def get_climate_stack_masked(raster_files, area_shape, is_multiband=False):
    if is_multiband:
         if not os.path.exists(raster_files): return None, None, None
         with rasterio.open(raster_files) as src:
            out_image, out_transform = mask(src, area_shape.geometry, crop=True, all_touched=True)
            meta = src.meta.copy()
            meta.update({"height": out_image.shape[1], "width": out_image.shape[2], "transform": out_transform})
            # Handle potential nan values in input
            out_image[out_image == meta['nodata']] = np.nan
            return out_image, meta, (out_image.shape[1], out_image.shape[2])
    else:
        if not raster_files: return None, None, None
        with rasterio.open(raster_files[0]) as src:
             out_image, out_transform = mask(src, area_shape.geometry, crop=True, all_touched=True)
             meta = src.meta.copy()
             meta.update({"height": out_image.shape[1], "width": out_image.shape[2], "transform": out_transform})
             shape = out_image.shape
             
        stack = np.empty((len(raster_files), shape[1], shape[2]), dtype=np.float32)
        for i, f in enumerate(raster_files):
            with rasterio.open(f) as src:
                d, _ = mask(src, area_shape.geometry, crop=True, all_touched=True)
                d = d.astype(np.float32)
                d[d == src.nodata] = np.nan
                stack[i, :, :] = d[0]
        
        return stack, meta, (shape[1], shape[2])

def main():
    print("Generando visualizaciones de NDVI...")
    setup_directories()
    gdf_area = load_area_shapefile("output/data/area/Area de Estudio.shp")
    if gdf_area is None: return

    # 1. Cargar Datos Actuales
    current_rasters = get_raster_files(CURRENT_CLIMATE_DIR)
    if not current_rasters: return
    bio_indices = {extract_bio_number(os.path.basename(f)): i for i, f in enumerate(current_rasters)}
    
    stack_cur, meta, shape = get_climate_stack_masked(current_rasters, gdf_area, False)
    ndvi_cur = simulate_ndvi(stack_cur[bio_indices[1], :, :], stack_cur[bio_indices[12], :, :])
    
    # 2. Cargar Datos Futuros
    f_files = glob.glob(os.path.join(FUTURE_CLIMATE_DIR, "*.tif"))
    if not f_files: return
    stack_fut, _, _ = get_climate_stack_masked(f_files[0], gdf_area, True)
    ndvi_fut = simulate_ndvi(stack_fut[0, :, :], stack_fut[11, :, :])
    
    # Mascara Comun (NaNs)
    mask_common = np.isnan(ndvi_cur) | np.isnan(ndvi_fut)
    ndvi_cur[mask_common] = np.nan
    ndvi_fut[mask_common] = np.nan
    
    # 3. Calcular Diferencia
    ndvi_diff = ndvi_fut - ndvi_cur
    
    # Año Medio: 1985 (1970-2000) -> 2070 (2061-2080) = ~85 años
    years_diff = 85.0
    ndvi_rate = ndvi_diff / years_diff
    
    # --- GRAFICO 1: Mapas Espaciales ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Actual
    im1 = axes[0].imshow(ndvi_cur, cmap='YlGn', vmin=0, vmax=1)
    axes[0].set_title("NDVI Potencial - Actual (1970-2000)")
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # Futuro
    im2 = axes[1].imshow(ndvi_fut, cmap='YlGn', vmin=0, vmax=1)
    axes[1].set_title("NDVI Potencial - Futuro (2061-2080)")
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Cambio
    # Usar divergente centrado en 0
    max_abs = np.nanmax(np.abs(ndvi_diff))
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
    im3 = axes[2].imshow(ndvi_diff, cmap='BrBG', norm=norm)
    axes[2].set_title("Cambio Neto (Futuro - Actual)")
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04, label="Delta NDVI")
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ndvi_maps.png"), dpi=200)
    print("Mapa guardado: ndvi_maps.png")
    plt.close()

    # --- GRAFICO 2: Distribución Comparativa ---
    plt.figure(figsize=(10, 6))
    
    # Aplanar y limpiar
    vals_cur = ndvi_cur[~np.isnan(ndvi_cur)]
    vals_fut = ndvi_fut[~np.isnan(ndvi_fut)]
    
    df_dist = pd.DataFrame({
        'Valor NDVI': np.concatenate([vals_cur, vals_fut]),
        'Periodo': ['Actual'] * len(vals_cur) + ['Futuro'] * len(vals_fut)
    })
    
    sns.kdeplot(data=df_dist, x='Valor NDVI', hue='Periodo', fill=True, common_norm=False, palette=['green', 'orange'])
    plt.title("Distribución de Valores de NDVI Potencial")
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(RESULTS_DIR, "ndvi_distribution.png"), dpi=200)
    print("Gráfico Distribución guardado: ndvi_distribution.png")
    plt.close()
    
    # --- GRAFICO 3: Tasa de Cambio Anual ---
    plt.figure(figsize=(8, 6))
    max_rate = np.nanmax(np.abs(ndvi_rate))
    norm_rate = TwoSlopeNorm(vmin=-max_rate, vcenter=0, vmax=max_rate)
    
    plt.imshow(ndvi_rate, cmap='RdBu', norm=norm_rate) # RdBu: Rojo=Negativo(Secado), Azul=Positivo(Reverdecimiento)
    plt.title("Tasa de Cambio Estimada de NDVI (por Año)")
    plt.axis('off')
    cbar = plt.colorbar(label="Cambio de NDVI / Año")
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ndvi_annual_rate_map.png"), dpi=200)
    print("Mapa Tasa Anual guardado: ndvi_annual_rate_map.png")
    plt.close()

    # --- GRAFICO 4: Barras de Tendencia Decenal ---
    print("Generando gráficos de barras de tendencia...")
    trend_file = os.path.join(RESULTS_DIR, "tabla_tendencia_ndvi_decenal.csv")
    if os.path.exists(trend_file):
        df_trend = pd.read_csv(trend_file)
        
        # Melt para facilitar plot con seaborn si quisieramos agrupado, 
        # pero aqui haremos subplots por estadistica
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Mean
        sns.barplot(data=df_trend, x='Año', y='Mean', ax=axes[0, 0], palette="Greens_d")
        axes[0, 0].set_title("Evolución de NDVI Medio")
        axes[0, 0].set_ylim(bottom=df_trend['Mean'].min() * 0.9, top=df_trend['Mean'].max() * 1.1)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Min
        sns.barplot(data=df_trend, x='Año', y='Min', ax=axes[0, 1], palette="Reds_d")
        axes[0, 1].set_title("Evolución de NDVI Mínimo")
        axes[0, 1].set_ylim(bottom=df_trend['Min'].min() * 0.9, top=df_trend['Min'].max() * 1.1)
        axes[0, 1].tick_params(axis='x', rotation=45)

        # Max
        sns.barplot(data=df_trend, x='Año', y='Max', ax=axes[1, 0], palette="Blues_d")
        axes[1, 0].set_title("Evolución de NDVI Máximo")
        axes[1, 0].set_ylim(bottom=df_trend['Max'].min() * 0.9, top=df_trend['Max'].max() * 1.1)
        axes[1, 0].tick_params(axis='x', rotation=45)

        # Std
        sns.barplot(data=df_trend, x='Año', y='Std', ax=axes[1, 1], palette="Purples_d")
        axes[1, 1].set_title("Evolución de Desviación Estándar NDVI")
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "ndvi_trend_bars.png"), dpi=200)
        print("Gráfico Barras Tendencia guardado: ndvi_trend_bars.png")
        plt.close()
    else:
        print(f"Advertencia: No se encontró {trend_file}, saltando gráfico de barras.")

if __name__ == "__main__":
    main()

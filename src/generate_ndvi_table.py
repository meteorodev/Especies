import os
import glob
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask

# Configuración Global
DATA_DIR = "output/data"
RESULTS_DIR = "output/results"
CURRENT_CLIMATE_DIR = os.path.join(DATA_DIR, "current")
FUTURE_CLIMATE_DIR = os.path.join(DATA_DIR, "future")

def setup_directories():
    os.makedirs(RESULTS_DIR, exist_ok=True)

def load_area_shapefile(filepath):
    print(f"Cargando área de estudio: {filepath}")
    if not os.path.exists(filepath):
        print("Error: No se encontró el shapefile del área de estudio.")
        return None
    try:
        gdf = gpd.read_file(filepath)
        if gdf.crs != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")
        return gdf
    except Exception as e:
        print(f"Error cargando shapefile: {e}")
        return None

def extract_bio_number(filename):
    match = re.search(r'bio_?(\d+)', filename)
    if match: return int(match.group(1))
    return 0

def get_raster_files(directory):
    files = glob.glob(os.path.join(directory, "*.tif"))
    return sorted(files, key=lambda f: extract_bio_number(os.path.basename(f)))

def simulate_ndvi(bio1_temp, bio12_precip):
    """
    Simula un índice de vegetación potencial (NDVI) basado en T y P.
    Formula: NDVI ~ Sigmoid(Precip) * Gaussian(Temp)
    """
    # Normalizar Precip (0-3000mm -> 0-1)
    p_norm = np.clip(bio12_precip / 3000.0, 0, 1)
    # Factor Precip (Sigmoide)
    veg_p = 1 / (1 + np.exp(-10 * (p_norm - 0.2)))
    
    # Factor Temp (Optimo en 20-30C)
    t_opt = 25
    veg_t = np.exp(-((bio1_temp - t_opt)**2) / (2 * 10**2))
    
    ndvi = veg_p * veg_t
    # Escalar a rangos tipicos NDVI (0.1 a 0.9)
    return 0.1 + (0.8 * ndvi)

def get_climate_stack_masked(raster_files, area_shape, is_multiband=False):
    """Retorna stack (Bands, Pixels) y valid_mask"""
    stack = []
    
    if is_multiband:
        if not os.path.exists(raster_files):
             print(f"Error: No existe {raster_files}")
             return None, None
        with rasterio.open(raster_files) as src:
            out_image, _ = mask(src, area_shape.geometry, crop=True, all_touched=True)
            meta = src.meta.copy()
            stack = out_image
    else:
        if not raster_files:
             print("Error: Lista de rasters vacía")
             return None, None
        # Leer primero para shapes
        with rasterio.open(raster_files[0]) as src:
             out_image, _ = mask(src, area_shape.geometry, crop=True, all_touched=True)
             shape = out_image.shape
             
        stack = np.empty((len(raster_files), shape[1], shape[2]), dtype=np.float32)
        for i, f in enumerate(raster_files):
            with rasterio.open(f) as src:
                d, _ = mask(src, area_shape.geometry, crop=True, all_touched=True)
                stack[i, :, :] = d[0]
                
    # Flatten
    _, h, w = stack.shape
    stack_flat = stack.reshape(_, -1) # (Bands, Pixels)
    
    # Mask
    # Nodatos suelen ser muy negativos o definidos en meta, usaremos heurística simple compatible
    valid_mask = np.all(stack_flat > -9000, axis=0)
    
    return stack_flat, valid_mask

def calculate_stats(ndvi_values):
    return {
        "Mean": np.nanmean(ndvi_values),
        "Min": np.nanmin(ndvi_values),
        "Max": np.nanmax(ndvi_values),
        "Std": np.nanstd(ndvi_values)
    }

def main():
    print("Iniciando generación de tabla NDVI...")
    setup_directories()
    
    gdf_area = load_area_shapefile("output/data/area/Area de Estudio.shp")
    if gdf_area is None: return

    # --- ACTUAL ---
    print("Procesando datos Actuales...")
    current_rasters = get_raster_files(CURRENT_CLIMATE_DIR)
    if not current_rasters:
        print("No se encontraron rasters actuales.")
        return
        
    # Necesitamos asegurar que Bio1 es índice 0 y Bio12 es índice 11 (si están ordenados)
    # Verificamos indices
    bio_indices = {extract_bio_number(os.path.basename(f)): i for i, f in enumerate(current_rasters)}
    if 1 not in bio_indices or 12 not in bio_indices:
        print("Faltan Bio1 o Bio12 en datos actuales.")
        return
        
    stack_cur, mask_cur = get_climate_stack_masked(current_rasters, gdf_area, False)
    if stack_cur is None: return
    
    ndvi_cur_full = simulate_ndvi(stack_cur[bio_indices[1], :], stack_cur[bio_indices[12], :])
    ndvi_cur_valid = ndvi_cur_full[mask_cur]
    
    stats_cur = calculate_stats(ndvi_cur_valid)
    print(f"Stats Actual: {stats_cur}")

    # --- FUTURO ---
    print("Procesando datos Futuros...")
    f_files = glob.glob(os.path.join(FUTURE_CLIMATE_DIR, "*.tif"))
    if not f_files:
        print("No se encontraron rasters futuros.")
        return
    
    # Futuro es multibanda CMIP6 usualmente
    stack_fut, mask_fut = get_climate_stack_masked(f_files[0], gdf_area, True)
    if stack_fut is None: return
    
    # Asumimos orden estándar WorldClim CMIP6 multibanda: Bio1=banda 1 (idx 0), Bio12=banda 12 (idx 11)
    # PRECAUCIÓN: Verificar si el tif multibanda tiene 19 bandas en orden. Usualmente sí.
    if stack_fut.shape[0] < 12:
        print(f"El raster futuro tiene menos de 12 bandas ({stack_fut.shape[0]}). No se puede calcular.")
        return

    ndvi_fut_full = simulate_ndvi(stack_fut[0, :], stack_fut[11, :])
    ndvi_fut_valid = ndvi_fut_full[mask_fut]
    
    stats_fut = calculate_stats(ndvi_fut_valid)
    print(f"Stats Futuro: {stats_fut}")
    
    # --- CAMBIO ---
    # Calcular cambio sobre las medias 
    
    row_cur = {"Periodo": "Actual (1970-2000)", **stats_cur}
    row_fut = {"Periodo": "Futuro (2061-2080)", **stats_fut}
    
    change = {k: stats_fut[k] - stats_cur[k] for k in ["Mean", "Min", "Max", "Std"]}
    row_change = {"Periodo": "Cambio (Futuro - Actual)", **change}
    
    # --- INTERPOLACION TENDENCIA (Cada 10 años) ---
    print("Generando tabla de tendencia interpolada...")
    start_year = 2000
    end_year = 2070
    years = range(start_year, end_year + 11, 10) # 2000, 2010... 2070 (o 2080 si se pasa)
    
    trend_rows = []
    
    for year in years:
        # Interpolacion lineal: y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        fraction = (year - start_year) / (end_year - start_year)
        # Cap fraction entre 0 y 1 por si acaso, aunque los años estan dentro
        fraction = np.clip(fraction, 0, 1)
        
        row = {"Año": year}
        for k in ["Mean", "Min", "Max", "Std"]:
             val_start = stats_cur[k]
             val_end = stats_fut[k]
             val_interp = val_start + (val_end - val_start) * fraction
             row[k] = val_interp
        
        trend_rows.append(row)
        
    df_trend = pd.DataFrame(trend_rows)
    output_trend_path = os.path.join(RESULTS_DIR, "tabla_tendencia_ndvi_decenal.csv")
    df_trend.to_csv(output_trend_path, index=False, float_format="%.4f")
    print(f"Tabla de tendencia guardada en: {output_trend_path}")
    print(df_trend)

    # Guardar tabla resumen original tambien
    df_results = pd.DataFrame([row_cur, row_fut, row_change])
    output_path = os.path.join(RESULTS_DIR, "tabla_cambio_ndvi.csv")
    df_results.to_csv(output_path, index=False, float_format="%.4f")
    print(f"Tabla resumen guardada en: {output_path}")

if __name__ == "__main__":
    main()

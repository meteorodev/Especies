import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import geopandas as gpd
from rasterio.plot import show

RESULTS_DIR = "output/results"
CURRENT_TIF = os.path.join(RESULTS_DIR, "idoneidad_actual.tif")
FUTURE_TIF = os.path.join(RESULTS_DIR, "idoneidad_futura.tif")

def calculate_centroid(raster_path):
    with rasterio.open(raster_path) as src:
        data = src.read(1)
        transform = src.transform
        nodata = src.nodata
        
        # Mask nodata or nan
        if nodata is not None:
             data = np.where(data == nodata, 0, data)
        data = np.nan_to_num(data)
        
        # Grid coordinadas
        rows, cols = np.indices(data.shape)
        # Aplanar para transformacion
        rows_flat = rows.flatten()
        cols_flat = cols.flatten()
        
        xs, ys = rasterio.transform.xy(transform, rows_flat, cols_flat, offset='center')
        xs = np.array(xs)
        ys = np.array(ys)
        
        data_flat = data.flatten()
        total_mass = np.sum(data_flat)
        if total_mass == 0: return None
        
        # Weighted sum using flattened arrays
        center_x = np.sum(xs * data_flat) / total_mass
        center_y = np.sum(ys * data_flat) / total_mass
        
        return center_x, center_y

def main_analysis():
    if not os.path.exists(CURRENT_TIF) or not os.path.exists(FUTURE_TIF):
        print("Faltan archivos de resultados.")
        return

    print("Calculando cambios...")
    with rasterio.open(CURRENT_TIF) as src_cur:
        cur = src_cur.read(1)
        meta = src_cur.meta
        cur = np.where(cur < 0, np.nan, cur) # Limpieza simple
        
    with rasterio.open(FUTURE_TIF) as src_fut:
        fut = src_fut.read(1)
        fut = np.where(fut < 0, np.nan, fut)

    # Diferencia
    diff = fut - cur
    
    # Centroides
    c_cur = calculate_centroid(CURRENT_TIF)
    c_fut = calculate_centroid(FUTURE_TIF)
    
    print(f"Centroide Actual: {c_cur}")
    print(f"Centroide Futuro: {c_fut}")
    
    if c_cur and c_fut:
        dx = c_fut[0] - c_cur[0]
        dy = c_fut[1] - c_cur[1]
        print(f"Desplazamiento: dLon {dx:.4f}, dLat {dy:.4f}")

    # Plot
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    
    # Mapa base (opcional, descargado previamente o online)
    # Por simplicidad plot raster directo
    
    im0 = ax[0].imshow(cur, cmap='viridis', vmin=0, vmax=1)
    ax[0].set_title("Idoneidad Actual")
    plt.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)
    
    im1 = ax[1].imshow(fut, cmap='viridis', vmin=0, vmax=1)
    ax[1].set_title("Idoneidad Futura (2061-2080)")
    plt.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
    
    # Diff map: Rojo perdida, Azul ganancia
    im2 = ax[2].imshow(diff, cmap='RdBu', vmin=-1, vmax=1)
    ax[2].set_title("Cambio (Futuro - Actual)")
    plt.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "analisis_migracion.png"))
    print(f"Gráfico guardado en {RESULTS_DIR}/analisis_migracion.png")

if __name__ == "__main__":
    main_analysis()

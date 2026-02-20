import geopandas as gpd
import rasterio
import os

SHAPE_PATH = "output/data/area/Area de Estudio.shp"
RASTER_PATH = "output/data/current/wc2.1_10m_bio_1.tif"

def debug_spatial():
    print("--- Depuración Espacial ---")
    
    # 1. Shapefile
    if not os.path.exists(SHAPE_PATH):
        print(f"ERROR: No existe {SHAPE_PATH}")
        return
    
    gdf = gpd.read_file(SHAPE_PATH)
    print(f"Shapefile CRS original: {gdf.crs}")
    print(f"Shapefile Bounds original: {gdf.total_bounds}")
    
    if gdf.crs != "EPSG:4326":
        print("Convirtiendo a EPSG:4326...")
        gdf = gdf.to_crs("EPSG:4326")
        print(f"Shapefile CRS nuevo: {gdf.crs}")
        print(f"Shapefile Bounds nuevo: {gdf.total_bounds}")
        
    # 2. Raster
    if not os.path.exists(RASTER_PATH):
        print(f"ERROR: No existe {RASTER_PATH}")
        return

    with rasterio.open(RASTER_PATH) as src:
        print(f"Raster CRS: {src.crs}")
        print(f"Raster Bounds: {src.bounds}")
        print(f"Raster Transform: {src.transform}")

    # 3. Check Overlap
    xmin, ymin, xmax, ymax = gdf.total_bounds
    r_xmin, r_ymin, r_xmax, r_ymax = src.bounds
    
    if (xmax < r_xmin) or (xmin > r_xmax) or (ymax < r_ymin) or (ymin > r_ymax):
        print("ALERTA: No hay superposición espacial aparente.")
    else:
        print("OK: Existe superposición espacial de bounding boxes.")

if __name__ == "__main__":
    debug_spatial()

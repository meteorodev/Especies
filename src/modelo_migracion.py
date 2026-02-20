import os
import glob
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import zipfile
import io
import matplotlib.pyplot as plt
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import rasterio
from rasterio.mask import mask

# Configuración Global
DATA_DIR = "output/data"
RESULTS_DIR = "output/results"
CURRENT_CLIMATE_DIR = os.path.join(DATA_DIR, "current")
FUTURE_CLIMATE_DIR = os.path.join(DATA_DIR, "future")

def setup_directories():
    """Crea los directorios necesarios si no existen."""
    for directory in [CURRENT_CLIMATE_DIR, FUTURE_CLIMATE_DIR, RESULTS_DIR]:
        os.makedirs(directory, exist_ok=True)
    print("Directorios verificados.")

def load_presence_data(filepath):
    """
    Carga el archivo de presencia, limpia nombres de columnas y convierte a GeoDataFrame.
    """
    print(f"Cargando datos de: {filepath}")
    if not os.path.exists(filepath):
        print(f"Error: No se encuentra {filepath}")
        return None

    try:
        # Cargar CSV con separador ; y comillas "
        df = pd.read_csv(filepath, sep=';', quotechar='"')
        
        # Limpiar nombres de columnas
        df.columns = [c.strip().replace('"', '') for c in df.columns]
        
        # Filtrar coordenadas válidas
        df['longitud'] = pd.to_numeric(df['longitud'], errors='coerce')
        df['latitud'] = pd.to_numeric(df['latitud'], errors='coerce')
        df = df.dropna(subset=['longitud', 'latitud'])

        # Crear GeoDataFrame
        geometry = [Point(xy) for xy in zip(df['longitud'], df['latitud'])]
        gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
        
        print(f"Datos cargados: {len(gdf)} registros.")
        return gdf
    except Exception as e:
        print(f"Error cargando CSV: {e}")
        return None

def download_file(url, target_path, description):
    """Descarga un archivo si no existe."""
    if not os.path.exists(target_path):
        print(f"Descargando {description} desde {url}...")
        try:
            r = requests.get(url, stream=True)
            r.raise_for_status()
            with open(target_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Descarga completada.")
            return True
        except Exception as e:
            print(f"Error descargando {description}: {e}")
            return False
    else:
        print(f"Datos {description} ya existen localmente.")
        return True

def unzip_file(zip_path, extract_to):
    """Descomprime un archivo zip."""
    try:
        print(f"Descomprimiendo {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("Descompresión completada.")
    except Exception as e:
        print(f"Error descomprimiendo: {e}")

def download_worldclim_data():
    # Uso de 30s debido al área pequeña
    url = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip"
    target_zip = os.path.join(CURRENT_CLIMATE_DIR, "wc2.1_30s_bio.zip")
    if download_file(url, target_zip, "WorldClim Current (30s)"):
        if not glob.glob(os.path.join(CURRENT_CLIMATE_DIR, "*.tif")):
            unzip_file(target_zip, CURRENT_CLIMATE_DIR)

def download_future_climate_data():
    # Uso de 30s Future
    file_name = "wc2.1_30s_bioc_ACCESS-ESM1-5_ssp370_2061-2080.tif"
    url = f"https://geodata.ucdavis.edu/cmip6/30s/ACCESS-ESM1-5/ssp370/{file_name}"
    target_file = os.path.join(FUTURE_CLIMATE_DIR, file_name)
    
    if download_file(url, target_file, "WorldClim Future (CMIP6, 30s)"):
         pass 

def extract_bio_number(filename):
    match = re.search(r'bio_?(\d+)', filename)
    if match: return int(match.group(1))
    return 0

def get_raster_files(directory):
    files = glob.glob(os.path.join(directory, "*.tif"))
    return sorted(files, key=lambda f: extract_bio_number(os.path.basename(f)))

def load_area_shapefile(filepath):
    """Carga el shapefile del área de estudio."""
    print(f"Cargando área de estudio: {filepath}")
    if not os.path.exists(filepath):
        print("Advertencia: No se encontró el shapefile del área de estudio.")
        return None
    try:
        gdf = gpd.read_file(filepath)
        # Asegurar CRS EPSG:4326
        if gdf.crs != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")
        return gdf
    except Exception as e:
        print(f"Error cargando shapefile: {e}")
        return None

def generate_pseudo_absences(gdf_presence, raster_files, area_shape=None, n_points=None):
    if not raster_files: return gpd.GeoDataFrame()
    if n_points is None: n_points = len(gdf_presence) * 2 
    print(f"Generando {n_points} puntos de pseudo-ausencia...")
    
    with rasterio.open(raster_files[0]) as src:
        bounds = src.bounds
        crs = src.crs

    if area_shape is not None:
        # Usar bounds del shapefile
        xmin, ymin, xmax, ymax = area_shape.total_bounds
        puntos_validos = []
        iteraciones = 0
        while len(puntos_validos) < n_points and iteraciones < 100:
            faltan = n_points - len(puntos_validos)
            x_rand = np.random.uniform(xmin, xmax, faltan * 2)
            y_rand = np.random.uniform(ymin, ymax, faltan * 2)
            g_cand = [Point(x, y) for x, y in zip(x_rand, y_rand)]
            gdf_cand = gpd.GeoDataFrame(geometry=g_cand, crs="EPSG:4326")
            
            # Filtrar dentro del poligono
            poly = area_shape.union_all()
            en_area = gdf_cand[gdf_cand.within(poly)]
            puntos_validos.extend(en_area.geometry.tolist())
            iteraciones += 1
            
        geometry = puntos_validos[:n_points]
    else:
        # Global bounds
        xmin, ymin, xmax, ymax = bounds
        x_rand = np.random.uniform(xmin, xmax, n_points)
        y_rand = np.random.uniform(ymin, ymax, n_points)
        geometry = [Point(x, y) for x, y in zip(x_rand, y_rand)]

    gdf_abs = gpd.GeoDataFrame(geometry=geometry, crs="EPSG:4326")
    return gdf_abs

def extract_values_at_points(gdf, raster_files, label):
    if not raster_files: return pd.DataFrame(), []
    features = {}
    coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
    valid_raster_files = []
    
    for r_file in raster_files:
        var_name = f"bio_{extract_bio_number(os.path.basename(r_file))}"
        try:
            with rasterio.open(r_file) as src:
                values = [x[0] for x in src.sample(coords)]
                features[var_name] = values
                valid_raster_files.append(r_file)
        except Exception as e:
            print(f"Error leyendo raster {r_file}: {e}")
            
    df_features = pd.DataFrame(features)
    df_features['label'] = label
    return df_features, valid_raster_files

def train_model(X, y):
    print(f"Entrenando Random Forest con {len(X)} muestras y {X.shape[1]} variables...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("\n--- Reporte de Clasificación ---")
    print(classification_report(y_test, y_pred))
    print(f"AUC-ROC Score: {roc_auc_score(y_test, y_pred):.4f}")
    return clf

def predict_projection(model, raster_input, output_path, is_multiband=False, area_shape=None):
    print(f"Proyectando modelo... (Multibanda: {is_multiband})")
    
    if is_multiband:
         with rasterio.open(raster_input) as src:
            meta = src.meta.copy()
            nodata = src.nodata
            if area_shape is not None:
                 out_image, out_transform = mask(src, area_shape.geometry, crop=True, all_touched=True)
                 meta.update({"driver": "GTiff", "height": out_image.shape[1], "width": out_image.shape[2], "transform": out_transform})
                 stack = out_image
            else:
                 stack = src.read()
                 height, width = src.shape
    else:
        first_src = rasterio.open(raster_input[0])
        if area_shape is not None:
            _, out_transform = mask(first_src, area_shape.geometry, crop=True, all_touched=True)
            out_meta = first_src.meta.copy()
            out_height = _.shape[1]
            out_width = _.shape[2]
            
            stack = np.empty((len(raster_input), out_height, out_width), dtype=np.float32)
            
            for i, r_file in enumerate(raster_input):
                with rasterio.open(r_file) as src:
                    out_img, _ = mask(src, area_shape.geometry, crop=True, all_touched=True)
                    stack[i, :, :] = out_img[0]
            
            meta = out_meta
            meta.update({"height": out_height, "width": out_width, "transform": out_transform})
            nodata = -9999
        else:
            meta = first_src.meta.copy()
            height, width = first_src.shape
            stack = np.empty((len(raster_input), height, width), dtype=np.float32)
            for i, r_file in enumerate(raster_input):
                with rasterio.open(r_file) as src:
                    stack[i, :, :] = src.read(1)
            nodata = -9999

    print(f"Dimensiones del stack: {stack.shape}")
    X_spatial = stack.reshape(stack.shape[0], -1).T
    
    if nodata is None: nodata = -3.4e+38
    valid_mask = np.all(stack > -9999, axis=0).flatten() 
    if nodata is not None:
         valid_mask = valid_mask & np.all(stack != nodata, axis=0).flatten()

    valid_indices = np.where(valid_mask)[0]
    
    if len(valid_indices) == 0:
        print("Error: No hay pixeles validos para proyectar.")
        return

    print(f"Prediciendo sobre {len(valid_indices)} pixeles validos...")
    X_valid = X_spatial[valid_indices, :]
    probs_valid = model.predict_proba(X_valid)[:, 1]
    
    height, width = stack.shape[1], stack.shape[2]
    probs_full = np.full((height * width), np.nan, dtype=np.float32)
    probs_full[valid_indices] = probs_valid
    probs_img = probs_full.reshape(height, width)
    
    meta.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    with rasterio.open(output_path, 'w', **meta) as dst:
        dst.write(probs_img, 1)
    print(f"Proyección guardada en {output_path}")

def main_workflow():
    setup_directories()
    gdf_presence = load_presence_data("presencia.csv")
    if gdf_presence is None: return

    # Cargar Area de Estudio
    shape_path = "output/data/area/Area de Estudio.shp"
    gdf_area = load_area_shapefile(shape_path)
    
    if gdf_area is not None:
        print("Recortando presencias al área de estudio...")
        # Filtrar puntos dentro del area
        gdf_presence = gdf_presence[gdf_presence.within(gdf_area.union_all())]
        print(f"Presencias en el área: {len(gdf_presence)}")
        if len(gdf_presence) == 0:
            print("Error: No quedan puntos de presencia dentro del área dada.")
            return

    download_worldclim_data()
    download_future_climate_data()
    
    current_rasters = get_raster_files(CURRENT_CLIMATE_DIR)
    if not current_rasters: return
        
    print(f"Variables climáticas actuales encontradas: {len(current_rasters)}")

    gdf_absence = generate_pseudo_absences(gdf_presence, current_rasters, area_shape=gdf_area)
    
    print("Extrayendo features...")
    df_pres, _ = extract_values_at_points(gdf_presence, current_rasters, label=1)
    df_abs, _ = extract_values_at_points(gdf_absence, current_rasters, label=0)
    
    df_full = pd.concat([df_pres, df_abs], ignore_index=True).dropna() 
    
    cols = sorted([c for c in df_full.columns if c.startswith('bio_')], key=lambda x: int(x.split('_')[1]))
    X = df_full[cols] 
    y = df_full['label']
    
    print(f"Entrenando con columnas: {cols}")
    
    if len(X) > 0:
        model = train_model(X, y)
        predict_projection(model, current_rasters, os.path.join(RESULTS_DIR, "idoneidad_actual.tif"), is_multiband=False, area_shape=gdf_area)
        
        future_files = glob.glob(os.path.join(FUTURE_CLIMATE_DIR, "*.tif"))
        if future_files:
            r_future = future_files[0]
            predict_projection(model, r_future, os.path.join(RESULTS_DIR, "idoneidad_futura.tif"), is_multiband=True, area_shape=gdf_area)
        else:
             print("No se encontró raster futuro (.tif).")

    else:
        print("No hay datos para entrenar.")

if __name__ == "__main__":
    main_workflow()

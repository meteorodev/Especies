import os
import glob
import re
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import zipfile
import io
import matplotlib.pyplot as plt
import seaborn as sns
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix
import rasterio
from rasterio.mask import mask

# Configuración Global
DATA_DIR = "output/data"
RESULTS_DIR = "output/results"
MODELS_DIR = "output/models"
CURRENT_CLIMATE_DIR = os.path.join(DATA_DIR, "current")
FUTURE_CLIMATE_DIR = os.path.join(DATA_DIR, "future")

def setup_directories():
    for directory in [CURRENT_CLIMATE_DIR, FUTURE_CLIMATE_DIR, RESULTS_DIR, MODELS_DIR]:
        os.makedirs(directory, exist_ok=True)
    print("Directorios verificados.")

# --- Funciones de Datos (Reutilizadas) ---
def load_presence_data(filepath):
    print(f"Cargando datos de: {filepath}")
    if not os.path.exists(filepath):
        print(f"Error: No se encuentra {filepath}")
        return None
    try:
        df = pd.read_csv(filepath, sep=';', quotechar='"')
        df.columns = [c.strip().replace('"', '') for c in df.columns]
        df['longitud'] = pd.to_numeric(df['longitud'], errors='coerce')
        df['latitud'] = pd.to_numeric(df['latitud'], errors='coerce')
        df = df.dropna(subset=['longitud', 'latitud'])
        geometry = [Point(xy) for xy in zip(df['longitud'], df['latitud'])]
        gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
        print(f"Datos cargados: {len(gdf)} registros.")
        return gdf
    except Exception as e:
        print(f"Error cargando CSV: {e}")
        return None

def is_valid_raster(filepath):
    try:
        with rasterio.open(filepath) as src:
            return True
    except:
        return False

def download_file(url, target_path, description, validate_raster=False):
    if os.path.exists(target_path):
        if validate_raster:
            if is_valid_raster(target_path):
                print(f"Datos {description} existen y son válidos.")
                return True
            else:
                print(f"Datos {description} existen pero están CORRUPTOS. Eliminando y re-descargando...")
                os.remove(target_path)
        else:
            print(f"Datos {description} ya existen localmente.")
            return True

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

def unzip_file(zip_path, extract_to):
    try:
        print(f"Descomprimiendo {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("Descompresión completada.")
    except Exception as e:
        print(f"Error descomprimiendo: {e}")

def download_worldclim_data():
    url = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip"
    target_zip = os.path.join(CURRENT_CLIMATE_DIR, "wc2.1_30s_bio.zip")
    if download_file(url, target_zip, "WorldClim Current (30s)"):
        if not glob.glob(os.path.join(CURRENT_CLIMATE_DIR, "*.tif")):
            unzip_file(target_zip, CURRENT_CLIMATE_DIR)

def download_future_climate_data():
    file_name = "wc2.1_30s_bioc_ACCESS-ESM1-5_ssp370_2061-2080.tif"
    url = f"https://geodata.ucdavis.edu/cmip6/30s/ACCESS-ESM1-5/ssp370/{file_name}"
    target_file = os.path.join(FUTURE_CLIMATE_DIR, file_name)
    if download_file(url, target_file, "WorldClim Future (CMIP6, 30s)", validate_raster=True):
         pass 

def load_area_shapefile(filepath):
    print(f"Cargando área de estudio: {filepath}")
    if not os.path.exists(filepath):
        print("Advertencia: No se encontró el shapefile del área de estudio.")
        return None
    try:
        gdf = gpd.read_file(filepath)
        if gdf.crs != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")
        return gdf
    except Exception as e:
        print(f"Error cargando shapefile: {e}")
        return None

# --- Funciones Auxiliares ---
def extract_bio_number(filename):
    match = re.search(r'bio_?(\d+)', filename)
    if match: return int(match.group(1))
    return 0

def get_raster_files(directory):
    files = glob.glob(os.path.join(directory, "*.tif"))
    return sorted(files, key=lambda f: extract_bio_number(os.path.basename(f)))

#### Cambio 1
##### generar tabla nuemerica del valor calculado de la bio
def simulate_ndvi(bio1_temp, bio12_precip):
    """
    Simula un índice de vegetación potencial (NDVI) basado en T y P.
    Lógica simplificada: NDVI aumenta con P y T hasta cierto punto.
    Formula: NDVI ~ Sigmoid(Precip) * Gaussian(Temp)
    """
    # Normalizar Precip (0-3000mm -> 0-1)
    p_norm = np.clip(bio12_precip / 3000.0, 0, 1)
    # Factor Precip (Sigmoide)
    veg_p = 1 / (1 + np.exp(-10 * (p_norm - 0.2)))
    
    # Factor Temp (Optimo en 20-30C)
    # Bio1 suele venir en grados C
    t_opt = 25
    veg_t = np.exp(-((bio1_temp - t_opt)**2) / (2 * 10**2))
    
    ndvi = veg_p * veg_t
    # Escalar a rangos tipicos NDVI (-1 a 1, pero veg es 0.2 a 0.8)
    return 0.1 + (0.8 * ndvi)

### Cambio 2
### generar graficas del cambio por año o decadas.

# --- Funciones de Modelado ---
def generate_pseudo_absences(gdf_presence, raster_files, area_shape=None, n_points=None):
    if not raster_files: return gpd.GeoDataFrame()
    if n_points is None: n_points = len(gdf_presence) * 2 
    print(f"Generando {n_points} puntos de pseudo-ausencia...")
    with rasterio.open(raster_files[0]) as src:
        bounds = src.bounds
        crs = src.crs

    if area_shape is not None:
        xmin, ymin, xmax, ymax = area_shape.total_bounds
        puntos_validos = []
        iteraciones = 0
        poly = area_shape.union_all()
        while len(puntos_validos) < n_points and iteraciones < 100:
            faltan = n_points - len(puntos_validos)
            x_rand = np.random.uniform(xmin, xmax, faltan * 2)
            y_rand = np.random.uniform(ymin, ymax, faltan * 2)
            g_cand = [Point(x, y) for x, y in zip(x_rand, y_rand)]
            gdf_cand = gpd.GeoDataFrame(geometry=g_cand, crs="EPSG:4326")
            en_area = gdf_cand[gdf_cand.within(poly)]
            puntos_validos.extend(en_area.geometry.tolist())
            iteraciones += 1
        geometry = puntos_validos[:n_points]
    else:
        xmin, ymin, xmax, ymax = bounds
        x_rand = np.random.uniform(xmin, xmax, n_points)
        y_rand = np.random.uniform(ymin, ymax, n_points)
        geometry = [Point(x, y) for x, y in zip(x_rand, y_rand)]

    return gpd.GeoDataFrame(geometry=geometry, crs="EPSG:4326")

def extract_values_at_points(gdf, raster_files, label):
    if not raster_files: return pd.DataFrame(), []
    features = {}
    coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
    
    for r_file in raster_files:
        var_name = f"bio_{extract_bio_number(os.path.basename(r_file))}"
        with rasterio.open(r_file) as src:
            values = [x[0] for x in src.sample(coords)]
            features[var_name] = values
            
    df_features = pd.DataFrame(features)
    
    # Simular NDVI si tenemos Bio1 y Bio12
    if 'bio_1' in df_features.columns and 'bio_12' in df_features.columns:
        df_features['ndvi_potential'] = simulate_ndvi(df_features['bio_1'], df_features['bio_12'])
    
    df_features['label'] = label
    return df_features

def train_model_and_evaluate(X, y):
    print(f"Entrenando RF con {len(X)} muestras y {X.shape[1]} variables...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    # Save model
    model_path = os.path.join(MODELS_DIR, "random_forest.pkl")
    joblib.dump(clf, model_path)
    print(f"Modelo guardado en {model_path}")
    
    # Evaluation
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 5))
    
    # Plot ROC
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    
    # Feature Importance
    plt.subplot(1, 2, 2)
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_n = min(10, len(X.columns))
    plt.bar(range(top_n), importances[indices[:top_n]], align="center")
    plt.xticks(range(top_n), X.columns[indices[:top_n]], rotation=90)
    plt.title("Top Feature Importances")
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "reporte_ajuste_modelo.png"))
    print("Gráficos de ajuste guardados.")
    
    return clf

def predict_projection(model, stack, meta, output_path, valid_mask, original_shape):
    # stack: (Bands, Pixels)
    # output_path: file
    # valid_mask: pixels validos
    
    print(f"Proyectando a {output_path}...")
    X_spatial = stack.T # (Pixels, Bands)
    X_valid = X_spatial[valid_mask, :]
    
    if X_valid.shape[0] == 0:
        print("Error: Sin pixeles validos.")
        return
        
    probs_valid = model.predict_proba(X_valid)[:, 1]
    
    height, width = original_shape
    probs_full = np.full((height * width), np.nan, dtype=np.float32)
    # valid_mask is flat boolean
    valid_indices = np.where(valid_mask)[0]
    probs_full[valid_indices] = probs_valid
    probs_img = probs_full.reshape(height, width)
    
    meta.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    with rasterio.open(output_path, 'w', **meta) as dst:
        dst.write(probs_img, 1)

def get_climate_stack_masked(raster_files, area_shape, is_multiband=False):
    """Retorna stack (Bands, Pixels), meta, valid_mask, original_shape"""
    # ... Lógica similar a script anterior pero optimizada para retornar datos para graficos ...
    # Para simplificar graficos, esta funcion cargara datos y tambien guardara valores medios
    
    stack_data = []
    meta = None
    
    if is_multiband:
        with rasterio.open(raster_files) as src:
            out_image, out_transform = mask(src, area_shape.geometry, crop=True, all_touched=True)
            meta = src.meta.copy()
            meta.update({"height": out_image.shape[1], "width": out_image.shape[2], "transform": out_transform})
            stack = out_image
    else:
        # Check first
        with rasterio.open(raster_files[0]) as src:
             out_image, out_transform = mask(src, area_shape.geometry, crop=True, all_touched=True)
             meta = src.meta.copy()
             meta.update({"height": out_image.shape[1], "width": out_image.shape[2], "transform": out_transform})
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
    valid_mask = np.all(stack_flat > -9999, axis=0) & np.all(stack_flat != meta['nodata'], axis=0) # Simple check
    
    return stack_flat, meta, valid_mask, (h, w)

def plot_climate_comparison(current_vals, future_vals, var_names):
    # Crear plot de comparacion (Boxplots)
    # Sample actual data to avoid MemoryError
    n_sample = 10000
    
    df_list = []
    
    # Buscar Bio1 (Temp) y Bio12 (Precip) y NDVI
    # Asumimos orden Bio1..Bio19
    # Indices: Bio1=0, Bio12=11
    
    vars_to_plot = {0: "Bio1 (Temp)", 11: "Bio12 (Precip)"}
    
    for idx, name in vars_to_plot.items():
        if idx < current_vals.shape[0]:
            c_data = current_vals[idx, :]
            f_data = future_vals[idx, :]
            
            # Subsample
            if len(c_data) > n_sample: c_data = np.random.choice(c_data, n_sample)
            if len(f_data) > n_sample: f_data = np.random.choice(f_data, n_sample)
            
            df_list.append(pd.DataFrame({'Value': c_data, 'Scenario': 'Current', 'Variable': name}))
            df_list.append(pd.DataFrame({'Value': f_data, 'Scenario': 'Future', 'Variable': name}))

    # NDVI
    # Calcular NDVI para sample
    c_bio1 = current_vals[0, :]
    c_bio12 = current_vals[11, :]
    f_bio1 = future_vals[0, :]
    f_bio12 = future_vals[11, :]
    
    if len(c_bio1) > n_sample:
        idx_s = np.random.choice(len(c_bio1), n_sample)
        c_ndvi = simulate_ndvi(c_bio1[idx_s], c_bio12[idx_s])
        f_ndvi = simulate_ndvi(f_bio1[idx_s], f_bio12[idx_s])
    else:
        c_ndvi = simulate_ndvi(c_bio1, c_bio12)
        f_ndvi = simulate_ndvi(f_bio1, f_bio12)
        
    df_list.append(pd.DataFrame({'Value': c_ndvi, 'Scenario': 'Current', 'Variable': 'NDVI (Potential)'}))
    df_list.append(pd.DataFrame({'Value': f_ndvi, 'Scenario': 'Future', 'Variable': 'NDVI (Potential)'}))

    df_all = pd.concat(df_list)
    
    plt.figure(figsize=(15, 6))
    sns.boxplot(x='Variable', y='Value', hue='Scenario', data=df_all)
    plt.title("Comparación Climática y Vegetación: Actual vs Futuro (SSP3-7.0)")
    plt.savefig(os.path.join(RESULTS_DIR, "comparacion_variables.png"))
    print("Gráfico de comparación de variables guardado.")


def main():
    setup_directories()
    gdf_presence = load_presence_data("presencia.csv")
    gdf_area = load_area_shapefile("output/data/area/Area de Estudio.shp")
    if gdf_presence is None or gdf_area is None: return

    # Recorte
    gdf_presence = gdf_presence[gdf_presence.within(gdf_area.union_all())]
    if len(gdf_presence) == 0: return

    # Descargas (Skipped if exist)
    download_worldclim_data()
    download_future_climate_data()

    current_rasters = get_raster_files(CURRENT_CLIMATE_DIR)
    if not current_rasters: return

    # Preparar Datos Entrenamiento
    gdf_absence = generate_pseudo_absences(gdf_presence, current_rasters, area_shape=gdf_area)
    df_pres = extract_values_at_points(gdf_presence, current_rasters, 1)
    df_abs = extract_values_at_points(gdf_absence, current_rasters, 0)
    df_full = pd.concat([df_pres, df_abs]).dropna()

    # Features (Bio + NDVI)
    cols = sorted([c for c in df_full.columns if c.startswith('bio_')], key=lambda x: int(x.split('_')[1]))
    cols += ['ndvi_potential'] # Add NDVI feature
    
    X = df_full[cols]
    y = df_full['label']
    
    model = train_model_and_evaluate(X, y)

    # Proyecciones y Comparativas
    # Cargar Stack Actual Mascara
    stack_cur, meta_cur, mask_cur, shape_cur = get_climate_stack_masked(current_rasters, gdf_area, False)
    # Add NDVI band to stack
    # NDVI = simulate(Bio1, Bio12). Bio1 is index 0, Bio12 is index 11
    ndvi_cur = simulate_ndvi(stack_cur[0, :], stack_cur[11, :]) # (Pixels,)
    stack_cur_full = np.vstack([stack_cur, ndvi_cur]) # (20, Pixels)
    
    # Predict Current
    predict_projection(model, stack_cur_full, meta_cur, os.path.join(RESULTS_DIR, "idoneidad_actual.tif"), mask_cur, shape_cur)
    
    # Future
    f_files = glob.glob(os.path.join(FUTURE_CLIMATE_DIR, "*.tif"))
    if f_files:
        stack_fut, meta_fut, mask_fut, shape_fut = get_climate_stack_masked(f_files[0], gdf_area, True)
        # Add NDVI Future
        ndvi_fut = simulate_ndvi(stack_fut[0, :], stack_fut[11, :])
        stack_fut_full = np.vstack([stack_fut, ndvi_fut])
        
        predict_projection(model, stack_fut_full, meta_fut, os.path.join(RESULTS_DIR, "idoneidad_futura.tif"), mask_fut, shape_fut)
        
        # Graficos Comparativos (Valid pixels only)
        plot_climate_comparison(stack_cur[:, mask_cur], stack_fut[:, mask_fut], cols)

if __name__ == "__main__":
    main()

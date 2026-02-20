# Documentación Técnica y Guía de Interpretación de Resultados

Este documento proporciona una explicación detallada del funcionamiento de la aplicación, las metodologías implementadas, la estructura de los resultados generados y la interpretación de la simulación de NDVI (Índice de Vegetación de Diferencia Normalizada).

## 1. Librerías y Herramientas Utilizadas

La aplicación está construida en **Python** y utiliza un conjunto robusto de librerías para análisis geoespacial y ciencia de datos. A continuación se describen las principales:

*   **Geopandas (`geopandas`)**:
    *   *Funcionalidad*: Extensión de pandas para datos espaciales. Se utiliza para cargar y manipular el área de estudio (archivos Shapefile `.shp`) y los datos de presencia de especies. Permite realizar operaciones geométricas como uniones, intersecciones y comprobar si los puntos caen dentro de los polígonos.
*   **Rasterio (`rasterio`)**:
    *   *Funcionalidad*: Herramienta fundamental para el manejo de imágenes satelitales y datos climáticos en formato Raster (`.tif`). Se utiliza para leer las bandas climáticas (temperatura, precipitación), enmascarar los datos con la forma del área de estudio (recorte) y guardar los mapas resultantes.
*   **Scikit-Learn (`sklearn`)**:
    *   *Funcionalidad*: Biblioteca de aprendizaje automático. Se implementa para entrenar el modelo de **Random Forest Classifier**. Específicamente, se utilizan módulos para dividir datos en entrenamiento/prueba (`train_test_split`), el clasificador de bosques aleatorios (`RandomForestClassifier`) y métricas de evaluación (curvas ROC, AUC, matrices de confusión).
*   **Matplotlib y Seaborn**:
    *   *Funcionalidad*: Librerías de visualización. `Matplotlib` genera los mapas y figuras base, mientras que `Seaborn` se utiliza para gráficos estadísticos avanzados como diagramas de caja (boxplots), barras y distribuciones de densidad (KDE).
*   **NumPy y Pandas**:
    *   *Funcionalidad*: El núcleo del procesamiento numérico. `NumPy` maneja las matrices de datos de los mapas de forma eficiente, y `Pandas` estructura los datos tabulares (CSV) y estadísticas descriptivas.
*   **Shapely**:
    *   *Funcionalidad*: Motor geométrico utilizado por Geopandas para manipular objetos geométricos planos (`Point`, `Polygon`).
*   **Joblib**:
    *   *Funcionalidad*: Utilizada para la serialización y persistencia del modelo (`.pkl`), permitiendo guardar el modelo entrenado para su uso futuro sin necesidad de re-entrenar.

---

## 2. Metodología y Procedimiento de Modelamiento

La aplicación implementa un flujo de trabajo híbrido que combina **modelado biofísico directo** (para NDVI) y **aprendizaje automático** (para distribución de especies).

### A. Simulación Biofísica de NDVI (Metodología Determinista)
El NDVI utilizado no proviene directamente de satélites en este modelo explicativo, sino que se simula como un "Potencial Climático" basado en la fisiología vegetal teórica.

1.  **Datos de Entrada**: Se utilizan variables bioclimáticas de WorldClim v2.1.
    *   **Bio1 (Temperatura Media Anual)**.
    *   **Bio12 (Precipitación Anual)**.
2.  **Algoritmo de Simulación**:
    *   **Factor Hídrico**: Se modela con una función **Sigmoidea**. Asume que el crecimiento vegetal responde positivamente al agua hasta alcanzar un punto de saturación (aprox. 3000mm anuales).
    *   **Factor Térmico**: Se modela con una función **Gaussiana** (Campana de Gauss). Asume una temperatura óptima para la fotosíntesis (configurado en ~25°C); el crecimiento disminuye si la temperatura media anual se aleja de este óptimo (muy frío o muy caliente).
    *   **Cálculo**: `NDVI_Simulado = 0.1 + (0.8 * (Factor_Hídrico * Factor_Térmico))`
    *   Esto produce un índice escalado entre 0.1 (suelo desnudo) y 0.9 (vegetación densa).
3.  **Proyección Temporal**:
    *   Se calculan escenarios para el presente ("Current", prom. 1970-2000) y el futuro ("Future", prom. 2061-2080, usando el modelo climático ACCESS-ESM1-5 bajo escenario SSP3-7.0).
    *   Para las décadas intermedias, se realiza una **interpolación lineal** entre el estado actual y el futuro para estimar la tendencia de cambio progresivo.

### B. Distribución de Especies (Metodología Machine Learning)
En paralelo, se ejecuta un Modelo de Distribución de Especies (SDM) completo.

1.  **Generación de Pseudo-Ausencias**: Como solo se dispone de datos de presencia ("solo positivos"), el sistema genera puntos aleatorios dentro del área de estudio para simular "ausencias" y permitir el entrenamiento supervisado (clasificación binaria).
2.  **Extracción de Variables**: Para cada punto (presencia y ausencia), se extraen los valores climáticos (todas las variables Bio1...Bio19 disponibles) y el NDVI simulado calculado en el paso anterior como una covariable adicional.
3.  **Entrenamiento (Random Forest)**: Se entrena un clasificador Random Forest. Este algoritmo crea múltiples árboles de decisión y promedia sus resultados, lo que lo hace robusto al sobreajuste y capaz de modelar relaciones no lineales complejas entre el clima y la presencia de la especie.
4.  **Predicción Espacial**: El modelo entrenado se aplica a todos los píxeles del mapa para generar mapas de idoneidad (probabilidad de ocurrencia de la especie).

---

## 3. Estructura de Directorios y Archivos de Resultados

Los resultados se generan y organizan automáticamente en la carpeta `output/results/`. A continuación se detalla su contenido:

### Mapas Geoespaciales Raster (`.tif`)
*   **`idoneidad_actual.tif`**: Raster GeoTIFF con la probabilidad de presencia (0-1) bajo condiciones climáticas actuales.
*   **`idoneidad_futura.tif`**: Raster GeoTIFF con la proyección de probabilidad para el escenario futuro (2061-2080).

### Gráficos y Visualizaciones (`.png`)
*   **`ndvi_maps.png`**: Visualización espacial principal. Contiene tres paneles:
    1.  NDVI Potencial Actual.
    2.  NDVI Potencial Futuro.
    3.  Cambio Neto (Futuro - Actual). Permite identificar espacialmente dónde se gana o pierde cobertura vegetal potencial.
*   **`ndvi_annual_rate_map.png`**: Mapa de tasa de cambio anual. Muestra la velocidad del cambio.
    *   *Azul*: Tendencia positiva (Reverdecimiento/Greening).
    *   *Rojo*: Tendencia negativa (Marronización/Browning o Desertificación).
*   **`reporte_ajuste_modelo.png`**: Evaluación técnica del modelo Random Forest.
    *   *Curva ROC*: Muestra la sensibilidad vs especificidad. Un área bajo la curva (AUC) cercana a 1.0 indica un modelo excelente.
    *   *Importance Features*: Muestra qué variables (ej. Bio1, Precipitación, NDVI) pesaron más en la decisión del modelo.
*   **`comparacion_variables.png`**: Boxplots comparativos. Muestra cómo cambian las variables climáticas clave y el NDVI entre los dos periodos. Útil para ver si el sitio se volverá más cálido o seco.
*   **`ndvi_distribution.png`**: Gráfico de densidad (KDE). Compara la distribución de frecuencias de los valores de NDVI. Si la curva "Futuro" está desplazada a la izquierda, indica una degradación general.
*   **`ndvi_trend_bars.png`**: Paneles de barras mostrando la **evolución decenal** interpolada (2000-2070) de la Media, Mínimo, Máximo y Desviación Estándar del NDVI en la zona.

### Archivos Tabulares (`.csv`)
*   **`tabla_tendencia_ndvi_decenal.csv`**: Contiene los datos numéricos que alimentan los gráficos de barras. Muestra la progresión década a década.
*   **`tabla_cambio_ndvi.csv`**: Resumen simplificado comparando solo el estado inicial y final.

---

## 4. Análisis de Rango de Error e Incertidumbre

**¿Se puede calcular o definir un rango de error para esta modelación?**

La respuesta tiene dos matices dependiendo de qué parte del modelo se analice:

### 1. Para la Simulación de NDVI (Modelo Determinista)
El cálculo del "NDVI Potencial" en este script es **determinista**. Esto significa que usa una fórmula fija sin componentes aleatorios.
*   **Rango de Error Computacional**: **No existe**. Para una misma temperatura y precipitación, el resultado será siempre idéntico.
*   **Incertidumbre Real**: Aunque el cálculo es exacto, la **incertidumbre científica** es alta y proviene de:
    *   *Incertidumbre Climática*: El modelo climático (ACCESS-ESM1-5) tiene su propio margen de error.
    *   *Simplificación Biológica*: Asumir un óptimo de 25°C para toda vegetación es una generalización.
*   **Interpretación de la "Desviación Estándar (Std)" en las tablas**: Es crucial notar que la "Std" reportada en `tabla_tendencia_ndvi_decenal.csv` **NO es el error del modelo**. Representa la **variabilidad espacial** (heterogeneidad) del territorio. Una Std alta significa que hay mucha diferencia entre las partes más verdes y las más áridas de tu zona de estudio, no que el modelo esté equivocado.

### 2. Para el Modelo de Distribución Random Forest (Modelo Probabilista)
Este componente **sí** permite cuantificar el error y la confianza.
*   **Métricas de Error**: El gráfico `reporte_ajuste_modelo.png` entrega el **AUC (Area Under Curve)**.
    *   AUC > 0.9: Error muy bajo, alta precisión.
    *   AUC < 0.7: Error considerable, modelo poco confiable.
*   **Probabilidad como Medida de Incertidumbre**: Los mapas de idoneidad (`.tif`) tienen valores continuos (0 a 1).
    *   Valores cercanos a **0 o 1**: Alta certeza (seguro que NO está o seguro que SÍ está).
    *   Valores cercanos a **0.5**: Zona de máxima incertidumbre (el modelo no puede decidir claramente).

### Conclusión sobre el rango de error
Actualmente, la herramienta no genera automáticamente un intervalo de confianza (ej. "NDVI será 0.5 ± 0.05") para la predicción de vegetación. Para lograr esto en el futuro, se recomendaría implementar un enfoque de **ensamble**, corriendo la simulación con múltiples modelos climáticos y calculando la desviación entre sus resultados.

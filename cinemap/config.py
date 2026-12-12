# -*- coding: utf-8 -*-
"""
Configuración central de CineMap.

Ningún parámetro ni ruta está fijo en el código: todo se define aquí y se puede
sobrescribir con variables de entorno (prefijo CINEMAP_) sin editar archivos.
Ejemplo:  CINEMAP_N_USUARIOS=1000 python run_cinemap.py
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent   # carpeta del repositorio


def _env(nombre, defecto, tipo=str):
    valor = os.environ.get(f'CINEMAP_{nombre}')
    if valor is None:
        return defecto
    if tipo is bool:
        return valor.strip().lower() in ('1', 'true', 'si', 'sí', 'yes')
    return tipo(valor)


# ----------------------------- Rutas -----------------------------------------
CARPETA_DATOS = Path(_env('DATA_DIR', RAIZ / 'data'))               # aquí se descarga MovieLens
RUTA_DATOS = str(CARPETA_DATOS / 'ml-25m')                          # carpeta con movies.csv, ratings.csv...
URL_DATOS = _env('URL_DATOS', 'https://files.grouplens.org/datasets/movielens/ml-25m.zip')
RUTA_LEXICO = str(_env('LEXICO_VAD', CARPETA_DATOS / 'NRC-VAD-Lexicon-v2.1.txt'))   # descarga manual (licencia)
MD5_DATOS = _env('MD5_DATOS', '')                                  # MD5 esperado del zip (opcional; si se omite se usa el .md5 de GroupLens)
URL_LEXICO = _env('URL_LEXICO', 'https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip')  # solo la demo lo descarga
CARPETA_SALIDA = str(Path(_env('OUT_DIR', RAIZ / 'resultados')))
CARPETA_MODELO = str(Path(_env('MODEL_DIR', RAIZ / '.cache')))      # modelo entrenado para la demo

# ----------------------------- Reproducibilidad ------------------------------
SEMILLA = _env('SEMILLA', 42, int)
MOSTRAR_GRAFICAS = _env('MOSTRAR_GRAFICAS', False, bool)           # True: abre las figuras en pantalla

# ----------------------------- Datos -----------------------------------------
N_USUARIOS = _env('N_USUARIOS', 5000, int)            # usuarios muestreados (el algoritmo es Python puro)
MIN_CALIF_USUARIO = _env('MIN_CALIF_USUARIO', 50, int)  # mínimo de calificaciones (en películas con genoma)
PROP_OCULTAS = _env('PROP_OCULTAS', 0.2, float)       # % de calificaciones ocultas por usuario
SPLIT = _env('SPLIT', 'aleatorio')                    # 'aleatorio' o 'temporal' (se ocultan las más recientes de cada usuario)

# ----------------------------- Kohonen (SOM) ---------------------------------
ANCHO_MAPA = _env('ANCHO_MAPA', 8, int)
ALTO_MAPA = _env('ALTO_MAPA', 8, int)
SOM_ALFA_INI = _env('SOM_ALFA_INI', 0.5, float)       # alpha = SOM_ALFA_INI/(época+1)
SOM_MAX_EPOCAS = _env('SOM_MAX_EPOCAS', 15, int)
SOM_TOL = _env('SOM_TOL', 0.5, float)                 # criterio de paro

# ----------------------------- K-medias --------------------------------------
K_SEGMENTOS = _env('K_SEGMENTOS', 4, int)
LISTA_K = [2, 3, 4, 6, 8, 10]                         # valores de k probados (codo, silhouette, Davies-Bouldin)
SEMILLAS_K = [42, 43, 44, 45, 46]                     # inicializaciones para medir la estabilidad de los segmentos
N_SILHOUETTE = _env('N_SILHOUETTE', 2000, int)        # usuarios muestreados para calcular el silhouette (cuesta O(n^2))

# ----------------------------- Perceptrón ------------------------------------
N_MUESTRAS_PMC = _env('N_MUESTRAS_PMC', 20000, int)   # pares (usuario, película) de entrenamiento
NEURONAS_OCULTAS = _env('NEURONAS_OCULTAS', 12, int)
ALFA_PMC = _env('ALFA_PMC', 0.1, float)
MAX_EPOCAS_PMC = _env('MAX_EPOCAS_PMC', 40, int)
E_PMC = _env('E_PMC', 0.02, float)                    # error medio objetivo
PACIENCIA_PMC = _env('PACIENCIA_PMC', 5, int)         # épocas sin mejorar el RMSE de validación antes de parar (0 = sin paro temprano)
PERFIL_SIN_FUGA = _env('PERFIL_SIN_FUGA', True, bool)  # True: el perfil de entrenamiento NO incluye la calificación que se predice

# ----------------------------- Evaluación ------------------------------------
N_PARES_PRUEBA = _env('N_PARES_PRUEBA', 0, int)       # calificaciones ocultas evaluadas para RMSE/MAE (0 = TODAS las ocultas; n > 0 = muestra aleatoria de n con semilla fija)
N_USUARIOS_EVAL = _env('N_USUARIOS_EVAL', 300, int)   # usuarios evaluados en Hit Rate
N_NEGATIVOS = _env('N_NEGATIVOS', 99, int)            # películas no vistas aleatorias por usuario
TOP_K = _env('TOP_K', 5, int)
MIN_VOTOS_REC = _env('MIN_VOTOS_REC', 20, int)        # votos mínimos para ser candidata
K_BAYES = _env('K_BAYES', 20, int)                    # suavizado de la media de la película: (suma + K*media_global)/(n + K). Parámetro distinto de MIN_VOTOS_REC
TAM_SOPORTE = [2, 5, 10, 20, 50]                      # calificaciones conocidas del usuario nuevo (experimento de arranque en frío)
PROP_USUARIOS_NUEVOS = _env('PROP_USUARIOS_NUEVOS', 0.2, float)  # usuarios que NUNCA se ven al entrenar (arranque en frío)
MARGEN_USUARIOS_NUEVOS = 10                           # un usuario nuevo es elegible si tiene al menos max(TAM_SOPORTE) + este margen de calificaciones
ORDENES_SOPORTE = ['aleatorio', 'cronologico']        # cómo se eligen las s calificaciones conocidas del usuario nuevo (cronologico necesita timestamps)
DIM_EMBEDDING = _env('DIM_EMBEDDING', 32, int)        # tamaño del embedding de la red de PyTorch (comparación con la industria)

# ----------------------------- Extensión VAD ---------------------------------
SEMILLAS_VAD = [42, 43, 44]
VAD_POTENCIA = _env('VAD_POTENCIA', 2.0, float)       # peso de cada etiqueta = relevancia ** VAD_POTENCIA
N_SOLAPE = _env('N_SOLAPE', 150, int)
N_BOOTSTRAP = _env('N_BOOTSTRAP', 5000, int)
N_PERMUTACIONES = _env('N_PERMUTACIONES', 10000, int)   # inversiones de signo para el valor p de las comparaciones pareadas
N_USUARIOS_EVAL_VAD = _env('N_USUARIOS_EVAL_VAD', 1000, int)   # usuarios del Top-5 en la extensión VAD
N_EXTREMOS_VAD = 100                                  # tamaño de los extremos (más altas / más bajas) para comparar el VAD exacto con el completo

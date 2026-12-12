# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 2026

@author: Mario Sánchez

PROYECTO FINAL IDI 2 - CineMap
CineMap: recomendación de películas con un SOM, K-medias y un MLP, sobre MovieLens 25M
(GroupLens, Universidad de Minnesota).

Objetivo: dado un usuario (incluso uno nuevo con pocas calificaciones), estimar
la calificación que daría a películas que no ha visto y recomendar el Top-5.

Pipeline (igual que la infografía):
  Paso 1  Mapa de películas   -> Kohonen (SOM) sobre el genoma de etiquetas (1,128 rasgos)
  Paso 2  Perfil del usuario  -> calificaciones centradas en su promedio, pintadas en el mapa
  Paso 3  Segmentos de gusto  -> K-medias sobre los perfiles de usuario
  Paso 4  Predicción          -> Perceptrón multicapa (descenso de gradiente propio)
  Paso 5  Recomendación       -> Top-5 de películas no vistas con mayor calificación estimada
  Validación: se ocultan 20% de las calificaciones de cada usuario; métricas RMSE y
  Hit Rate@5, comparadas contra azar, la media de la película y las películas más votadas.

Las funciones c_ini, centroides, clase (Tarea 10) y fx, forward, backward, graficar,
perceptron_mc, decimales, pmc_prueba, test_train (Perceptrón multicapa) conservan su
estructura. Los cambios están marcados con "MODIFICACIÓN" u "OPTIMIZACIÓN".
"""

import os
import zipfile
import time
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
from . import config as _cfg
if not _cfg.MOSTRAR_GRAFICAS:
    matplotlib.use('Agg')            # sin ventanas: las figuras solo se guardan en disco
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Los parámetros viven en config.py (se pueden sobrescribir con variables de entorno CINEMAP_*)
from .config import (RUTA_DATOS, URL_DATOS, CARPETA_DATOS, CARPETA_SALIDA, SEMILLA, N_USUARIOS,
                     MIN_CALIF_USUARIO, PROP_OCULTAS, ANCHO_MAPA, ALTO_MAPA, SOM_ALFA_INI,
                     SOM_MAX_EPOCAS, SOM_TOL, K_SEGMENTOS, LISTA_K, N_MUESTRAS_PMC,
                     NEURONAS_OCULTAS, ALFA_PMC, MAX_EPOCAS_PMC, E_PMC, N_PARES_PRUEBA,
                     N_USUARIOS_EVAL, N_NEGATIVOS, TOP_K, MIN_VOTOS_REC, N_SILHOUETTE, K_BAYES)

INFO_SOM = {}      # último cambio y si el SOM convergió por tolerancia (lo llena entrenar_som)

def _mostrar():
    """Muestra la figura solo si se pidió (MOSTRAR_GRAFICAS) y siempre la cierra."""
    if _cfg.MOSTRAR_GRAFICAS:
        plt.show()
    plt.close()

# =============================================================================
# FUNCIONES DE LA TAREA 10 (Kohonen / K-medias)
# =============================================================================
def c_ini(datos: list, k: int = 2, semilla: int = 42):
    if k < 2: raise ValueError("k tiene que ser mayor o igual a 2")
    np.random.seed(semilla)
    
    vals_min = datos.min().to_list()
    vals_max = datos.max().to_list()
    
    c_ini = [
        np.random.uniform(mn, mx, k)
        for mn, mx in zip(vals_min, vals_max)
    ]
    
    return np.array(c_ini).T

# MODIFICACIÓN: se agregan rejilla, sigma y alfa_ini para que Kohonen actualice
# también a los vecinos del ganador en el mapa 2D (SOM). Con rejilla=None el
# comportamiento es el original (solo se actualiza la neurona ganadora).
def centroides(datos, k=None, previos=None, epoca:int = 1, o:int = 1,
               rejilla=None, sigma:float = 1.0, alfa_ini:float = 1.0):
    if o == 1:
        np_df = datos.to_numpy()
        kohonen = previos.copy()
        f = datos.shape[0]
        c = datos.shape[1]
        clase = np.zeros((f, c), dtype=np.float32)  # OPTIMIZACIÓN: float32 ahorra memoria
        alpha = alfa_ini/(epoca+1)
        i = 0
        
        if rejilla is not None:
            d2_rej = np.sum((rejilla[:, None, :] - rejilla[None, :, :])**2, axis=2)
        
        if k is not None and previos is not None:
            for d in np_df:
                v = d - kohonen
                l = np.sqrt(np.sum(v**2, axis=1))
                mejor_ctrd = np.argmin(l)
                if rejilla is None:
                    kohonen[mejor_ctrd] += alpha*v[mejor_ctrd]
                else:
                    h = np.exp(-d2_rej[mejor_ctrd]/(2*sigma**2))
                    kohonen += alpha*h[:, None]*v
                clase[i] = previos[mejor_ctrd]
                i += 1
    
        return kohonen, clase
    
    if o == 2:
        cols = datos.columns.to_list()
        cols.remove('Clase')
        k_means = datos.groupby('Clase')[cols].mean()

        if k is not None:
            k_means = np.array(k_means.reindex(np.arange(1, k+1)))
            vacios = np.isnan(k_means).any(axis=1)
            k_means[vacios] = previos[vacios]
            return k_means

        return np.array(k_means)
    
def clase(centroides, datos):
    f1 = centroides.shape[0]
    c1 = centroides.shape[1]
    f2 = datos.shape[0]
    # OPTIMIZACIÓN: distancias cuadradas de todos los datos a todos los centroides
    # sin ciclos: ||x-c||² = ||x||² - 2x·c + ||c||², por bloques para cuidar memoria.
    X = np.asarray(datos, dtype=float)
    clase = np.zeros(f2)
    centr = np.zeros((f2,c1))
    c2 = np.sum(centroides**2, axis=1)
    bloque = 2000
    for ini in range(0, f2, bloque):
        xb = X[ini:ini+bloque]
        dist = np.sum(xb**2, axis=1)[:, None] - 2*xb@centroides.T + c2[None, :]
        dist_ix = dist.argmin(axis=1)
        clase[ini:ini+bloque] = dist_ix+1
        centr[ini:ini+bloque] = centroides[dist_ix]
    
    return clase.astype(int), centr

# =============================================================================
# FUNCIONES DEL PERCEPTRÓN MULTICAPA
# =============================================================================
def fx(a, x):
    
    fx = 1/(1 + np.exp(-a*x))
    
    return fx

def forward(w_h, w_o, a, x_i):
    net_h = np.reshape(w_h@x_i, (w_h.shape[0], 1))
    y_h = fx(a, net_h)
    net_o = w_o@y_h
    y = fx(a, net_o)
    return y, y_h

def backward(a, d_o, y, y_h, w_o, x_i, alfa):
    delta_o = (d_o-y)*a*y*(1-y)
    delta_h = a*y_h*(1-y_h)*(w_o.T@delta_o)
    delta_w_o = (alfa*delta_o)@y_h.T
    delta_w_h = (alfa*delta_h)@x_i.T
    return delta_o, delta_w_h, delta_w_o

# MODIFICACIÓN: parámetro archivo para guardar la gráfica (para el PDF)
def graficar(x, y, archivo=None):
    plt.plot(x, y)
    plt.xlabel('Épocas')
    plt.ylabel('Error')
    plt.title('Gráfica del error')
    plt.yscale('log')
    plt.grid(True)
    if archivo is not None:
        plt.savefig(archivo, dpi=150, bbox_inches='tight')
    _mostrar()

# MODIFICACIÓN: se agregan max_epocas (antes fijo en 30000), normalizar (error medio
# por muestra, para que E no dependa del número de datos), estricto (si es False
# regresa lo obtenido al agotar las épocas en lugar de lanzar ValueError) y archivo_graf.
# MODIFICACIÓN (v2): val=(X_val, D_val) y historial permiten registrar MAE/RMSE en ESTRELLAS por época
# (el "error" original es la norma L1 de los deltas de salida, que incluye la derivada de la sigmoide y
# no es una métrica interpretable); paciencia>0 activa paro temprano por RMSE de validación y restaura
# los mejores pesos.
def _salida_red(X, w_h, w_o, a: float = 1.0):
    """Salida de la red (0-1) para muchas filas a la vez (equivale a llamar forward fila por fila)."""
    X = np.asarray(X, dtype=float)
    H = 1/(1 + np.exp(-a*(X@w_h.T)))
    return (1/(1 + np.exp(-a*(H@w_o.T)))).reshape(-1)

def perceptron_mc(datos_X, salidas_D, alfa: float = 1, neuronas_L: int = 0, a: float = 1, E: float = 1e-1,
                  max_epocas: int = 30000, normalizar: bool = False, estricto: bool = True,
                  archivo_graf=None, semilla: int = 42, val=None, historial=None, paciencia: int = 0):
    x_i = np.array(datos_X)
    d_o = np.array(salidas_D)
    Q, N = x_i.shape
    if len(d_o.shape) > 1:
        M = d_o.shape[1]
    else:
        M = 1

    if neuronas_L == 0:
        L = N + M
    else:
        L = neuronas_L
    print('Q, N, M, L')
    print(Q, N, M, L)

    np.random.seed(semilla)
    w_h = np.random.uniform(-1.0,1.0,(L, N))
    w_o = np.random.uniform(-1.0,1.0,(M, L))

    iteraciones, deltas, errs, epocs, salidas = [], [], [], [], []
    delta_o = np.inf
    i, epoc = 1, 1
    lim_it = Q*max_epocas
    error = np.inf
    registrar = historial is not None or (paciencia > 0 and val is not None)
    mejor_val, mejores, sin_mejora = np.inf, None, 0
    if val is not None:
        X_val, D_val = np.asarray(val[0], dtype=float), np.asarray(val[1], dtype=float).reshape(-1)

    def _restaurar():
        if mejores is not None:
            w_h[:] = mejores[0]; w_o[:] = mejores[1]

    while i < lim_it:
        for f in np.arange(0, Q):
            y, y_h = forward(w_h, w_o, a, x_i[f,:])
            salidas.append(y.flatten())

            if len(d_o.shape) > 1:
                d_o_aux = d_o[f,:]
            else:
                d_o_aux = d_o[f]

            delta_o, delta_w_h, delta_w_o = backward(a, np.reshape(d_o_aux, (M, 1)), y, y_h, w_o, np.reshape(x_i[f,:], (N, 1)), alfa)
            deltas.append(delta_o.flatten())
            iteraciones.append(i)

            if i%Q == 0:
                error = np.linalg.norm(deltas, 1)
                if normalizar:
                    error = error/Q
                errs.append(error)
                epocs.append(epoc)
                if registrar:
                    y_ep = np.array(salidas).reshape(-1)
                    d_ep = np.asarray(d_o, dtype=float).reshape(-1)
                    fila = {'epoca': epoc, 'error_deltas': float(error),
                            'MAE_entrenamiento_estrellas': float(4.5*np.mean(np.abs(y_ep-d_ep))),
                            'RMSE_entrenamiento_estrellas': float(4.5*np.sqrt(np.mean((y_ep-d_ep)**2)))}
                    if val is not None:
                        dv = _salida_red(X_val, w_h, w_o, a)-D_val
                        fila['MAE_validacion_estrellas'] = float(4.5*np.mean(np.abs(dv)))
                        fila['RMSE_validacion_estrellas'] = float(4.5*np.sqrt(np.mean(dv**2)))
                        if fila['RMSE_validacion_estrellas'] < mejor_val - 1e-6:
                            mejor_val, mejores, sin_mejora = fila['RMSE_validacion_estrellas'], (w_h.copy(), w_o.copy()), 0
                        else:
                            sin_mejora += 1
                    if historial is not None:
                        historial.append(fila)
                if epoc % 5 == 0:
                    print(f'Época {epoc}: error = {error:.4g}')
                if error < E:
                    graficar(epocs, errs, archivo_graf)
                    return error, i, w_o, w_h, salidas, deltas, L
                if paciencia > 0 and val is not None and sin_mejora >= paciencia:
                    _restaurar()
                    print(f'Paro temprano en la época {epoc}: el RMSE de validación no mejora desde hace {paciencia} épocas '
                          f'(mejor {mejor_val:.4f} estrellas).')
                    graficar(epocs, errs, archivo_graf)
                    return error, i, w_o, w_h, salidas, deltas, L

                epoc += 1
                deltas.clear()
                salidas.clear()

            w_o += delta_w_o.astype('float')
            w_h += delta_w_h.astype('float')
            i += 1

    if paciencia > 0 and val is not None:
        _restaurar()
    graficar(epocs, errs, archivo_graf)
    if estricto:
        raise ValueError(f"No se alcanzó la exactitud después de {lim_it} ciclos de carrusel. El error es: {error:.4g}")
    print(f"Aviso: no se alcanzó E={E} en {max_epocas} épocas. Error final: {error:.4g}")
    return error, i, w_o, w_h, salidas, deltas, L

def verificar_gradiente(L: int = 5, N: int = 4, a: float = 1.0, semilla: int = 0, eps: float = 1e-6):
    """
    Comprobación numérica de backward(): compara el gradiente analítico con diferencias finitas centradas
    de la pérdida 0.5*(d-y)^2. backward() devuelve alfa*(-dL/dw), así que con alfa=1 es -gradiente.
    Regresa la mayor diferencia absoluta (debe ser ~1e-9 o menor).
    """
    rng = np.random.RandomState(semilla)
    w_h = rng.uniform(-1, 1, (L, N)); w_o = rng.uniform(-1, 1, (1, L))
    x = rng.rand(N); d = np.array([[0.7]])
    def perdida(wh, wo):
        y, _ = forward(wh, wo, a, x)
        return 0.5*float(((d-y)**2).item())
    y, y_h = forward(w_h, w_o, a, x)
    _, dwh, dwo = backward(a, d, y, y_h, w_o, x.reshape(N, 1), 1.0)
    dif = 0.0
    for W, analitico, es_h in ((w_h, -dwh, True), (w_o, -dwo, False)):
        for idx in np.ndindex(*W.shape):
            orig = W[idx]
            W[idx] = orig+eps; p1 = perdida(w_h, w_o)
            W[idx] = orig-eps; p2 = perdida(w_h, w_o)
            W[idx] = orig
            dif = max(dif, abs((p1-p2)/(2*eps) - analitico[idx]))
    return float(dif)

def decimales(arr):

    np_arr = np.array(arr, dtype=float)
    
    formato = np.array([[f"{val:.1f}" for val in row] for row in np_arr])
    
    for row in formato:
        print("  ".join(row))
        
def pmc_prueba(x, w_h, w_o, a: float = 1):
    x_i = np.array(x)
    Q, N = x_i.shape
    
    salidas = []
    
    for f in np.arange(0, Q):
        y, _ = forward(w_h, w_o, a, x_i[f,:])
        salidas.append(y.flatten())
        
    return salidas

def test_train(df, col_y:str = "", proporcion:tuple = (0.7, 0.3)):
    np.random.seed(42)
    
    f, c = df.shape
    train, test = pd.DataFrame(), pd.DataFrame()
    
    if col_y == "":
        col_y = df.columns[-1]
    
    num_filas_train = proporcion[0] * f
    num_filas_test = np.round(proporcion[1] * f).astype(int)
    proporcion_y = df[col_y].value_counts(normalize=True)
    filas_rndm = df.sample(frac=1, random_state=np.random.randint(0, 10000))
    for e in range(proporcion_y.size):
        ix = proporcion_y.index[e]
        num_filas_agregar = np.round(num_filas_train * proporcion_y.iloc[e]).astype(int)
        f_nuevas = filas_rndm[filas_rndm[col_y] == ix].head(num_filas_agregar)
        train = pd.concat([train, f_nuevas], ignore_index=True)
        num_filas_agregar = np.round(num_filas_test * proporcion_y.iloc[e]).astype(int)
        f_nuevas = filas_rndm[filas_rndm[col_y] == ix].tail(num_filas_agregar)
        test = pd.concat([test, f_nuevas], ignore_index=True)
        
    train_rndm = train.sample(frac=1, random_state=np.random.randint(0, 10000))
    test_rndm = test.sample(frac=1, random_state=np.random.randint(0, 10000))
    
    y_train = train_rndm[col_y]
    X_train = train_rndm.drop(columns=[col_y])
    y_test = test_rndm[col_y]
    X_test = test_rndm.drop(columns=[col_y])
    
    return X_train, y_train, X_test, y_test

# =============================================================================
# FUNCIONES NUEVAS DEL PROYECTO
# =============================================================================
def _descargar_archivo(url: str, destino: str):
    """Descarga `url` a `destino` verificando el certificado SSL.
    Usa los certificados de `certifi` si está instalado (corrige el error
    CERTIFICATE_VERIFY_FAILED frecuente en Python de Windows y macOS).
    Si falla, borra el archivo parcial y explica cómo descargarlo a mano."""
    import ssl
    try:
        import certifi
        contexto = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        contexto = ssl.create_default_context()
    try:
        with urllib.request.urlopen(url, context=contexto) as resp, open(destino, 'wb') as f:
            while True:
                bloque = resp.read(1 << 20)
                if not bloque:
                    break
                f.write(bloque)
    except Exception as e:
        if os.path.exists(destino):
            os.remove(destino)
        raise RuntimeError(
            f'No se pudo descargar {url}: {e}\n'
            f'Soluciones: (1) pip install certifi y vuelve a ejecutar; o '
            f'(2) descarga el archivo en el navegador y guárdalo como "{destino}" '
            f'(el programa lo descomprime solo).') from e

def _md5_archivo(ruta: str) -> str:
    import hashlib
    h = hashlib.md5()
    with open(ruta, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()

def verificar_md5(zip_local: str, esperado=None, url_md5=None):
    """
    Verifica la integridad del zip de MovieLens ANTES de descomprimirlo. El MD5 esperado se toma de
    (en este orden): el argumento, la variable CINEMAP_MD5_DATOS o el archivo '<URL del zip>.md5' que
    publica GroupLens. Si no hay forma de obtenerlo solo avisa (no bloquea). Si no coincide, borra el
    zip y lanza RuntimeError. Nota: el .md5 viene del mismo servidor, así que detecta descargas
    corruptas o incompletas; no protege contra un servidor comprometido.
    """
    import re
    esperado = esperado or _cfg.MD5_DATOS or None
    if esperado is None:
        try:
            import ssl
            try:
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = ssl.create_default_context()
            with urllib.request.urlopen(url_md5 or (URL_DATOS + '.md5'), context=ctx, timeout=30) as r:
                m = re.search(r'\b[0-9a-fA-F]{32}\b', r.read().decode('utf8', 'ignore'))
            esperado = m.group(0) if m else None
        except Exception as e:
            print(f'Aviso: no se pudo obtener el MD5 publicado por GroupLens ({e}); no se verificó la integridad.')
            return None
    if not esperado:
        print('Aviso: el archivo .md5 no tiene un valor reconocible; no se verificó la integridad.')
        return None
    real = _md5_archivo(zip_local)
    if real.lower() != esperado.lower():
        os.remove(zip_local)
        raise RuntimeError(f'El MD5 de {zip_local} ({real}) no coincide con el esperado ({esperado}). '
                           'Se borró el archivo; vuelve a ejecutar para descargarlo de nuevo.')
    print(f'MD5 verificado ({real}).')
    return real

def descargar_datos(ruta: str = RUTA_DATOS):
    """Descarga y descomprime MovieLens 25M (GroupLens) si la carpeta no existe.
    Los datos no se incluyen en el repositorio: la licencia de GroupLens no permite redistribuirlos."""
    if os.path.isdir(ruta):
        return
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    zip_local = os.path.join(CARPETA_DATOS, 'ml-25m.zip')
    if not os.path.exists(zip_local):
        print('Descargando MovieLens 25M (~250 MB) desde GroupLens...')
        _descargar_archivo(URL_DATOS, zip_local)
    verificar_md5(zip_local)
    with zipfile.ZipFile(zip_local) as z:
        z.extractall(CARPETA_DATOS)

def cargar_datos(ruta: str = RUTA_DATOS, n_usuarios: int = N_USUARIOS, min_calif: int = MIN_CALIF_USUARIO):
    """
    Regresa:
      df_genoma : DataFrame (películas con genoma x 1,128 rasgos), índice = movieId
      peliculas : DataFrame de movies.csv indexado por movieId
      calif     : DataFrame con columnas u (usuario 0..U-1), m (película 0..M-1, fila de df_genoma) y rating
    """
    peliculas = pd.read_csv(f'{ruta}/movies.csv').set_index('movieId')
    genoma = pd.read_csv(f'{ruta}/genome-scores.csv',
                         dtype={'movieId': 'int32', 'tagId': 'int32', 'relevance': 'float32'})
    ids_pel = np.sort(genoma['movieId'].unique())
    ids_tag = np.sort(genoma['tagId'].unique())
    matriz = np.zeros((ids_pel.size, ids_tag.size), dtype=np.float32)
    matriz[np.searchsorted(ids_pel, genoma['movieId'].to_numpy()),
           np.searchsorted(ids_tag, genoma['tagId'].to_numpy())] = genoma['relevance'].to_numpy()
    df_genoma = pd.DataFrame(matriz, index=ids_pel, columns=[f't{j}' for j in range(ids_tag.size)])
    del genoma

    cols = ['userId', 'movieId', 'rating'] + (['timestamp'] if 'timestamp' in pd.read_csv(f'{ruta}/ratings.csv', nrows=0).columns else [])
    calif = pd.read_csv(f'{ruta}/ratings.csv', usecols=cols,
                        dtype={'userId': 'int32', 'movieId': 'int32', 'rating': 'float32', 'timestamp': 'int64'})
    calif = calif[calif['movieId'].isin(ids_pel)]
    cuenta = calif['userId'].value_counts()
    elegibles = cuenta[cuenta >= min_calif].index.to_numpy()
    rng = np.random.RandomState(SEMILLA)
    elegidos = rng.choice(np.sort(elegibles), size=min(n_usuarios, elegibles.size), replace=False)
    calif = calif[calif['userId'].isin(elegidos)].copy()
    calif['u'] = pd.factorize(calif['userId'])[0]
    calif['m'] = np.searchsorted(ids_pel, calif['movieId'].to_numpy())
    if 'timestamp' in calif.columns:
        calif['ts'] = calif['timestamp']          # se conserva para el corte temporal (SPLIT=temporal)
        calif = calif[['u', 'm', 'rating', 'ts']].reset_index(drop=True)
    else:
        calif = calif[['u', 'm', 'rating']].reset_index(drop=True)
    return df_genoma, peliculas, calif

def ocultar_calificaciones(calif, proporcion: float = PROP_OCULTAS, modo=None):
    """
    Oculta 'proporcion' de las calificaciones de CADA usuario (conjunto de prueba).
    modo='aleatorio' (por defecto): se ocultan al azar.
    modo='temporal': se ocultan las MÁS RECIENTES de cada usuario (por timestamp; los empates se rompen al azar).
    Es un corte temporal por usuario, no un corte global en el tiempo.
    """
    modo = modo or _cfg.SPLIT
    rng = np.random.RandomState(SEMILLA)
    if modo == 'temporal':
        if 'ts' not in calif.columns:
            raise ValueError("El corte temporal necesita la columna 'ts' (timestamp de MovieLens).")
        clave = calif['ts'].to_numpy(dtype=np.float64) + 0.5*rng.rand(len(calif))   # ts entero: el ruido <1 solo desempata
    elif modo == 'aleatorio':
        clave = rng.rand(len(calif))
    else:
        raise ValueError(f"modo de corte desconocido: {modo!r} (usa 'aleatorio' o 'temporal')")
    aleatorio = pd.Series(clave, index=calif.index)
    pos = aleatorio.groupby(calif['u']).rank(pct=True)
    oculta = pos > (1 - proporcion)
    return calif[~oculta].reset_index(drop=True), calif[oculta].reset_index(drop=True)

def entrenar_som(df_peliculas, ancho: int = ANCHO_MAPA, alto: int = ALTO_MAPA,
                 alfa_ini: float = SOM_ALFA_INI, max_epocas: int = SOM_MAX_EPOCAS, tol: float = SOM_TOL,
                 semilla: int = 42):
    """Paso 1: Kohonen con la misma estructura de ciclo de la Tarea 10, con vecindad en rejilla."""
    k = ancho*alto
    rejilla = np.array([(x, y) for y in range(alto) for x in range(ancho)], dtype=float)  # índice = y*ancho + x
    sigma_ini = max(ancho, alto)/2
    
    epoca = 1
    sigma = sigma_ini
    ctrs_ini = c_ini(df_peliculas, k, semilla)
    df_ep = df_peliculas.sample(frac=1, random_state=epoca + semilla - 42)   # orden aleatorio por época
    c_kohonen, _ = centroides(df_ep, k, ctrs_ini, epoca, 1, rejilla, sigma, alfa_ini)
    cambio = np.max(np.linalg.norm(c_kohonen - ctrs_ini, axis=1))   # mayor desplazamiento de UNA neurona
    print(f'Kohonen época {epoca}: cambio = {cambio:.4g}')
    while cambio > tol and epoca < max_epocas:
        epoca += 1
        sigma = max(0.5, sigma_ini*0.75**(epoca-1))
        ctrs_ini = c_kohonen
        df_ep = df_peliculas.sample(frac=1, random_state=epoca + semilla - 42)
        c_kohonen, _ = centroides(df_ep, k, ctrs_ini, epoca, 1, rejilla, sigma, alfa_ini)
        cambio = np.max(np.linalg.norm(c_kohonen - ctrs_ini, axis=1))   # mayor desplazamiento de UNA neurona
        print(f'Kohonen época {epoca}: cambio = {cambio:.4g}  (sigma={sigma:.2f})')
    INFO_SOM.update({'cambio': float(cambio), 'convergio': bool(cambio <= tol)})
    return c_kohonen, epoca

def calidad_som(datos, centros, ancho: int = ANCHO_MAPA, alto: int = ALTO_MAPA, n_permutaciones: int = 20, semilla: int = 0):
    """
    Calidad estándar de un mapa autoorganizado (además del cambio entre épocas, que solo mide convergencia):
      error_cuantizacion        distancia euclidiana media de cada película a su neurona ganadora (BMU).
      error_cuantizacion_rel    lo anterior dividido entre la distancia media de las películas al centro global
                                (equivale a una sola neurona): 1 = el mapa no resume nada, cerca de 0 = resume mucho.
      error_topografico         fracción de películas cuya 1ª y 2ª neurona más cercanas NO son vecinas en la rejilla
                                (vecina = a lo más 1 paso en horizontal, vertical o diagonal). Menor = mejor preserva la topología.
      error_topografico_azar    el mismo error si se colocan las mismas 64 neuronas en posiciones AL AZAR de la rejilla
                                (promedio de n_permutaciones); sirve de referencia: un mapa ordenado debe quedar muy por debajo.
    """
    X = np.asarray(datos, dtype=float); C = np.asarray(centros, dtype=float)
    d2 = np.empty((X.shape[0], C.shape[0]))
    c2 = np.sum(C**2, axis=1)
    for ini in range(0, X.shape[0], 2000):
        xb = X[ini:ini+2000]
        d2[ini:ini+2000] = np.sum(xb**2, axis=1)[:, None] - 2*xb@C.T + c2[None, :]
    d2 = np.maximum(d2, 0)
    orden = np.argsort(d2, axis=1)[:, :2]
    qe = float(np.mean(np.sqrt(d2[np.arange(X.shape[0]), orden[:, 0]])))
    d_centro = float(np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)))
    xy = np.column_stack([np.arange(C.shape[0]) % ancho, np.arange(C.shape[0]) // ancho])
    def _te(posicion):
        a, b = posicion[orden[:, 0]], posicion[orden[:, 1]]
        return float(np.mean(np.max(np.abs(a - b), axis=1) > 1))
    rng = np.random.RandomState(semilla)
    te_azar = float(np.mean([_te(xy[rng.permutation(C.shape[0])]) for _ in range(n_permutaciones)]))
    return {'error_cuantizacion': qe, 'error_cuantizacion_rel': qe/d_centro, 'error_topografico': _te(xy),
            'error_topografico_azar': te_azar}

def perfil_usuarios(u, m, r, n_usr, neurona_pel, n_neuronas):
    """
    Paso 2: perfil de cada usuario sobre el mapa. Para cada neurona: promedio de sus
    calificaciones CENTRADAS en su propio promedio, de las películas que caen ahí.
    Regresa perfil (n_usr x n_neuronas), conteo de calificaciones por neurona y media del usuario.
    """
    u = np.asarray(u); m = np.asarray(m); r = np.asarray(r, dtype=float)
    cnt_u = np.bincount(u, minlength=n_usr)
    media = np.bincount(u, weights=r, minlength=n_usr)/np.maximum(cnt_u, 1)
    centrada = r - media[u]
    idx = u*n_neuronas + neurona_pel[m]
    suma = np.bincount(idx, weights=centrada, minlength=n_usr*n_neuronas).reshape(n_usr, n_neuronas)
    conteo = np.bincount(idx, minlength=n_usr*n_neuronas).reshape(n_usr, n_neuronas)
    perfil = suma/np.maximum(conteo, 1)
    return perfil, conteo, media

def kmedias(df_o, k: int, max_iter: int = 100, semilla: int = 42):
    """Paso 3: K-medias con la estructura de la Tarea 10 (con tope de iteraciones)."""
    df = df_o.copy()
    ctrs_ini = c_ini(df_o, k, semilla)
    clases, _ = clase(ctrs_ini, df_o)
    df["Clase"] = clases
    k_means = centroides(df, k, ctrs_ini, o = 2)
    it = 1
    while not np.allclose(k_means, ctrs_ini) and it < max_iter:
        ctrs_ini = k_means
        clases_ini = clases
        clases, centr = clase(ctrs_ini, df_o)
        df["Clase"] = clases
        k_means = centroides(df, k, ctrs_ini, o = 2)
        it += 1
        if np.all(clases_ini == clases):
            print("Las clases son iguales entre las ultimas 2 iteraciones")
            break
    clases, centr = clase(k_means, df_o)
    sse = float(np.sum((df_o.to_numpy() - centr)**2))
    return k_means, clases, sse

def completar_perfil(perfil, conteo, centros, clases):
    """Zonas del mapa sin calificaciones se rellenan con el valor de su segmento de gusto."""
    completo = perfil.copy()
    vacio = conteo == 0
    completo[vacio] = centros[clases-1][vacio]
    return completo

def construir_caracteristicas_filas(perfil_f, clases_f, media_f, m_idx, neurona_pel, n_clases):
    """
    Entradas del perceptrón cuando cada fila trae SU PROPIO perfil (perfil_f: filas x neuronas),
    segmento (clases_f), promedio del usuario (media_f) y película (m_idx).
    """
    perfil_f = np.asarray(perfil_f); m_idx = np.asarray(m_idx)
    neu = neurona_pel[m_idx]
    pos_x = (neu % ANCHO_MAPA)/(ANCHO_MAPA-1)
    pos_y = (neu // ANCHO_MAPA)/(ALTO_MAPA-1)
    afinidad = perfil_f[np.arange(perfil_f.shape[0]), neu]
    seg = np.eye(n_clases)[np.asarray(clases_f)-1]
    media_n = (np.asarray(media_f) - 0.5)/4.5
    X = np.hstack([perfil_f, pos_x[:, None], pos_y[:, None], afinidad[:, None],
                   seg, media_n[:, None], np.ones((perfil_f.shape[0], 1))])
    nombres = ([f'perfil{j}' for j in range(perfil_f.shape[1])] + ['pos_x', 'pos_y', 'afinidad']
               + [f'seg{j+1}' for j in range(n_clases)] + ['media_usuario', 'sesgo'])
    return pd.DataFrame(X, columns=nombres)

def construir_caracteristicas(perfil, clases, media, u_idx, m_idx, neurona_pel, n_clases):
    """
    Entradas del perceptrón para pares (usuario, película):
    perfil del usuario + posición de la película en el mapa (x, y) + afinidad del usuario
    con esa zona + segmento (one-hot) + promedio del usuario + sesgo.
    """
    u_idx = np.asarray(u_idx)
    return construir_caracteristicas_filas(perfil[u_idx], clases[u_idx], media[u_idx], m_idx, neurona_pel, n_clases)

def caracteristicas_sin_fuga(train, pares, n_usr, neurona_pel, n_neuronas, centros):
    """
    Entradas de ENTRENAMIENTO sin fuga de información (leave-one-out exacto por par).

    Para cada par (u, m, r) de `pares` el perfil del usuario se calcula SIN la calificación r:
    ni el promedio del usuario, ni la zona que contiene a m, ni el segmento incluyen r. Así la
    entrada no contiene la respuesta que la red debe predecir, igual que en un usuario real
    al que se le pide estimar una película que aún no ha calificado.
    Limitación residual: el mapa (SOM, que solo usa el genoma) y los centroides de K-medias se
    ajustaron con todos los usuarios de entrenamiento; el efecto de una sola calificación sobre
    ellos es despreciable pero no nulo.
    """
    u = train['u'].to_numpy(); m = train['m'].to_numpy(); r = train['rating'].to_numpy(dtype=float)
    cnt_u = np.bincount(u, minlength=n_usr)
    suma_u = np.bincount(u, weights=r, minlength=n_usr)
    idx = u*n_neuronas + neurona_pel[m]
    S = np.bincount(idx, weights=r, minlength=n_usr*n_neuronas).reshape(n_usr, n_neuronas)
    C = np.bincount(idx, minlength=n_usr*n_neuronas).reshape(n_usr, n_neuronas)
    up = pares['u'].to_numpy(); mp = pares['m'].to_numpy(); rp = pares['rating'].to_numpy(dtype=float)
    kp = neurona_pel[mp]
    n_otras = cnt_u[up] - 1
    media_global = r.mean()
    media_loo = np.where(n_otras > 0, (suma_u[up] - rp)/np.maximum(n_otras, 1), media_global)
    Sp = S[up].copy(); Cp = C[up].copy()
    ar = np.arange(up.size)
    Sp[ar, kp] -= rp
    Cp[ar, kp] -= 1
    perfil = (Sp - Cp*media_loo[:, None])/np.maximum(Cp, 1)
    perfil = np.clip(perfil/2.0, -1, 1)
    clases = clase(centros, perfil)[0]
    perfil_c = completar_perfil(perfil, Cp, centros, clases)
    return perfil_c, clases, media_loo

def _salida_a_estrellas(y):
    return 0.5 + 4.5*y

def predecir_calificacion(X, w_h, w_o):
    """Salida de la red (0-1) convertida a estrellas (0.5-5). Vectorizada (equivale a pmc_prueba)."""
    return _salida_a_estrellas(_salida_red(X, w_h, w_o))

def rmse(real, pred):
    return float(np.sqrt(np.mean((np.asarray(real, dtype=float) - np.asarray(pred, dtype=float))**2)))

def mae(real, pred):
    return float(np.mean(np.abs(np.asarray(real, dtype=float) - np.asarray(pred, dtype=float))))

# =============================================================================
# SELECCIÓN DE k (K-medias): silhouette, Davies-Bouldin y estabilidad (índice de Rand ajustado)
# =============================================================================
def _dist(X, Y):
    d2 = np.sum(X**2, axis=1)[:, None] - 2*X@Y.T + np.sum(Y**2, axis=1)[None, :]
    return np.sqrt(np.maximum(d2, 0))

def silhouette_np(X, etiquetas, max_n: int = N_SILHOUETTE, semilla: int = 42):
    """Silhouette medio (en una muestra de max_n filas, por costo O(n^2)). Regresa nan si hay < 2 grupos."""
    X = np.asarray(X, dtype=float); l = np.asarray(etiquetas)
    rng = np.random.RandomState(semilla)
    idx = rng.choice(len(X), size=min(len(X), max_n), replace=False)
    Xs, ls = X[idx], l[idx]
    grupos = np.unique(ls)
    if grupos.size < 2:
        return float('nan')
    D = _dist(Xs, Xs)
    media_a = np.column_stack([D[:, ls == g].sum(axis=1)/np.sum(ls == g) for g in grupos])   # distancia media a cada grupo
    tam = np.array([np.sum(ls == g) for g in grupos])
    pos = np.searchsorted(grupos, ls)
    ar = np.arange(len(ls))
    a = np.array([D[i, ls == ls[i]].sum()/max(tam[pos[i]]-1, 1) for i in ar])
    otros = media_a.copy(); otros[ar, pos] = np.inf
    b = otros.min(axis=1)
    s = np.where(tam[pos] > 1, (b - a)/np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float(s.mean())

def davies_bouldin_np(X, etiquetas):
    """Índice de Davies-Bouldin (menor es mejor)."""
    X = np.asarray(X, dtype=float); l = np.asarray(etiquetas)
    grupos = np.unique(l)
    if grupos.size < 2:
        return float('nan')
    cen = np.array([X[l == g].mean(axis=0) for g in grupos])
    S = np.array([np.mean(np.linalg.norm(X[l == g] - cen[j], axis=1)) for j, g in enumerate(grupos)])
    M = _dist(cen, cen)
    np.fill_diagonal(M, np.inf)
    R = (S[:, None] + S[None, :])/M
    return float(np.mean(R.max(axis=1)))

def rand_ajustado(l1, l2):
    """Índice de Rand ajustado entre dos particiones (1 = idénticas; ~0 = al azar)."""
    l1 = np.unique(np.asarray(l1), return_inverse=True)[1]; l2 = np.unique(np.asarray(l2), return_inverse=True)[1]
    n = l1.size
    tabla = np.zeros((l1.max()+1, l2.max()+1))
    np.add.at(tabla, (l1, l2), 1)
    c2 = lambda x: x*(x-1)/2
    suma_ij = c2(tabla).sum(); a = c2(tabla.sum(axis=1)).sum(); b = c2(tabla.sum(axis=0)).sum()
    esperado = a*b/c2(n)
    maximo = (a+b)/2
    return float((suma_ij-esperado)/(maximo-esperado)) if maximo != esperado else 1.0

def evaluar_k(df_perfil, lista_k=LISTA_K, semillas=None):
    """
    Para cada k: SSE (inicialización de semilla 42), silhouette y Davies-Bouldin (promedio entre
    inicializaciones) y estabilidad = ARI medio entre las particiones de todas las inicializaciones.
    """
    semillas = semillas or _cfg.SEMILLAS_K
    X = df_perfil.to_numpy(dtype=float)
    filas = []
    for k in lista_k:
        parts, sse = [], []
        for s in semillas:
            _, cl, e = kmedias(df_perfil, k, semilla=s)
            parts.append(cl); sse.append(e)
        aris = [rand_ajustado(parts[i], parts[j]) for i in range(len(parts)) for j in range(i+1, len(parts))]
        filas.append({'k': k, 'SSE': sse[0], 'SSE_medio': float(np.mean(sse)),
                      'silhouette': float(np.mean([silhouette_np(X, p) for p in parts])),
                      'Davies_Bouldin': float(np.mean([davies_bouldin_np(X, p) for p in parts])),
                      'ARI_entre_inicializaciones': float(np.mean(aris)) if aris else float('nan')})
    return pd.DataFrame(filas)

def graficar_seleccion_k(tabla, k_elegido, archivo):
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, col, tit in zip(ax, ['SSE', 'silhouette', 'Davies_Bouldin', 'ARI_entre_inicializaciones'],
                           ['SSE (codo)', 'Silhouette (mayor es mejor)', 'Davies-Bouldin (menor es mejor)',
                            'Estabilidad: ARI entre inicializaciones']):
        a.plot(tabla['k'], tabla[col], 'o-'); a.axvline(k_elegido, color='gray', ls='--', lw=1)
        a.set_xlabel('k'); a.set_title(tit, fontsize=9); a.grid(True)
    plt.tight_layout(); plt.savefig(archivo, dpi=150, bbox_inches='tight')
    _mostrar()


MODOS_EVAL = {
    'muestra': 'ocultas + 99 negativas al azar entre TODO el catálogo no visto (protocolo original)',
    'muestra_dificil': 'ocultas + 99 negativas al azar entre las candidatas populares no vistas (negativas difíciles)',
    'operativo': 'las MISMAS candidatas que el recomendador real (≤2,000 más calificadas, con ≥MIN_VOTOS_REC votos), sin muestreo',
    'catalogo': 'catálogo completo no visto (ranking sobre todas las películas con genoma)',
}

def _ndcg(rel_top, n_relevantes, k):
    dcg = sum(float(rel_top[i])/np.log2(i+2) for i in range(len(rel_top)))
    idcg = sum(1.0/np.log2(i+2) for i in range(min(int(n_relevantes), k)))
    return dcg/idcg if idcg > 0 else 0.0

def seleccionar_prueba(test, n=None, semilla=None):
    """Calificaciones ocultas sobre las que se calculan RMSE y MAE. n = 0 (valor por defecto de N_PARES_PRUEBA) usa TODAS;
    n > 0 usa una muestra aleatoria de n con semilla fija (solo para pruebas rápidas)."""
    n = N_PARES_PRUEBA if n is None else n
    semilla = SEMILLA if semilla is None else semilla
    if not n or n >= len(test):
        return test.copy()
    return test.sample(n=n, random_state=semilla)

def _mejores(p, k, rng):
    """Top-k por puntaje; los empates (p. ej. películas de una misma neurona) se rompen AL AZAR."""
    return np.lexsort((rng.rand(p.size), -p))[:k]

def evaluar_ranking(modelo, train, test, rng, modo: str = 'muestra', n_usr_eval: int = N_USUARIOS_EVAL,
                    top_k: int = TOP_K, extra=None, usuarios=None, registro=None):
    """
    Métricas de ranking por usuario con 4 definiciones de candidatas (ver MODOS_EVAL):
    HitRate@k, Precision@k, Recall@k, NDCG@k, más cobertura (fracción del catálogo recomendada),
    novedad (media de -log2 de la popularidad de lo recomendado) y diversidad de zonas del mapa.
    Relevante = calificación oculta >= 4. extra: {nombre: f(u, candidatas) -> puntajes} para otros modelos
    sobre EXACTAMENTE las mismas candidatas. usuarios: lista fija de usuarios (mismos en todos los modos).
    En 'operativo' y 'catalogo' Recall@k usa como denominador TODAS las relevantes ocultas del usuario.
    registro: dict opcional; si se pasa, se llena con el resultado POR USUARIO de cada método
    (registro[método] = {'HitRate', 'Precision', 'Recall', 'NDCG'}: listas alineadas con los usuarios devueltos),
    para comparaciones pareadas entre modelos evaluados sobre los mismos usuarios.
    """
    if modo not in MODOS_EVAL:
        raise ValueError(f'modo desconocido: {modo}')
    extra = extra or {}
    M = modelo['n_peliculas']
    pool = np.asarray(modelo['candidatas'])
    constructor = modelo.get('constructor') or (lambda u_idx, m_idx: construir_caracteristicas(
        modelo['perfil'], modelo['clases'], modelo['media'], u_idx, m_idx, modelo['neurona_pel'], modelo['k']))
    g_train = {u: g['m'].to_numpy() for u, g in train.groupby('u')}
    g_test = {u: g for u, g in test.groupby('u')}
    if usuarios is None:
        elegibles = [u for u, g in g_test.items() if (g['rating'] >= 4).any()]
        sel = rng.choice(elegibles, size=min(n_usr_eval, len(elegibles)), replace=False)
    else:
        sel = np.asarray(usuarios)
    n_usr_train = max(int(modelo.get('n_usr_train') or train['u'].nunique()), 1)   # usuarios con los que se midió la popularidad
    conteo = modelo['conteo_pel']
    nombres = ['Perceptrón (CineMap)', 'Más votadas', 'Azar'] + (['Mejor media suavizada'] if 'media_pel' in modelo else []) + list(extra)
    acum = {n: {'hit': 0, 'prec': 0.0, 'rec': 0.0, 'ndcg': 0.0, 'nov': 0.0, 'div': 0.0, 'items': set()} for n in nombres}
    ancho_max = np.hypot(ANCHO_MAPA-1, ALTO_MAPA-1)
    xy = np.column_stack([modelo['neurona_pel'] % ANCHO_MAPA, modelo['neurona_pel'] // ANCHO_MAPA]).astype(float)
    for u in sel:
        g = g_test[u]
        hid = g['m'].to_numpy(); rel_hid = g['rating'].to_numpy() >= 4
        n_rel = int(rel_hid.sum())
        if modo in ('muestra', 'muestra_dificil'):
            vistas = set(g_train[u]) | set(hid)
            negativas = []
            if modo == 'muestra':
                while len(negativas) < N_NEGATIVOS:
                    for c in rng.randint(0, M, 300):
                        if c not in vistas and c not in negativas:
                            negativas.append(c)
                        if len(negativas) == N_NEGATIVOS:
                            break
            else:
                libres = pool[~np.isin(pool, list(vistas))]
                negativas = list(rng.choice(libres, size=min(N_NEGATIVOS, libres.size), replace=False))
            cand = np.concatenate([hid, np.array(negativas, dtype=int)])
            relev = np.concatenate([rel_hid, np.zeros(len(negativas), dtype=bool)])
        elif modo == 'operativo':
            cand = pool[~np.isin(pool, g_train[u])]
            relev = np.isin(cand, hid[rel_hid])
        else:
            cand = np.setdiff1d(np.arange(M), g_train[u], assume_unique=False)
            relev = np.isin(cand, hid[rel_hid])
        X = constructor(np.full(cand.size, u), cand)
        puntajes = {'Perceptrón (CineMap)': predecir_calificacion(X, modelo['w_h'], modelo['w_o']),
                    'Más votadas': conteo[cand].astype(float),
                    'Azar': rng.rand(cand.size)}
        if 'media_pel' in modelo:
            puntajes['Mejor media suavizada'] = modelo['media_pel'][cand]
        for nombre_extra, f_extra in extra.items():
            puntajes[nombre_extra] = np.asarray(f_extra(u, cand), dtype=float)
        for met, p in puntajes.items():
            top = _mejores(p, top_k, rng)
            a = acum[met]; r_top = relev[top]
            a['hit'] += int(r_top.any()); a['prec'] += r_top.sum()/top_k
            a['rec'] += r_top.sum()/max(n_rel, 1); a['ndcg'] += _ndcg(r_top, n_rel, top_k)
            if registro is not None:
                rg = registro.setdefault(met, {'HitRate': [], 'Precision': [], 'Recall': [], 'NDCG': []})
                rg['HitRate'].append(int(r_top.any())); rg['Precision'].append(r_top.sum()/top_k)
                rg['Recall'].append(r_top.sum()/max(n_rel, 1)); rg['NDCG'].append(_ndcg(r_top, n_rel, top_k))
            items = cand[top]
            a['items'].update(items.tolist())
            a['nov'] += float(np.mean(-np.log2((conteo[items]+1)/n_usr_train)))
            if len(items) > 1:
                d = _dist(xy[items], xy[items]); a['div'] += float(d[np.triu_indices(len(items), 1)].mean()/ancho_max)
    n = len(sel)
    res = {met: {f'HitRate@{top_k}': a['hit']/n, f'Precision@{top_k}': a['prec']/n, f'Recall@{top_k}': a['rec']/n,
                 f'NDCG@{top_k}': a['ndcg']/n, 'Cobertura': len(a['items'])/M, 'Novedad': a['nov']/n,
                 'Diversidad_zonas': a['div']/n} for met, a in acum.items()}
    return res, sel

def evaluar_topk(modelo, train, test, rng, n_usr_eval: int = N_USUARIOS_EVAL, top_k: int = TOP_K, extra=None):
    """Compatibilidad: evaluación con el protocolo original ('muestra'): ocultas + N_NEGATIVOS no vistas al azar."""
    return evaluar_ranking(modelo, train, test, rng, 'muestra', n_usr_eval, top_k, extra)

def evaluar_todos_los_modos(modelo, train, test, semilla: int = SEMILLA, n_usr_eval: int = N_USUARIOS_EVAL,
                            top_k: int = TOP_K, extra=None):
    """Evalúa a los MISMOS usuarios con los 4 modos. Regresa ({modo: DataFrame}, usuarios)."""
    tablas, sel = {}, None
    for j, modo in enumerate(MODOS_EVAL):
        rng = np.random.RandomState(semilla + j)
        if sel is None:
            res, sel = evaluar_ranking(modelo, train, test, rng, modo, n_usr_eval, top_k, extra)
        else:
            res, _ = evaluar_ranking(modelo, train, test, rng, modo, n_usr_eval, top_k, extra, usuarios=sel)
        tablas[modo] = pd.DataFrame(res).T
    return tablas, sel

def figura_historial(historial, archivo):
    """Error de entrenamiento y validación EN ESTRELLAS (MAE y RMSE) por época."""
    h = pd.DataFrame(historial)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, met in zip(ax, ['RMSE', 'MAE']):
        a.plot(h['epoca'], h[f'{met}_entrenamiento_estrellas'], label='entrenamiento (en línea)')
        if f'{met}_validacion_estrellas' in h:
            a.plot(h['epoca'], h[f'{met}_validacion_estrellas'], label='validación')
        a.set_xlabel('Época'); a.set_ylabel(f'{met} (estrellas)'); a.grid(True); a.legend()
    plt.tight_layout(); plt.savefig(archivo, dpi=150, bbox_inches='tight')
    _mostrar()

def recomendar_usuario_nuevo(calif_nuevo: dict, modelo, peliculas, top: int = TOP_K, rng=None):
    """
    Paso 5: recomienda a un usuario nuevo. calif_nuevo = {movieId: estrellas}.
    Calcula su perfil en el mapa, lo asigna a un segmento (K-medias), completa las zonas
    sin datos con su segmento y estima con el perceptrón las calificaciones.
    Las películas de una misma neurona tienen la misma estimación (empate): igual que en la evaluación, los empates
    se rompen AL AZAR (con _mejores). rng fija la semilla; por omisión RandomState(SEMILLA), así la misma entrada
    da siempre la misma lista. No usa popularidad para desempatar (eso sería una modificación del método).
    """
    ids_pel = modelo['ids_pel']
    ids = np.array([i for i in calif_nuevo if i in set(ids_pel)])
    m_vistas = np.searchsorted(ids_pel, ids)
    r = np.array([calif_nuevo[i] for i in ids], dtype=float)
    perfil, conteo, media = perfil_usuarios(np.zeros(ids.size, dtype=int), m_vistas, r, 1,
                                            modelo['neurona_pel'], modelo['n_neuronas'])
    perfil = np.clip(perfil/2.0, -1, 1)
    clases, _ = clase(modelo['centros'], pd.DataFrame(perfil))
    perfil_c = completar_perfil(perfil, conteo, modelo['centros'], clases)
    cand = modelo['candidatas']
    cand = cand[~np.isin(cand, m_vistas)]
    X = construir_caracteristicas(perfil_c, clases, media, np.zeros(cand.size, dtype=int), cand,
                                  modelo['neurona_pel'], modelo['k'])
    est = predecir_calificacion(X, modelo['w_h'], modelo['w_o'])
    orden = _mejores(est, top, rng if rng is not None else np.random.RandomState(SEMILLA))
    tabla = pd.DataFrame({'movieId': ids_pel[cand[orden]],
                          'titulo': peliculas.loc[ids_pel[cand[orden]], 'title'].to_numpy(),
                          'calificacion_estimada': np.round(est[orden], 2)})
    return int(clases[0]), tabla

# =============================================================================
# GRÁFICAS
# =============================================================================
def graficar_mapa_peliculas(neurona_pel, generos_pel, archivo):
    """Mapa de Kohonen coloreado por el género más sobrerrepresentado en cada neurona."""
    n_neu = ANCHO_MAPA*ALTO_MAPA
    top = generos_pel.sum().sort_values(ascending=False).index[:8].to_list()
    n_top = len(top)
    g = generos_pel[top].to_numpy(dtype=float)
    frec_global = g.mean(axis=0)
    mapa = np.full(n_neu, -1)
    for n in range(n_neu):
        en = neurona_pel == n
        if en.sum() > 0:
            mapa[n] = np.argmax(g[en].mean(axis=0)/frec_global)
    colores = list(plt.cm.tab10.colors[:n_top]) + [(0.8, 0.8, 0.8)]
    mapa_plot = np.where(mapa < 0, n_top, mapa).reshape(ALTO_MAPA, ANCHO_MAPA)
    plt.figure(figsize=(7, 6))
    plt.imshow(mapa_plot, cmap=ListedColormap(colores), vmin=0, vmax=n_top)
    plt.legend(handles=[Patch(color=colores[j], label=top[j]) for j in range(n_top)],
               loc='center left', bbox_to_anchor=(1, 0.5))
    plt.title('Mapa de películas (Kohonen): género dominante por neurona')
    plt.savefig(archivo, dpi=150, bbox_inches='tight')
    _mostrar()

def graficar_perfil_usuario(perfil_u, conteo_u, archivo, titulo):
    mapa = np.ma.masked_where(conteo_u == 0, perfil_u).reshape(ALTO_MAPA, ANCHO_MAPA)
    plt.figure(figsize=(6, 5))
    plt.imshow(mapa, cmap='jet')
    plt.colorbar(label='Menos gusto  <-  calificación centrada  ->  Más gusto')
    plt.title(titulo)
    plt.savefig(archivo, dpi=150, bbox_inches='tight')
    _mostrar()

def graficar_segmentos(ks, sses, clases, k, archivo):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ks, sses, 'o-')
    ax[0].set_xlabel('k'); ax[0].set_ylabel('Suma de errores cuadráticos')
    ax[0].set_title('Criterio del codo'); ax[0].grid(True)
    ax[1].bar(np.arange(1, k+1), np.bincount(clases, minlength=k+1)[1:])
    ax[1].set_xlabel('Segmento'); ax[1].set_ylabel('Usuarios')
    ax[1].set_title(f'Tamaño de los {k} segmentos de gusto')
    plt.savefig(archivo, dpi=150, bbox_inches='tight')
    _mostrar()

# =============================================================================
# PASOS 2-4 COMO FUNCIONES REUTILIZABLES (las usan ejecutar() y los experimentos)
# =============================================================================
def construir_perfiles(train, n_usr, neurona_pel, n_neuronas):
    """Paso 2: perfil centrado (escala aprox. [-1, 1]), conteo por neurona y promedio del usuario."""
    perfil, conteo, media = perfil_usuarios(train['u'], train['m'], train['rating'], n_usr, neurona_pel, n_neuronas)
    return np.clip(perfil/2.0, -1, 1), conteo, media

def segmentar(perfil, conteo, k: int = K_SEGMENTOS, semilla: int = 42):
    """Paso 3: K-medias sobre los perfiles. Regresa (centros, clases 1..k, perfil completado con su segmento)."""
    df_perfil = pd.DataFrame(perfil, columns=[f'z{j}' for j in range(perfil.shape[1])])
    centros, clases, _ = kmedias(df_perfil, k, semilla=semilla)
    return centros, clases, completar_perfil(perfil, conteo, centros, clases)

def entrenar_red(train, n_usr, neurona_pel, n_neuronas, perfil_c, clases, media, centros, rng,
                 columnas=None, archivo_graf=None, sin_fuga=None):
    """
    Paso 4: arma los pares de entrenamiento, entrena el perceptrón (paro temprano por validación) y mide
    RMSE/MAE en estrellas. sin_fuga=True usa perfiles leave-one-out (la calificación que se predice no
    entra a su propia entrada). columnas: subconjunto de entradas (para las ablaciones; debe incluir 'sesgo').
    """
    sin_fuga = _cfg.PERFIL_SIN_FUGA if sin_fuga is None else sin_fuga
    k = centros.shape[0]
    idx = rng.choice(len(train), size=min(N_MUESTRAS_PMC, len(train)), replace=False)
    m_ent = train.iloc[idx]
    if sin_fuga:
        pf, cf, mf = caracteristicas_sin_fuga(train, m_ent, n_usr, neurona_pel, n_neuronas, centros)
        X = construir_caracteristicas_filas(pf, cf, mf, m_ent['m'].to_numpy(), neurona_pel, k)
    else:
        X = construir_caracteristicas(perfil_c, clases, media, m_ent['u'].to_numpy(), m_ent['m'].to_numpy(),
                                      neurona_pel, k)
    if columnas is not None:
        X = X[list(columnas)]
    X['y'] = np.round((m_ent['rating'].to_numpy() - 0.5)/4.5, 6)   # estrellas 0.5-5 -> (0,1)
    d_X, s_D, d_X_val, s_D_val = test_train(X, 'y', (0.7, 0.3))
    print('Datos entrenamiento'); print(d_X.shape)
    historial = []
    t0 = time.time()
    e, i, w_o, w_h, _, _, L = perceptron_mc(d_X, s_D, ALFA_PMC, NEURONAS_OCULTAS, 1, E_PMC, MAX_EPOCAS_PMC, True, False,
                                            archivo_graf, val=(d_X_val.to_numpy(), s_D_val.to_numpy()),
                                            historial=historial, paciencia=_cfg.PACIENCIA_PMC)
    tiempo = time.time()-t0
    est_ent, est_val = 0.5 + 4.5*s_D.to_numpy(), 0.5 + 4.5*s_D_val.to_numpy()
    p_ent, p_val = predecir_calificacion(d_X, w_h, w_o), predecir_calificacion(d_X_val, w_h, w_o)
    return {'w_h': w_h, 'w_o': w_o, 'error': float(e), 'ciclos': int(i), 'L': int(L), 'columnas': list(d_X.columns),
            'rmse_ent': rmse(est_ent, p_ent), 'rmse_val': rmse(est_val, p_val), 'mae_val': mae(est_val, p_val),
            'historial': historial, 'tiempo': tiempo, 'n_entrenamiento': int(d_X.shape[0]), 'n_validacion': int(d_X_val.shape[0])}

def estadisticas_peliculas(train, n_pel, k_bayes: float = K_BAYES):
    """
    Conteo n_i, media simple y media SUAVIZADA (bayesiana) por película:
        media_suavizada_i = (suma de calificaciones de i + K*mu) / (n_i + K)
    con mu = media global de entrenamiento y K = K_BAYES (20). Con pocas calificaciones se acerca a mu; con muchas, a la media simple.
    K_BAYES es un parámetro distinto de MIN_VOTOS_REC (votos mínimos para ser candidata), aunque hoy valgan lo mismo.
    """
    cnt = np.bincount(train['m'], minlength=n_pel)
    suma = np.bincount(train['m'], weights=train['rating'], minlength=n_pel)
    mu = float(train['rating'].mean())
    media_simple = np.where(cnt > 0, suma/np.maximum(cnt, 1), mu)
    media_bayes = (suma + k_bayes*mu)/(cnt + k_bayes)
    return cnt, media_simple, media_bayes

def armar_modelo(perfil_c, clases, media, neurona_pel, centros, red, cnt_pel, media_bayes, ids_pel, n_neuronas):
    """Diccionario con todo lo necesario para estimar y recomendar (lo usan la evaluación y la demo)."""
    orden = np.argsort(-cnt_pel)[:2000]
    return {'perfil': perfil_c, 'clases': clases, 'media': media, 'neurona_pel': neurona_pel,
            'k': centros.shape[0], 'w_h': red['w_h'], 'w_o': red['w_o'], 'conteo_pel': cnt_pel,
            'media_pel': media_bayes, 'n_peliculas': cnt_pel.size, 'ids_pel': ids_pel, 'centros': centros,
            'n_neuronas': n_neuronas, 'candidatas': orden[cnt_pel[orden] >= MIN_VOTOS_REC]}

# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================
def ejecutar(rapido: bool = False):
    """
    Corre todo el pipeline (Pasos 1-5 + validación). Regresa un diccionario con modelo, datos y métricas.
    rapido=True (lo usa la demo): omite la selección de k (silhouette, Davies-Bouldin, estabilidad) y evalúa
    el Top-5 solo con el protocolo original; el modelo entrenado es el mismo.
    """
    t0 = time.time()
    tiempos = {}
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    np.random.seed(SEMILLA)
    rng = np.random.RandomState(SEMILLA)
    print(f'Corte de prueba: {_cfg.SPLIT} | perfil de entrenamiento sin fuga: {_cfg.PERFIL_SIN_FUGA} | semilla: {SEMILLA}')

    # ---------------- Datos ----------------
    descargar_datos()
    tiempos['datos'] = time.time()-t0
    df_genoma, peliculas, calif = cargar_datos()
    n_pel, n_usr = df_genoma.shape[0], calif['u'].nunique()
    ids_pel = df_genoma.index.to_numpy()
    print('===== DATOS =====')
    print(f'Películas con genoma: {n_pel} | rasgos: {df_genoma.shape[1]} | usuarios: {n_usr} | calificaciones: {len(calif)}')

    train, test = ocultar_calificaciones(calif)
    print(f'Calificaciones entrenamiento: {len(train)} | ocultas (prueba): {len(test)}')

    # ---------------- Paso 1: Kohonen ----------------
    print('===== PASO 1: MAPA DE PELÍCULAS (KOHONEN) =====')
    t_som = time.time()
    c_kohonen, epocas_som = entrenar_som(df_genoma)
    tiempos['som'] = time.time()-t_som
    neurona_pel, _ = clase(c_kohonen, df_genoma)
    neurona_pel = neurona_pel - 1
    n_neuronas = ANCHO_MAPA*ALTO_MAPA
    print(f'Neuronas con películas: {np.unique(neurona_pel).size}/{n_neuronas} | épocas: {epocas_som} | '
          f'último cambio: {INFO_SOM.get("cambio", float("nan")):.4g} (tolerancia {SOM_TOL}) | '
          f'{"convergió por tolerancia" if INFO_SOM.get("convergio") else "se detuvo por el tope de épocas"}')

    cal_som = calidad_som(df_genoma, c_kohonen)
    print('Calidad del mapa: error de cuantización {error_cuantizacion:.3f} ({error_cuantizacion_rel:.1%} de la distancia al centro global) | '
          'error topográfico {error_topografico:.3f} (con las neuronas en posiciones al azar: {error_topografico_azar:.3f})'.format(**cal_som))
    pd.DataFrame([cal_som]).to_csv(f'{CARPETA_SALIDA}/calidad_som.csv', index=False)
    generos = peliculas.loc[ids_pel, 'genres'].str.get_dummies('|')
    generos = generos.drop(columns=[c for c in ['(no genres listed)'] if c in generos.columns])
    graficar_mapa_peliculas(neurona_pel, generos, f'{CARPETA_SALIDA}/mapa_peliculas.png')

    # ---------------- Paso 2: perfil del usuario ----------------
    print('===== PASO 2: PERFIL DEL USUARIO =====')
    perfil, conteo, media = construir_perfiles(train, n_usr, neurona_pel, n_neuronas)
    u_graf = int(np.argmax(conteo.sum(axis=1)))
    graficar_perfil_usuario(perfil[u_graf], conteo[u_graf], f'{CARPETA_SALIDA}/perfil_usuario.png',
                            f'Perfil del usuario {u_graf} sobre el mapa')

    # ---------------- Paso 3: K-medias ----------------
    print('===== PASO 3: SEGMENTOS DE GUSTO (K-MEDIAS) =====')
    t_km = time.time()
    df_perfil = pd.DataFrame(perfil, columns=[f'z{j}' for j in range(n_neuronas)])
    sel_k = None
    if not rapido:
        sel_k = evaluar_k(df_perfil, LISTA_K)
        print(sel_k.round(4).to_string(index=False))
        sel_k.to_csv(f'{CARPETA_SALIDA}/seleccion_k.csv', index=False)
        graficar_seleccion_k(sel_k, K_SEGMENTOS, f'{CARPETA_SALIDA}/seleccion_k.png')
    centros, clases, perfil_c = segmentar(perfil, conteo)
    print(f'Segmentos elegidos k={K_SEGMENTOS}, usuarios por segmento:', np.bincount(clases)[1:])
    tiempos['kmedias'] = time.time()-t_km
    if sel_k is not None:
        graficar_segmentos(sel_k['k'].tolist(), sel_k['SSE'].tolist(), clases, K_SEGMENTOS, f'{CARPETA_SALIDA}/segmentos.png')

    # ---------------- Paso 4: Perceptrón multicapa ----------------
    print('===== PASO 4: PERCEPTRÓN MULTICAPA =====')
    red = entrenar_red(train, n_usr, neurona_pel, n_neuronas, perfil_c, clases, media, centros, rng,
                       archivo_graf=f'{CARPETA_SALIDA}/error_pmc.png')
    tiempos['perceptron'] = red['tiempo']
    pd.DataFrame(red['historial']).to_csv(f'{CARPETA_SALIDA}/historial_pmc.csv', index=False)
    figura_historial(red['historial'], f'{CARPETA_SALIDA}/error_pmc_estrellas.png')
    print('+++++ RESULTADOS +++++')
    print(f'Medida de error del entrenamiento (norma L1 de los deltas, escala de la salida 0-1; NO es MAE/RMSE): '
          f'{red["error"]:.4g} tras {red["ciclos"]} ciclos')
    print(f'numero de neuronas: {red["L"]}')
    print(f'RMSE entrenamiento: {red["rmse_ent"]:.4f} | RMSE validación (30% de la muestra): {red["rmse_val"]:.4f} | '
          f'MAE validación: {red["mae_val"]:.4f} (estrellas)')

    # ---------------- Validación con calificaciones ocultas ----------------
    print('===== VALIDACIÓN (20% OCULTO POR USUARIO) =====')
    prueba = seleccionar_prueba(test)
    print(f'Calificaciones ocultas totales: {len(test)} | usadas para RMSE/MAE: {len(prueba)}' + (' (todas)' if len(prueba) == len(test) else ' (muestra aleatoria con semilla fija)'))
    X_prueba = construir_caracteristicas(perfil_c, clases, media, prueba['u'].to_numpy(), prueba['m'].to_numpy(),
                                         neurona_pel, K_SEGMENTOS)
    real = prueba['rating'].to_numpy()
    pred = predecir_calificacion(X_prueba, red['w_h'], red['w_o'])
    cnt_pel, media_pel, media_bayes = estadisticas_peliculas(train, n_pel)
    valores = np.unique(train['rating'])
    azar = rng.choice(valores, size=real.size)
    u_p, m_p = prueba['u'].to_numpy(), prueba['m'].to_numpy()
    resultados = pd.DataFrame({
        'Método': ['Perceptrón (CineMap)', 'Media de la película', 'Media del usuario', 'Azar'],
        'RMSE': [rmse(real, pred), rmse(real, media_pel[m_p]), rmse(real, media[u_p]), rmse(real, azar)],
        'MAE': [mae(real, pred), mae(real, media_pel[m_p]), mae(real, media[u_p]), mae(real, azar)]})
    print(resultados.to_string(index=False))
    print('Ejemplo (real, estimada):')
    decimales(np.column_stack((real[:8], pred[:8])))

    modelo = armar_modelo(perfil_c, clases, media, neurona_pel, centros, red, cnt_pel, media_bayes, ids_pel, n_neuronas)
    modelo['n_usr_train'] = int(n_usr)
    if rapido:
        r_, usuarios_eval = evaluar_ranking(modelo, train, test, np.random.RandomState(SEMILLA), 'muestra')
        tablas_topk = {'muestra': pd.DataFrame(r_).T}
    else:
        tablas_topk, usuarios_eval = evaluar_todos_los_modos(modelo, train, test)
    for modo, tabla in tablas_topk.items():
        print(f'--- Top-{TOP_K}, modo "{modo}": {MODOS_EVAL[modo]}')
        print(tabla.round(4).to_string())
        tabla.to_csv(f'{CARPETA_SALIDA}/resultados_topk_{modo}.csv')
    tabla_topk = tablas_topk['muestra']

    resultados.to_csv(f'{CARPETA_SALIDA}/resultados_rmse.csv', index=False)
    tabla_topk.to_csv(f'{CARPETA_SALIDA}/resultados_topk.csv')
    pd.DataFrame(red['w_o'].T, columns=['Pesos calificación']).to_csv(f'{CARPETA_SALIDA}/pesos_wo.csv')
    pd.DataFrame(red['w_h'], columns=red['columnas']).to_csv(f'{CARPETA_SALIDA}/pesos_wh.csv')
    import json
    with open(f'{CARPETA_SALIDA}/configuracion_ejecucion.json', 'w', encoding='utf8') as f:
        json.dump({'semilla': SEMILLA, 'corte': _cfg.SPLIT, 'perfil_sin_fuga': _cfg.PERFIL_SIN_FUGA,
                   'usuarios': int(n_usr), 'peliculas': int(n_pel), 'entrenamiento': int(len(train)),
                   'prueba': int(len(test)), 'n_prueba_rmse': int(len(prueba)), 'epocas_som': int(epocas_som), 'som_convergio_por_tolerancia': bool(INFO_SOM.get('convergio')),
                   'som_ultimo_cambio': float(INFO_SOM.get('cambio', float('nan'))), 'calidad_som': cal_som, 'k_segmentos': K_SEGMENTOS,
                   'n_usuarios_silhouette': N_SILHOUETTE, 'k_bayes': K_BAYES, 'min_votos_rec': MIN_VOTOS_REC,
                   'muestras_pmc': N_MUESTRAS_PMC, 'neuronas_ocultas': NEURONAS_OCULTAS, 'alfa': ALFA_PMC,
                   'paciencia': _cfg.PACIENCIA_PMC, 'epocas_pmc_ejecutadas': len(red['historial']),
                   'usuarios_evaluados_topk': int(len(usuarios_eval)), 'n_negativos': N_NEGATIVOS, 'top_k': TOP_K,
                   'rmse_validacion_muestra': red['rmse_val'], 'mae_validacion_muestra': red['mae_val']},
                  f, indent=2, ensure_ascii=False)

    # ---------------- Paso 5: demostración con un usuario nuevo ----------------
    print('===== PASO 5: RECOMENDACIÓN PARA UN USUARIO NUEVO =====')
    u_demo = int(usuarios_eval[0])
    primeras = train[train['u'] == u_demo].head(20)
    calif_nuevo = {int(ids_pel[m]): float(r) for m, r in zip(primeras['m'], primeras['rating'])}
    print('Calificaciones conocidas del usuario nuevo:')
    print(pd.DataFrame({'titulo': peliculas.loc[list(calif_nuevo.keys()), 'title'].to_numpy(),
                        'estrellas': list(calif_nuevo.values())}).to_string(index=False))
    segmento, recomendaciones = recomendar_usuario_nuevo(calif_nuevo, modelo, peliculas)
    print(f'Segmento de gusto asignado: {segmento}')
    print(recomendaciones.to_string(index=False))
    recomendaciones.to_csv(f'{CARPETA_SALIDA}/recomendacion_ejemplo.csv', index=False)

    tiempos['total'] = time.time()-t0
    print(f'Tiempo total: {tiempos["total"]/60:.1f} min')
    return {'calidad_som': cal_som, 'modelo': modelo, 'train': train, 'test': test, 'prueba': prueba, 'peliculas': peliculas,
            'df_genoma': df_genoma, 'generos': generos, 'resultados_rmse': resultados, 'tabla_topk': tabla_topk,
            'tablas_topk': tablas_topk, 'usuarios_eval': usuarios_eval, 'rng': rng, 'tiempos': tiempos,
            'n_usr': n_usr, 'red': red, 'seleccion_k': sel_k}


if __name__ == '__main__':
    ejecutar()

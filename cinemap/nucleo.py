# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 2026

@author: Mario Sánchez

PROYECTO FINAL IDI 2 - CineMap
Recomendador de películas con redes neuronales clásicas sobre MovieLens 25M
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
  Hit Rate@5, comparadas contra azar y "lo más popular".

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
                     N_USUARIOS_EVAL, N_NEGATIVOS, TOP_K, MIN_VOTOS_REC)

def _mostrar():
    """Muestra la figura solo si se pidió (MOSTRAR_GRAFICAS) y siempre la cierra."""
    if _cfg.MOSTRAR_GRAFICAS:
        _mostrar()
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
def perceptron_mc(datos_X, salidas_D, alfa: float = 1, neuronas_L: int = 0, a: float = 1, E: float = 1e-1,
                  max_epocas: int = 30000, normalizar: bool = False, estricto: bool = True,
                  archivo_graf=None, semilla: int = 42):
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
    deltas
    i, epoc = 1, 1
    lim_it = Q*max_epocas
    error = np.inf
    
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
                if epoc % 5 == 0:
                    print(f'Época {epoc}: error = {error:.4g}')
                if error < E:
                    graficar(epocs, errs, archivo_graf)
                    return error, i, w_o, w_h, salidas, deltas, L
                
                epoc += 1
                deltas.clear()
                salidas.clear()
            
            w_o += delta_w_o.astype('float')
            w_h += delta_w_h.astype('float')
            i += 1
            
    graficar(epocs, errs, archivo_graf)
    if estricto:
        raise ValueError(f"No se alcanzó la exactitud después de {lim_it} ciclos de carrusel. El error es: {error:.4g}")
    print(f"Aviso: no se alcanzó E={E} en {max_epocas} épocas. Error final: {error:.4g}")
    return error, i, w_o, w_h, salidas, deltas, L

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

    calif = pd.read_csv(f'{ruta}/ratings.csv', usecols=['userId', 'movieId', 'rating'],
                        dtype={'userId': 'int32', 'movieId': 'int32', 'rating': 'float32'})
    calif = calif[calif['movieId'].isin(ids_pel)]
    cuenta = calif['userId'].value_counts()
    elegibles = cuenta[cuenta >= min_calif].index.to_numpy()
    rng = np.random.RandomState(SEMILLA)
    elegidos = rng.choice(np.sort(elegibles), size=min(n_usuarios, elegibles.size), replace=False)
    calif = calif[calif['userId'].isin(elegidos)].copy()
    calif['u'] = pd.factorize(calif['userId'])[0]
    calif['m'] = np.searchsorted(ids_pel, calif['movieId'].to_numpy())
    calif = calif[['u', 'm', 'rating']].reset_index(drop=True)
    return df_genoma, peliculas, calif

def ocultar_calificaciones(calif, proporcion: float = PROP_OCULTAS):
    """Oculta 'proporcion' de las calificaciones de CADA usuario (conjunto de prueba)."""
    rng = np.random.RandomState(SEMILLA)
    aleatorio = pd.Series(rng.rand(len(calif)), index=calif.index)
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
    cambio = np.max(np.linalg.norm((c_kohonen - ctrs_ini), 1))
    print(f'Kohonen época {epoca}: cambio = {cambio:.4g}')
    while cambio > tol and epoca < max_epocas:
        epoca += 1
        sigma = max(0.5, sigma_ini*0.75**(epoca-1))
        ctrs_ini = c_kohonen
        df_ep = df_peliculas.sample(frac=1, random_state=epoca + semilla - 42)
        c_kohonen, _ = centroides(df_ep, k, ctrs_ini, epoca, 1, rejilla, sigma, alfa_ini)
        cambio = np.max(np.linalg.norm((c_kohonen - ctrs_ini), 1))
        print(f'Kohonen época {epoca}: cambio = {cambio:.4g}  (sigma={sigma:.2f})')
    return c_kohonen, epoca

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

def construir_caracteristicas(perfil, clases, media, u_idx, m_idx, neurona_pel, n_clases):
    """
    Entradas del perceptrón para pares (usuario, película):
    perfil del usuario + posición de la película en el mapa (x, y) + afinidad del usuario
    con esa zona + segmento (one-hot) + promedio del usuario + sesgo.
    """
    u_idx = np.asarray(u_idx); m_idx = np.asarray(m_idx)
    neu = neurona_pel[m_idx]
    pos_x = (neu % ANCHO_MAPA)/(ANCHO_MAPA-1)
    pos_y = (neu // ANCHO_MAPA)/(ALTO_MAPA-1)
    afinidad = perfil[u_idx, neu]
    seg = np.eye(n_clases)[clases[u_idx]-1]
    media_n = (media[u_idx] - 0.5)/4.5
    X = np.hstack([perfil[u_idx], pos_x[:, None], pos_y[:, None], afinidad[:, None],
                   seg, media_n[:, None], np.ones((u_idx.size, 1))])
    nombres = ([f'perfil{j}' for j in range(perfil.shape[1])] + ['pos_x', 'pos_y', 'afinidad']
               + [f'seg{j+1}' for j in range(n_clases)] + ['media_usuario', 'sesgo'])
    return pd.DataFrame(X, columns=nombres)

def predecir_calificacion(X, w_h, w_o):
    """Salida de la red (0-1) convertida a estrellas (0.5-5)."""
    y = np.array(pmc_prueba(X, w_h, w_o)).flatten()
    return 0.5 + 4.5*y

def rmse(real, pred):
    return float(np.sqrt(np.mean((np.asarray(real, dtype=float) - np.asarray(pred, dtype=float))**2)))

def evaluar_topk(modelo, train, test, rng, n_usr_eval: int = N_USUARIOS_EVAL, top_k: int = TOP_K,
                 extra=None):
    """Hit Rate@k y Precisión@k. Candidatas = ocultas del usuario + N_NEGATIVOS no vistas al azar.
    extra: diccionario opcional {nombre: f(u, candidatas) -> puntajes} para evaluar otros modelos
    (por ejemplo los de la comparación con la industria) sobre EXACTAMENTE las mismas candidatas."""
    extra = extra or {}
    M = modelo['n_peliculas']
    g_train = {u: g['m'].to_numpy() for u, g in train.groupby('u')}
    g_test = {u: g for u, g in test.groupby('u')}
    elegibles = [u for u, g in g_test.items() if (g['rating'] >= 4).any()]
    sel = rng.choice(elegibles, size=min(n_usr_eval, len(elegibles)), replace=False)
    res = {met: {'hit': 0, 'prec': 0.0} for met in ['Perceptrón (CineMap)', 'Lo más popular', 'Azar', *extra]}
    for u in sel:
        g = g_test[u]
        vistas = set(g_train[u]) | set(g['m'])
        negativas = []
        while len(negativas) < N_NEGATIVOS:
            for c in rng.randint(0, M, 300):
                if c not in vistas and c not in negativas:
                    negativas.append(c)
                if len(negativas) == N_NEGATIVOS:
                    break
        cand = np.concatenate([g['m'].to_numpy(), np.array(negativas)])
        relev = np.concatenate([(g['rating'].to_numpy() >= 4), np.zeros(N_NEGATIVOS, dtype=bool)])
        X = construir_caracteristicas(modelo['perfil'], modelo['clases'], modelo['media'],
                                      np.full(cand.size, u), cand, modelo['neurona_pel'], modelo['k'])
        puntajes = {'Perceptrón (CineMap)': predecir_calificacion(X, modelo['w_h'], modelo['w_o']),
                    'Lo más popular': modelo['conteo_pel'][cand].astype(float),
                    'Azar': rng.rand(cand.size)}
        for nombre_extra, f_extra in extra.items():
            puntajes[nombre_extra] = np.asarray(f_extra(u, cand), dtype=float)
        for met, p in puntajes.items():
            mejores = np.argsort(-p)[:top_k]
            res[met]['hit'] += int(relev[mejores].any())
            res[met]['prec'] += relev[mejores].sum()/top_k
    n = len(sel)
    return {met: {'HitRate@%d' % top_k: v['hit']/n, 'Precision@%d' % top_k: v['prec']/n} for met, v in res.items()}, sel

def recomendar_usuario_nuevo(calif_nuevo: dict, modelo, peliculas, top: int = TOP_K):
    """
    Paso 5: recomienda a un usuario nuevo. calif_nuevo = {movieId: estrellas}.
    Calcula su perfil en el mapa, lo asigna a un segmento (K-medias), completa las zonas
    sin datos con su segmento y estima con el perceptrón las calificaciones.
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
    orden = np.argsort(-est)[:top]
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
# PROGRAMA PRINCIPAL
# =============================================================================
# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================
def ejecutar():
    """Corre todo el pipeline (Pasos 1-5 + validación). Regresa un diccionario con modelo, datos y métricas."""
    t0 = time.time()
    tiempos = {}
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    np.random.seed(SEMILLA)
    rng = np.random.RandomState(SEMILLA)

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
    print(f'Neuronas con películas: {np.unique(neurona_pel).size}/{n_neuronas} | épocas: {epocas_som}')

    generos = peliculas.loc[ids_pel, 'genres'].str.get_dummies('|')
    generos = generos.drop(columns=[c for c in ['(no genres listed)'] if c in generos.columns])
    graficar_mapa_peliculas(neurona_pel, generos, f'{CARPETA_SALIDA}/mapa_peliculas.png')

    # ---------------- Paso 2: perfil del usuario ----------------
    print('===== PASO 2: PERFIL DEL USUARIO =====')
    perfil, conteo, media = perfil_usuarios(train['u'], train['m'], train['rating'], n_usr, neurona_pel, n_neuronas)
    perfil = np.clip(perfil/2.0, -1, 1)      # escala aproximada a [-1, 1]
    u_graf = int(np.argmax(conteo.sum(axis=1)))
    graficar_perfil_usuario(perfil[u_graf], conteo[u_graf], f'{CARPETA_SALIDA}/perfil_usuario.png',
                            f'Perfil del usuario {u_graf} sobre el mapa')

    # ---------------- Paso 3: K-medias ----------------
    print('===== PASO 3: SEGMENTOS DE GUSTO (K-MEDIAS) =====')
    t_km = time.time()
    df_perfil = pd.DataFrame(perfil, columns=[f'z{j}' for j in range(n_neuronas)])
    sses = []
    for k in LISTA_K:
        _, _, sse = kmedias(df_perfil, k)
        sses.append(sse)
        print(f'k={k}: SSE={sse:.2f}')
    centros, clases, sse = kmedias(df_perfil, K_SEGMENTOS)
    print(f'Segmentos elegidos k={K_SEGMENTOS}, usuarios por segmento:', np.bincount(clases)[1:])
    tiempos['kmedias'] = time.time()-t_km
    graficar_segmentos(LISTA_K, sses, clases, K_SEGMENTOS, f'{CARPETA_SALIDA}/segmentos.png')
    perfil_c = completar_perfil(perfil, conteo, centros, clases)

    # ---------------- Paso 4: Perceptrón multicapa ----------------
    print('===== PASO 4: PERCEPTRÓN MULTICAPA =====')
    idx = rng.choice(len(train), size=min(N_MUESTRAS_PMC, len(train)), replace=False)
    m_ent = train.iloc[idx]
    X_pmc = construir_caracteristicas(perfil_c, clases, media, m_ent['u'].to_numpy(), m_ent['m'].to_numpy(),
                                      neurona_pel, K_SEGMENTOS)
    X_pmc['y'] = np.round((m_ent['rating'].to_numpy() - 0.5)/4.5, 6)   # estrellas 0.5-5 -> (0,1)
    d_X, s_D, d_X_val, s_D_val = test_train(X_pmc, 'y', (0.7, 0.3))
    print('Datos entrenamiento'); print(d_X.shape)
    t_pmc = time.time()
    e, i, w_o, w_h, s, d, L = perceptron_mc(d_X, s_D, ALFA_PMC, NEURONAS_OCULTAS, 1, E_PMC,
                                            MAX_EPOCAS_PMC, True, False,
                                            f'{CARPETA_SALIDA}/error_pmc.png')
    tiempos['perceptron'] = time.time()-t_pmc
    print('Datos validación'); print(d_X_val.shape)
    print('+++++ RESULTADOS +++++')
    print(f'El error alcanzado despues de {i} ciclos de carrusel es e={e:.4g}')
    print(f'numero de neuronas: {L}')
    est_ent = 0.5 + 4.5*s_D.to_numpy()
    est_val = 0.5 + 4.5*s_D_val.to_numpy()
    rmse_ent = rmse(est_ent, predecir_calificacion(d_X, w_h, w_o))
    rmse_val = rmse(est_val, predecir_calificacion(d_X_val, w_h, w_o))
    print(f'RMSE entrenamiento: {rmse_ent:.4f} | RMSE validación (30% de la muestra): {rmse_val:.4f}')

    # ---------------- Validación con calificaciones ocultas ----------------
    print('===== VALIDACIÓN (20% OCULTO POR USUARIO) =====')
    prueba = test.sample(n=min(N_PARES_PRUEBA, len(test)), random_state=SEMILLA)
    X_prueba = construir_caracteristicas(perfil_c, clases, media, prueba['u'].to_numpy(), prueba['m'].to_numpy(),
                                         neurona_pel, K_SEGMENTOS)
    real = prueba['rating'].to_numpy()
    pred = predecir_calificacion(X_prueba, w_h, w_o)
    media_global = train['rating'].mean()
    cnt_pel = np.bincount(train['m'], minlength=n_pel)
    media_pel = np.where(cnt_pel > 0, np.bincount(train['m'], weights=train['rating'], minlength=n_pel)/np.maximum(cnt_pel, 1), media_global)
    valores = np.unique(train['rating'])
    resultados = pd.DataFrame({
        'Método': ['Perceptrón (CineMap)', 'Lo más popular (media de la película)', 'Media del usuario', 'Azar'],
        'RMSE': [rmse(real, pred), rmse(real, media_pel[prueba['m'].to_numpy()]),
                 rmse(real, media[prueba['u'].to_numpy()]), rmse(real, rng.choice(valores, size=real.size))]})
    print(resultados.to_string(index=False))
    print('Ejemplo (real, estimada):')
    decimales(np.column_stack((real[:8], pred[:8])))

    modelo = {'perfil': perfil_c, 'clases': clases, 'media': media, 'neurona_pel': neurona_pel,
              'k': K_SEGMENTOS, 'w_h': w_h, 'w_o': w_o, 'conteo_pel': cnt_pel, 'n_peliculas': n_pel,
              'ids_pel': ids_pel, 'centros': centros, 'n_neuronas': n_neuronas,
              'candidatas': np.argsort(-cnt_pel)[:2000][cnt_pel[np.argsort(-cnt_pel)[:2000]] >= MIN_VOTOS_REC]}
    topk, usuarios_eval = evaluar_topk(modelo, train, test, rng)
    tabla_topk = pd.DataFrame(topk).T
    print(tabla_topk.to_string())

    resultados.to_csv(f'{CARPETA_SALIDA}/resultados_rmse.csv', index=False)
    tabla_topk.to_csv(f'{CARPETA_SALIDA}/resultados_topk.csv')
    pd.DataFrame(w_o.T, columns=['Pesos calificación']).to_csv(f'{CARPETA_SALIDA}/pesos_wo.csv')
    pd.DataFrame(w_h, columns=d_X.columns).to_csv(f'{CARPETA_SALIDA}/pesos_wh.csv')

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
    return {'modelo': modelo, 'train': train, 'test': test, 'prueba': prueba, 'peliculas': peliculas,
            'df_genoma': df_genoma, 'generos': generos, 'resultados_rmse': resultados, 'tabla_topk': tabla_topk,
            'usuarios_eval': usuarios_eval, 'rng': rng, 'tiempos': tiempos, 'n_usr': n_usr}


if __name__ == '__main__':
    ejecutar()

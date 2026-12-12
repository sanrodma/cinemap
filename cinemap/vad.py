# -*- coding: utf-8 -*-
"""
PROYECTO FINAL IDI 2 - CineMap (extensión): modelo A (genoma) vs modelos con NRC VAD

Compara, sobre EXACTAMENTE la misma partición de calificaciones, las mismas semillas y
las mismas métricas, cuatro variantes del pipeline de CineMap:

  A       Genoma (1,128 etiquetas) -> Kohonen 8x8 -> K-medias -> perceptrón   (el original)
  B       VAD puro: cada película se describe con 3 números (Valencia, Activación,
          Dominancia) -> Kohonen 8x8 -> K-medias -> perceptrón (misma arquitectura que A)
  B+      Igual que B, pero el perceptrón recibe además el VAD de la película, la
          preferencia afectiva del usuario y su producto (afinidad VAD)
  A+VAD   Control: mapa del genoma (como A) + las mismas entradas extra de B+.
          Sirve para saber si el VAD aporta algo QUE EL GENOMA NO TENGA.

Cómo se obtiene el VAD de una película
  1) Cada etiqueta del genoma se busca en el léxico NRC VAD v2.1 (coincidencia exacta o
     normalizada; si no, promedio de sus palabras con significado que sí estén en el léxico).
     Las meta-etiquetas (premios, listas, desnudez, autores...) no describen contenido
     emocional y se excluyen. El resto queda "sin cobertura".
  2) VAD de la película = promedio del VAD de sus etiquetas cubiertas, ponderado por la
     relevancia del genoma elevada a VAD_POTENCIA (para que pesen las etiquetas que de
     verdad describen a la película y no las 1,128 por igual).
  3) Se estandariza (z) porque el promedio de muchas etiquetas se concentra cerca del centro.
  El léxico NO se redistribuye ni se guarda: cada quien debe descargarlo del NRC
  (uso no comercial: investigación y educación). Citar: Mohammad, S. M. (2025). NRC VAD
  Lexicon v2: Valence, Arousal, and Dominance for over 50k English terms. arXiv:2503.23547.
  Para las expresiones de varias palabras, citar también: Mohammad, S. M. (2025). Breaking Bad: Norms for Valence, Arousal, and
  Dominance for over 10k English Multiword Expressions. IJCNLP-AACL 2025, doi:10.18653/v1/2025.ijcnlp-long.107.

Reutiliza (importa) las funciones de nucleo.py (antes CineMap_proyecto.py), que a su vez conservan las de
la Tarea 10 (c_ini, centroides, clase) y del perceptrón multicapa.

Salidas en la carpeta CARPETA_SALIDA: cobertura_etiquetas.csv, comparacion_modelos.csv,
comparacion_pareada.csv, solape_top5.csv, perfil_vad_recomendaciones.csv,
recomendaciones_ejemplo.csv, mapa_vad.png, comparacion_modelos.png.
"""

import os
import re
import time
import matplotlib
from . import config as _cfg
if not _cfg.MOSTRAR_GRAFICAS:
    matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import nucleo as cm
from .nucleo import (clase, perceptron_mc, test_train, descargar_datos, cargar_datos,
                     ocultar_calificaciones, entrenar_som, perfil_usuarios, kmedias,
                     completar_perfil, construir_caracteristicas, predecir_calificacion,
                     rmse, evaluar_topk)

# =============================================================================
# PARÁMETROS (se definen en config.py)
# =============================================================================
RUTA_DATOS = _cfg.RUTA_DATOS                     # carpeta ml-25m
RUTA_LEXICO = _cfg.RUTA_LEXICO                   # TSV: term, valence, arousal, dominance (descarga manual)
RUTA_ETIQUETAS = os.path.join(_cfg.RUTA_DATOS, 'genome-tags.csv')
CARPETA_SALIDA = os.path.join(_cfg.CARPETA_SALIDA, 'vad')

SEMILLAS = _cfg.SEMILLAS_VAD     # cada semilla repite SOM, K-medias, perceptrón y evaluación
VAD_POTENCIA = _cfg.VAD_POTENCIA # peso de cada etiqueta = relevancia ** VAD_POTENCIA
INCLUIR_CONTROL = True           # modelo A+VAD
INCLUIR_SENSIBILIDAD = True      # modelos B(ex) y A+VAD(ex): igual que B y A+VAD pero con el VAD calculado SOLO con etiquetas de coincidencia exacta
N_SOLAPE = _cfg.N_SOLAPE         # usuarios para comparar listas Top-5 entre modelos
N_BOOTSTRAP = _cfg.N_BOOTSTRAP   # remuestreos para el intervalo de confianza pareado
N_PERMUTACIONES = _cfg.N_PERMUTACIONES   # inversiones de signo para el valor p pareado

N_USUARIOS = cm.N_USUARIOS
MIN_CALIF_USUARIO = cm.MIN_CALIF_USUARIO
K_SEGMENTOS = cm.K_SEGMENTOS
N_MUESTRAS_PMC = cm.N_MUESTRAS_PMC
NEURONAS_OCULTAS = cm.NEURONAS_OCULTAS
ALFA_PMC = cm.ALFA_PMC
MAX_EPOCAS_PMC = cm.MAX_EPOCAS_PMC
E_PMC = cm.E_PMC
N_PARES_PRUEBA = cm.N_PARES_PRUEBA
N_USUARIOS_EVAL = cm.N_USUARIOS_EVAL
N_USUARIOS_EVAL_VAD = _cfg.N_USUARIOS_EVAL_VAD   # usuarios del Top-5 en esta extensión (más que en el núcleo: menos ruido)
MIN_VOTOS_REC = cm.MIN_VOTOS_REC
TOP_K = cm.TOP_K
SEMILLA = cm.SEMILLA
MOSTRAR_GRAFICAS = _cfg.MOSTRAR_GRAFICAS

NOMBRES = {'A': 'A: genoma', 'B': 'B: VAD puro', 'B+': 'B+: VAD + preferencia afectiva',
           'A+VAD': 'A+VAD (control)',
           'B(ex)': 'B(ex): VAD puro, solo etiquetas exactas', 'A+VAD(ex)': 'A+VAD(ex): control, solo etiquetas exactas'}
PRINCIPALES = ['A', 'B', 'B+', 'A+VAD']          # modelos de las tablas y figuras principales
INFO_LEXICO = {}                                  # filas del archivo y términos únicos retenidos (lo llena cargar_lexico)

# =============================================================================
# 1. LÉXICO NRC VAD -> VAD DE CADA ETIQUETA -> VAD DE CADA PELÍCULA
# =============================================================================
PALABRAS_VACIAS = {'a', 'an', 'the', 'of', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'with', 'by',
                   'from', 'as', 'is', 'it', 'its', 'be', 'vs', 'v', 'not', 'no', 'but', 'about'}

# Etiquetas que son metadatos (premios, listas, clasificaciones, autores...), no contenido
PATRON_META = re.compile(r'^(oscar|afi 100|imdb top|nudity|best of|best war|golden palm|saturn award|'
                         r'author:|adapted from:|movielens|criterion|free to download|easily confused|'
                         r'directorial debut|pg$|pg-13|potential oscar|watch the credits|made for tv|netflix)')

def evaluar_topk_vad(modelo, train, test, rng, n_usr_eval=None, top_k=cm.TOP_K, modo='muestra', usuarios=None, registro=None):
    """Ranking con el constructor del modelo (con VAD si aplica); delega en nucleo.evaluar_ranking."""
    return cm.evaluar_ranking(modelo, train, test, rng, modo, n_usr_eval or N_USUARIOS_EVAL_VAD, top_k, usuarios=usuarios, registro=registro)

def cargar_lexico(ruta: str = RUTA_LEXICO):
    """Regresa un diccionario término -> arreglo [valencia, activación, dominancia] (escala -1 a +1)."""
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f'No se encontró el léxico NRC VAD en {ruta}. Descárgalo del NRC (uso no comercial, '
            'no se redistribuye) y colócalo ahí, o define CINEMAP_LEXICO_VAD con su ruta. Ver README.')
    # keep_default_na=False: términos como "null" o "nan" son palabras reales del léxico
    lex = pd.read_csv(ruta, sep='\t', keep_default_na=False)
    lex.columns = [c.strip().lower() for c in lex.columns]
    lex['term'] = lex['term'].astype(str).str.lower().str.strip()
    n_filas = len(lex)
    lex = lex.drop_duplicates('term').set_index('term')[['valence', 'arousal', 'dominance']].astype(float)
    INFO_LEXICO.update({'filas_en_el_archivo': int(n_filas), 'terminos_unicos_retenidos': int(len(lex)),
                        'filas_descartadas_por_repetidas': int(n_filas - len(lex))})
    return dict(zip(lex.index, lex.to_numpy()))

def variantes_etiqueta(t: str):
    """Formas alternas de escribir una etiqueta (sin paréntesis, guiones, signos...)."""
    t = t.lower().strip()
    sp = re.sub(r'\s*\(.*?\)\s*', '', t).strip()
    v = [t, sp, sp.replace('-', ' '), sp.replace(' - ', ' '), sp.rstrip('!').strip(), sp.replace('/', ' '),
         t.replace('-', ' '), t.replace(':', ' ')]
    return list(dict.fromkeys(x for x in v if x))

def vad_de_etiqueta(etiqueta: str, lexico: dict):
    """Regresa (vad o None, tipo) con tipo en {'exacta', 'parcial', 'meta', 'sin_cobertura'}."""
    bajo = etiqueta.lower().strip()
    if PATRON_META.match(bajo):
        return None, 'meta'
    for v in variantes_etiqueta(etiqueta):
        if v in lexico:
            return lexico[v], 'exacta'
    sin_par = re.sub(r'\(.*?\)', '', bajo)
    palabras = [w for w in re.findall(r"[a-z']+", sin_par) if w not in PALABRAS_VACIAS and w in lexico]
    if palabras:
        return np.mean([lexico[w] for w in palabras], axis=0), 'parcial'
    return None, 'sin_cobertura'

def vad_etiquetas(etiquetas: pd.DataFrame, lexico: dict):
    """Tabla (tagId, tag, tipo, V, A, D) para las 1,128 etiquetas."""
    filas = []
    for tid, t in zip(etiquetas['tagId'], etiquetas['tag']):
        vad, tipo = vad_de_etiqueta(str(t), lexico)
        filas.append([tid, t, tipo] + (list(vad) if vad is not None else [np.nan]*3))
    return pd.DataFrame(filas, columns=['tagId', 'tag', 'tipo', 'V', 'A', 'D'])

def vad_peliculas(df_genoma: pd.DataFrame, tabla_vad: pd.DataFrame, potencia: float = VAD_POTENCIA):
    """
    VAD de cada película = promedio ponderado (relevancia ** potencia) del VAD de sus etiquetas cubiertas.
    Regresa (vad M x 3 en escala del léxico, masa_cubierta M): fracción del peso total de relevancia
    que cae en etiquetas con VAD (indica qué tan confiable es el VAD de cada película).
    """
    cubierta = tabla_vad[['V', 'A', 'D']].notna().all(axis=1).to_numpy()
    vad_tag = tabla_vad.loc[cubierta, ['V', 'A', 'D']].to_numpy()
    w = df_genoma.to_numpy(dtype=np.float32)**potencia
    w_c = w[:, cubierta]
    suma_c = w_c.sum(axis=1)
    masa = suma_c/np.maximum(w.sum(axis=1), 1e-12)
    vad = (w_c @ vad_tag)/np.maximum(suma_c, 1e-12)[:, None]
    return vad, masa

def masa_por_tipo(df_genoma, tabla_vad, potencia: float = VAD_POTENCIA):
    """Fracción media (sobre películas) del peso de relevancia^potencia que cae en etiquetas exactas, parciales, sin cobertura y meta."""
    w = df_genoma.to_numpy(dtype=np.float32)**potencia
    tot = np.maximum(w.sum(axis=1), 1e-12)
    return {t: float(np.mean(w[:, (tabla_vad['tipo'] == t).to_numpy()].sum(axis=1)/tot))
            for t in ['exacta', 'parcial', 'sin_cobertura', 'meta']}

def estandarizar(x):
    return (x - x.mean(axis=0))/np.maximum(x.std(axis=0), 1e-12)

def buscar_etiquetas(ruta=RUTA_ETIQUETAS):
    for r in [ruta, os.path.join(RUTA_DATOS, 'genome-tags.csv')]:
        if os.path.exists(r):
            return pd.read_csv(r)
    raise FileNotFoundError('No se encontró genome-tags.csv en la carpeta de MovieLens 25M.')

# =============================================================================
# 2. ENTRADAS DEL PERCEPTRÓN
# =============================================================================
def _pref_cruda(train, vad_n, media, n_usr):
    u = train['u'].to_numpy(); m = train['m'].to_numpy()
    centrada = train['rating'].to_numpy(dtype=float) - media[u]
    cnt = np.maximum(np.bincount(u, minlength=n_usr), 1)
    return np.column_stack([np.bincount(u, weights=centrada*vad_n[m, j], minlength=n_usr)/cnt for j in range(3)])

def preferencia_afectiva_loo(train, pares, vad_n, n_usr):
    """
    Preferencia afectiva de ENTRENAMIENTO sin fuga: para cada par (u, m, r) se calcula sin la calificación r
    (leave-one-out exacto, igual que nucleo.caracteristicas_sin_fuga). Se estandariza con la media y
    desviación de los usuarios completos (efecto de una calificación sobre ellas: despreciable).
    """
    u = train['u'].to_numpy(); m = train['m'].to_numpy(); r = train['rating'].to_numpy(dtype=float)
    cnt = np.bincount(u, minlength=n_usr); S = np.bincount(u, weights=r, minlength=n_usr)
    media_full = S/np.maximum(cnt, 1)
    pref_full = _pref_cruda(train, vad_n, media_full, n_usr)
    mu, sd = pref_full.mean(axis=0), np.maximum(pref_full.std(axis=0), 1e-12)
    SV = np.column_stack([np.bincount(u, weights=vad_n[m, j], minlength=n_usr) for j in range(3)])
    SRV = np.column_stack([np.bincount(u, weights=r*vad_n[m, j], minlength=n_usr) for j in range(3)])
    up = pares['u'].to_numpy(); mp = pares['m'].to_numpy(); rp = pares['rating'].to_numpy(dtype=float)
    v = vad_n[mp]
    n_o = cnt[up] - 1
    media_o = np.where(n_o > 0, (S[up] - rp)/np.maximum(n_o, 1), r.mean())
    pref = ((SRV[up] - rp[:, None]*v) - media_o[:, None]*(SV[up] - v))/np.maximum(n_o, 1)[:, None]
    return np.clip((pref - mu)/sd, -3, 3)/3

def preferencia_afectiva(train, vad_n, media, n_usr):
    """
    Preferencia afectiva del usuario: promedio, sobre sus películas, del VAD de la película
    ponderado por su calificación centrada (cuánto más/menos que su promedio la calificó).
    Positiva en Valencia = califica por encima de su promedio las películas de tono positivo.
    Se estandariza entre usuarios y se acota a [-1, 1].
    """
    u = train['u'].to_numpy(); m = train['m'].to_numpy()
    centrada = train['rating'].to_numpy(dtype=float) - media[u]
    cnt = np.maximum(np.bincount(u, minlength=n_usr), 1)
    pref = np.column_stack([np.bincount(u, weights=centrada*vad_n[m, j], minlength=n_usr)/cnt
                            for j in range(3)])
    z = (pref - pref.mean(axis=0))/np.maximum(pref.std(axis=0), 1e-12)
    return np.clip(z, -3, 3)/3

def crear_constructor(mapa, vad_n=None, pref=None):
    """
    Regresa una función (u_idx, m_idx) -> DataFrame con las entradas del perceptrón.
    Sin vad_n: son EXACTAMENTE las 73 entradas del proyecto original.
    Con vad_n y pref: se agregan VAD de la película (3), preferencia afectiva del usuario (3)
    y su afinidad VAD (producto promedio) = 7 columnas antes del sesgo final.
    """
    def constructor(u_idx, m_idx):
        u_idx = np.asarray(u_idx); m_idx = np.asarray(m_idx)
        
        # FIX: Use mapa dictionary directly instead of expecting it to be global
        X = construir_caracteristicas(mapa['perfil'], mapa['clases'], 
                                      mapa['media'], u_idx, m_idx,
                                      mapa['neurona_pel'], K_SEGMENTOS)
        
        if vad_n is not None:
            fp, up = vad_n[m_idx], pref[u_idx]
            extra = pd.DataFrame(np.column_stack([fp, up, (fp*up).mean(axis=1)]),
                                 columns=['vad_V', 'vad_A', 'vad_D', 
                                         'pref_V', 'pref_A', 'pref_D', 'afin_vad'])
            sesgo = X.pop('sesgo')
            X = pd.concat([X, extra], axis=1)
            X['sesgo'] = sesgo
        
        return X
    
    return constructor


# =============================================================================
# 3. MAPA (KOHONEN + PERFIL + K-MEDIAS) Y MODELO (PERCEPTRÓN)
# =============================================================================
def preparar_mapa(X_som, train, n_usr, semilla):
    """Pasos 1-3 del pipeline con las funciones de CineMap_proyecto.py."""
    n_neu = cm.ANCHO_MAPA*cm.ALTO_MAPA
    c_koh, epocas = entrenar_som(X_som, semilla=semilla)
    neurona_pel = clase(c_koh, X_som)[0] - 1
    cal_som = cm.calidad_som(X_som, c_koh, semilla=semilla)
    perfil, conteo, media = perfil_usuarios(train['u'], train['m'], 
                                            train['rating'], n_usr, neurona_pel, n_neu)
    perfil = np.clip(perfil/2.0, -1, 1)
    df_perfil = pd.DataFrame(perfil, columns=[f'z{j}' for j in range(n_neu)])
    centros, clases, _ = kmedias(df_perfil, K_SEGMENTOS, semilla=semilla)
    perfil_c = completar_perfil(perfil, conteo, centros, clases)
    
    # FIX: Return ALL keys needed by evaluar_topk()
    return {
        'neurona_pel': neurona_pel, 
        'perfil': perfil_c, 
        'clases': clases, 
        'media': media,
        'centros': centros,
        'epocas_som': epocas, 
        'calidad_som': cal_som,
        'neuronas_usadas': int(np.unique(neurona_pel).size),
        # ADD: These are needed by evaluar_topk()
        'n_neuronas': n_neu  # Total neurons in map
    }

def entrenar_y_evaluar(clave, mapa, vad_n, pref, train, test, prueba, cnt_pel, semilla, ids_pel):
    """Paso 4 (perceptrón) y evaluación (RMSE en ocultas y Hit Rate/Precisión@5) de un modelo."""
    
    # Cast semilla to int BEFORE creating RandomState
    seed_int = int(semilla)
    constructor = crear_constructor(mapa, vad_n, pref)

    rng = np.random.RandomState(seed_int)
    idx = rng.choice(len(train), size=min(N_MUESTRAS_PMC, len(train)), replace=False)
    m_ent = train.iloc[idx]
    if _cfg.PERFIL_SIN_FUGA:
        # Entradas de ENTRENAMIENTO sin fuga (igual que en nucleo): el perfil y la preferencia afectiva del par
        # no incluyen la calificación que se predice. La evaluación en ocultas usa el perfil completo.
        n_usr_ = int(train['u'].max())+1
        pf, cf, mf = cm.caracteristicas_sin_fuga(train, m_ent, n_usr_, mapa['neurona_pel'], mapa['n_neuronas'], mapa['centros'])
        X = cm.construir_caracteristicas_filas(pf, cf, mf, m_ent['m'].to_numpy(), mapa['neurona_pel'], K_SEGMENTOS)
        if vad_n is not None:
            fp = vad_n[m_ent['m'].to_numpy()]; up = preferencia_afectiva_loo(train, m_ent, vad_n, n_usr_)
            extra = pd.DataFrame(np.column_stack([fp, up, (fp*up).mean(axis=1)]),
                                 columns=['vad_V', 'vad_A', 'vad_D', 'pref_V', 'pref_A', 'pref_D', 'afin_vad'])
            sesgo = X.pop('sesgo'); X = pd.concat([X, extra], axis=1); X['sesgo'] = sesgo
    else:
        X = constructor(m_ent['u'].to_numpy(), m_ent['m'].to_numpy())
    X['y'] = np.round((m_ent['rating'].to_numpy() - 0.5)/4.5, 6)

    d_X, s_D, d_X_val, s_D_val = test_train(X, 'y', (0.7, 0.3))
    plt.close('all')

    e, it, w_o, w_h, _, _, L = perceptron_mc(d_X, s_D, ALFA_PMC, NEURONAS_OCULTAS,
                                             1, E_PMC, MAX_EPOCAS_PMC, True, False, None, semilla=seed_int,
                                             val=(d_X_val.to_numpy(), s_D_val.to_numpy()), paciencia=_cfg.PACIENCIA_PMC)
    plt.close('all')

    rmse_val = rmse(0.5 + 4.5*s_D_val.to_numpy(),
                    predecir_calificacion(d_X_val, w_h, w_o))

    # Build complete modelo dictionary with ALL required keys
    n_neuronas = cm.ANCHO_MAPA * cm.ALTO_MAPA
    candidatos = np.argsort(-cnt_pel)[:2000][cnt_pel[np.argsort(-cnt_pel)[:2000]] >= MIN_VOTOS_REC]
    
    # FIX: Store the constructor function in modelo so evaluar_topk_vad can use it
    modelo = {
        'perfil': mapa['perfil'],           # ADD: user profile
        'clases': mapa['clases'],            # ADD: cluster assignments  
        'media': mapa['media'],              # ADD: user rating averages
        'neurona_pel': mapa['neurona_pel'],  # ADD: neuron positions for movies
        'k': K_SEGMENTOS,                    # ADD: number of segments
        'w_h': w_h,                          # existing
        'w_o': w_o,                          # existing
        'conteo_pel': cnt_pel,               # existing
        'n_peliculas': cnt_pel.size,         # existing
        'ids_pel': ids_pel,                  # FIXED: now passed as parameter!
        'centros': mapa['centros'],          # ADD: cluster centers
        'n_neuronas': n_neuronas,            # ADD: total neurons in map
        'candidatas': candidatos,             # ADD: candidate movies for recommendations
        'constructor': constructor           # FIX: Store constructor to use consistent features!
    }
    
    reg_m, reg_o, reg_c = {}, {}, {}
    metrics_dict, sel_list = evaluar_topk_vad(modelo, train, test, np.random.RandomState(seed_int), N_USUARIOS_EVAL_VAD, registro=reg_m)
    metrics_ope, _ = evaluar_topk_vad(modelo, train, test, np.random.RandomState(seed_int), modo='operativo', usuarios=sel_list, registro=reg_o)
    metrics_cat, _ = evaluar_topk_vad(modelo, train, test, np.random.RandomState(seed_int), modo='catalogo', usuarios=sel_list, registro=reg_c)

    return {
        'clave': clave, 
        'semilla': seed_int,  # Store as int too
        'n_entradas': d_X.shape[1], 
        'error_pmc': float(e),
        'rmse_val': rmse_val, 
        'pred': predecir_calificacion(constructor(prueba['u'].to_numpy(), prueba['m'].to_numpy()), w_h, w_o),
        'topk': metrics_dict,
        'topk_operativo': metrics_ope,
        'topk_catalogo': metrics_cat,
        'reg_muestra': reg_m, 'reg_operativo': reg_o, 'reg_catalogo': reg_c,
        'usuarios_eval': sel_list,  # Second element of tuple (list)
        'modelo': modelo  # ADD THIS LINE! Contains all keys for top_usuarios()
    }

# =============================================================================
# 4. ANÁLISIS DE RESULTADOS
# =============================================================================
def inferencia_pareada(dif, rng, ids=None, n_boot: int = N_BOOTSTRAP, n_perm: int = N_PERMUTACIONES):
    """
    Inferencia sobre la diferencia media entre dos modelos evaluados sobre las mismas unidades.
      * ids=None: cada observación es un usuario distinto. Si hay observaciones repetidas del mismo usuario (por ejemplo, de
        semillas distintas), ids = identificador de usuario: primero se PROMEDIAN las diferencias de cada usuario y el análisis
        sigue con una observación por usuario único.
      * Estimando: media de las diferencias POR USUARIO, con el mismo peso para cada usuario único (no el promedio de todas las
        observaciones usuario-semilla, que daría más peso a quien aparece en más semillas).
      * IC 95 %: bootstrap de usuarios con reemplazo (percentiles de la media por usuario).
      * Valor p bilateral: prueba de permutación por inversión de signos de la diferencia de cada usuario (bajo H0 la diferencia
        es simétrica alrededor de 0), Monte Carlo con n_perm inversiones: p = (1 + #{|estadístico permutado| >= |observado|}) / (n_perm + 1).
        El mínimo reportable es 1/(n_perm + 1).
    Devuelve (estimación, IC inf, IC sup, p, número de usuarios únicos).
    """
    dif = np.asarray(dif, dtype=float)
    if ids is None:
        S, C = dif, np.ones(dif.size)
    else:
        _, inv = np.unique(np.asarray(ids), return_inverse=True)
        C = np.bincount(inv).astype(float)
        S = np.bincount(inv, weights=dif)/C          # media de cada usuario sobre las semillas en que aparece
        C = np.ones(S.size)                           # cada usuario único pesa igual
    K, ctot = S.size, C.sum()
    obs = S.sum()/ctot
    medias, extremos, hecho = [], 0, 0
    while hecho < max(n_boot, n_perm):
        b = min(500, max(n_boot, n_perm) - hecho)
        if hecho < n_boot:
            idx = rng.randint(0, K, (min(b, n_boot - hecho), K))
            medias.append(S[idx].sum(axis=1)/C[idx].sum(axis=1))
        if hecho < n_perm:
            signos = rng.randint(0, 2, (min(b, n_perm - hecho), K))*2 - 1
            extremos += int(np.sum(np.abs((signos*S).sum(axis=1)/ctot) >= abs(obs) - 1e-12))
        hecho += b
    medias = np.concatenate(medias)
    p = (1 + extremos)/(n_perm + 1)
    return obs, float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5)), float(p), K

def holm(p):
    """Corrección de Holm-Bonferroni (controla el error tipo I de la familia de comparaciones)."""
    p = np.asarray(p, dtype=float); orden = np.argsort(p); aj = np.empty_like(p); previo = 0.0
    for r, i in enumerate(orden):
        previo = max(previo, min((p.size - r)*p[i], 1.0)); aj[i] = previo
    return aj

def top_usuarios(modelo, usuarios, vistas_train, candidatas, top=TOP_K, rng=None):
    """Top-k películas candidatas (no vistas en entrenamiento) con mayor calificación estimada; los empates se rompen al azar con semilla fija."""
    res = {}
    rng = np.random.RandomState(SEMILLA) if rng is None else rng
    
    # FIX: Need to access map data from modelo['mapa'] or pass it separately
    for u in usuarios:
        cand = candidatas[~np.isin(candidatas, vistas_train[u])]
        
        # The constructor needs the full mapa dictionary
        X = modelo['constructor'](np.full(cand.size, u), cand)
        est = predecir_calificacion(X, modelo['w_h'], modelo['w_o'])
        res[u] = cand[cm._mejores(est, top, rng)]
    
    return res


def graficar_mapas_vad(mapas, vad, archivo):
    """Valencia, activación y dominancia promedio por neurona, en el mapa del genoma (A) y en el de VAD (B)."""
    filas = [('A: mapa del genoma', mapas['genoma']['neurona_pel']), ('B: mapa de VAD', mapas['vad']['neurona_pel'])]
    nom = ['Valencia (V)', 'Activación (A)', 'Dominancia (D)']
    n_neu = cm.ANCHO_MAPA*cm.ALTO_MAPA
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for i, (titulo, neu) in enumerate(filas):
        for j in range(3):
            prom = np.full(n_neu, np.nan)
            for n in range(n_neu):
                en = neu == n
                if en.any():
                    prom[n] = vad[en, j].mean()
            im = ax[i, j].imshow(prom.reshape(cm.ALTO_MAPA, cm.ANCHO_MAPA), cmap='coolwarm')
            ax[i, j].set_title(f'{titulo}\n{nom[j]} promedio por neurona', fontsize=9)
            fig.colorbar(im, ax=ax[i, j], fraction=0.046)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150, bbox_inches='tight')
    if MOSTRAR_GRAFICAS:
        plt.show()
    plt.close(fig)

def graficar_comparacion(tabla, base, archivo):
    claves = tabla.index.to_list()
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    colores = plt.cm.Set2.colors[:len(claves)]
    for a, (col, titulo, ref) in zip(ax, [('RMSE', 'RMSE en calificaciones ocultas (menor es mejor)', base['rmse']),
                                         ('HitRate@5', 'Hit Rate@5 (mayor es mejor)', base['hit']),
                                         ('Precision@5', 'Precisión@5 (mayor es mejor)', base['prec'])]):
        # puntos con barras de error (no barras): el eje no empieza en cero y las barras exagerarían las diferencias
        for i, c in enumerate(claves):
            a.errorbar(i, tabla.loc[c, col], yerr=tabla.loc[c, col + '_sd'], fmt='o', ms=8, color=colores[i], ecolor='black', capsize=4)
        a.set_xticks(range(len(claves)))
        a.set_xticklabels(claves)
        for nombre, v in ref.items():
            a.axhline(v, ls='--', lw=1, color='gray')
            a.text(len(claves)-0.5, v, nombre, ha='right', va='bottom', fontsize=7, color='gray')
        a.set_title(titulo, fontsize=9)
        lo, hi = (tabla[col] - tabla[col + '_sd']).min(), (tabla[col] + tabla[col + '_sd']).max()
        extra = [v for v in ref.values()]
        a.set_ylim(min([lo] + extra)*0.97, max([hi] + extra)*1.03)
    plt.suptitle(f'Media ± desviación estándar sobre {tabla["n_semillas"].iloc[0]} semillas', fontsize=10)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150, bbox_inches='tight')
    if MOSTRAR_GRAFICAS:
        plt.show()
    plt.close(fig)

# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================
def principal():
    t0 = time.time()
    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    # ---------------- Datos ----------------
    descargar_datos(RUTA_DATOS)
    df_genoma, peliculas, calif = cargar_datos(RUTA_DATOS, N_USUARIOS, MIN_CALIF_USUARIO)
    n_pel, n_usr = df_genoma.shape[0], calif['u'].nunique()
    ids_pel = df_genoma.index.to_numpy()
    print('===== DATOS =====')
    print(f'Películas con genoma: {n_pel} | rasgos: {df_genoma.shape[1]} | usuarios: {n_usr} | calificaciones: {len(calif)}')
    train, test = ocultar_calificaciones(calif)
    print(f'Entrenamiento: {len(train)} | ocultas (prueba): {len(test)}')

    # ---------------- Léxico VAD ----------------
    print('===== COBERTURA DEL LÉXICO NRC VAD SOBRE EL GENOMA =====')
    etiquetas = buscar_etiquetas().sort_values('tagId').reset_index(drop=True)
    if len(etiquetas) != df_genoma.shape[1]:
        raise ValueError(f'genome-tags.csv tiene {len(etiquetas)} etiquetas y el genoma {df_genoma.shape[1]}')
    lexico = cargar_lexico()
    tabla_vad = vad_etiquetas(etiquetas, lexico)
    cuenta = tabla_vad['tipo'].value_counts()
    cubiertas = int(tabla_vad['V'].notna().sum())
    print(f'Términos en el léxico: {len(lexico)}')
    for tipo in ['exacta', 'parcial', 'sin_cobertura', 'meta']:
        print(f'  {tipo:14s}: {cuenta.get(tipo, 0):5d} etiquetas ({cuenta.get(tipo, 0)/len(tabla_vad):.1%})')
    print(f'  Etiquetas con VAD: {cubiertas}/{len(tabla_vad)} ({cubiertas/len(tabla_vad):.1%})')

    # Etiquetas parciales con negación ("not funny"): el promedio de sus palabras ignora la negación (se marcan, no se corrigen)
    neg = tabla_vad['tag'].astype(str).str.lower().str.contains(r"\b(?:not|no|non|without|never)\b", regex=True)
    tabla_vad['parcial_con_negacion'] = (tabla_vad['tipo'] == 'parcial') & neg
    tabla_vad[['tagId', 'tag', 'tipo', 'parcial_con_negacion']].to_csv(f'{CARPETA_SALIDA}/cobertura_etiquetas.csv', index=False)
    print(f'  Parciales con negación (se promedian sin invertir): {int(tabla_vad["parcial_con_negacion"].sum())}')
    vad, masa = vad_peliculas(df_genoma, tabla_vad)
    mp = masa_por_tipo(df_genoma, tabla_vad)
    print('Peso de relevancia por tipo de coincidencia (media sobre películas):', {k: f'{v:.1%}' for k, v in mp.items()})
    pd.Series(mp, name='fraccion_del_peso').to_csv(f'{CARPETA_SALIDA}/peso_por_tipo_de_coincidencia.csv')
    t_ex = tabla_vad.copy(); t_ex.loc[t_ex['tipo'] != 'exacta', ['V', 'A', 'D']] = np.nan
    vad_ex, _ = vad_peliculas(df_genoma, t_ex)
    print(f"Léxico: {INFO_LEXICO.get('filas_en_el_archivo')} filas en el archivo, {INFO_LEXICO.get('terminos_unicos_retenidos')} términos únicos retenidos "
          f"({INFO_LEXICO.get('filas_descartadas_por_repetidas')} descartadas por repetidas tras pasar a minúsculas)")
    pd.Series(INFO_LEXICO).to_csv(f'{CARPETA_SALIDA}/lexico_conteo.csv', header=['valor'])
    # Sensibilidad del VAD de las películas a las coincidencias parciales: correlación lineal (Pearson), de rangos (Spearman, Kendall)
    # y coincidencia de los extremos (las N películas con valores más altos y más bajos), con todas las películas y con las candidatas.
    from scipy.stats import spearmanr, kendalltau
    cnt_tmp = np.bincount(train['m'], minlength=n_pel)
    ord_tmp = np.argsort(-cnt_tmp)[:2000]; cand_tmp = ord_tmp[cnt_tmp[ord_tmp] >= MIN_VOTOS_REC]
    N_EXT = _cfg.N_EXTREMOS_VAD
    def _extremos(v, w, n):
        ov, ow = np.argsort(v), np.argsort(w)
        return len(set(ov[-n:]) & set(ow[-n:]))/n, len(set(ov[:n]) & set(ow[:n]))/n
    filas_s = []
    for j, dim in enumerate(['V', 'A', 'D']):
        for conj, idx in (('todas las películas', np.arange(n_pel)), ('candidatas del recomendador', cand_tmp)):
            x, y = vad[idx, j], vad_ex[idx, j]
            alto, bajo = _extremos(x, y, min(N_EXT, idx.size//2))
            filas_s.append({'dimension': dim, 'conjunto': conj, 'peliculas': int(idx.size),
                            'pearson': float(np.corrcoef(x, y)[0, 1]), 'spearman': float(spearmanr(x, y)[0]),
                            'kendall_tau': float(kendalltau(x, y)[0]), f'coincidencia_top{N_EXT}_mas_altas': alto,
                            f'coincidencia_top{N_EXT}_mas_bajas': bajo})
    sens = pd.DataFrame(filas_s)
    print('Sensibilidad del VAD de película a las etiquetas parciales (completo vs. solo exactas):')
    print(sens.round(3).to_string(index=False))
    sens.to_csv(f'{CARPETA_SALIDA}/sensibilidad_solo_exactas.csv', index=False)
    print(f'Masa de relevancia cubierta por película (peso relevancia^{VAD_POTENCIA:g}): '
          f'media {masa.mean():.1%} | percentil 10 {np.percentile(masa, 10):.1%} | mínimo {masa.min():.1%}')
    print('VAD de las películas (escala del léxico): promedio', np.round(vad.mean(axis=0), 3),
          '| desviación', np.round(vad.std(axis=0), 3))
    print('Correlación entre V, A y D:'); print(np.round(np.corrcoef(vad.T), 2))
    vad_z = estandarizar(vad)
    vad_n = np.clip(vad_z, -3, 3)/3                       # entradas del perceptrón en [-1, 1]
    X_vad = pd.DataFrame(vad_z, index=df_genoma.index, columns=['V', 'A', 'D'])   # entrada del SOM de B
    vad_ex_z = estandarizar(vad_ex)                      # igual, pero con el VAD calculado solo con etiquetas exactas
    vad_ex_n = np.clip(vad_ex_z, -3, 3)/3
    X_vad_ex = pd.DataFrame(vad_ex_z, index=df_genoma.index, columns=['V', 'A', 'D'])

    # ---------------- Referencias independientes del modelo ----------------
    prueba = cm.seleccionar_prueba(test).reset_index(drop=True)
    real = prueba['rating'].to_numpy()
    media_global = train['rating'].mean()
    cnt_pel = np.bincount(train['m'], minlength=n_pel)
    media_pel = np.where(cnt_pel > 0, np.bincount(train['m'], weights=train['rating'], minlength=n_pel)/np.maximum(cnt_pel, 1), media_global)
    cnt_u = np.bincount(train['u'], minlength=n_usr)
    media_u = np.bincount(train['u'], weights=train['rating'], minlength=n_usr)/np.maximum(cnt_u, 1)
    rng_ref = np.random.RandomState(SEMILLA)
    base_rmse = {'media película': rmse(real, media_pel[prueba['m'].to_numpy()]),
                 'media usuario': rmse(real, media_u[prueba['u'].to_numpy()]),
                 'azar': rmse(real, rng_ref.choice(np.unique(train['rating']), size=real.size))}
    ord_pop = np.argsort(-cnt_pel)[:2000]
    candidatas = ord_pop[cnt_pel[ord_pop] >= MIN_VOTOS_REC]

    # ---------------- Modelos ----------------
    espec = {'A': ('genoma', False), 'B': ('vad', False), 'B+': ('vad', True)}
    if INCLUIR_CONTROL:
        espec['A+VAD'] = ('genoma', True)
    if INCLUIR_SENSIBILIDAD:
        espec['B(ex)'] = ('vad_ex', False); espec['A+VAD(ex)'] = ('genoma', True)
    entradas_som = {'genoma': df_genoma, 'vad': X_vad, 'vad_ex': X_vad_ex}
    vad_de = {'A+VAD(ex)': vad_ex_n}                     # fuente de VAD de cada modelo con extras (por omisión, el VAD completo)
    resultados, mapas_semilla0 = [], {}
    for semilla in SEMILLAS:
        print(f'\n########## SEMILLA {semilla} ##########')
        cache_mapa = {}
        for clave, (tipo_som, extras) in espec.items():
            print(f'===== MODELO {NOMBRES[clave]} =====')
            if tipo_som not in cache_mapa:
                cache_mapa[tipo_som] = preparar_mapa(entradas_som[tipo_som], train, n_usr, semilla)
            mapa = cache_mapa[tipo_som]
            print(f'Neuronas con películas: {mapa["neuronas_usadas"]}/{cm.ANCHO_MAPA*cm.ALTO_MAPA} | épocas SOM: {mapa["epocas_som"]} '
                  f'| usuarios por segmento: {np.bincount(mapa["clases"])[1:]}')
            vad_modelo = vad_de.get(clave, vad_n)
            pref = preferencia_afectiva(train, vad_modelo, mapa['media'], n_usr) if extras else None
            r = entrenar_y_evaluar(clave, mapa, vad_modelo if extras else None, pref, train, test, prueba,
                       cnt_pel, semilla, ids_pel)  # ADD: ids_pel parameter!
            r['mapa'] = mapa
            h = r['topk']['Perceptrón (CineMap)']
            print(f'RMSE ocultas: {rmse(real, r["pred"]):.4f} | HitRate@{TOP_K}: {h["HitRate@%d" % TOP_K]:.3f} | '
                  f'Precisión@{TOP_K}: {h["Precision@%d" % TOP_K]:.3f} | entradas: {r["n_entradas"]}')
            resultados.append(r)
        if semilla == SEMILLAS[0]:
            mapas_semilla0 = dict(cache_mapa)

    # ---------------- Resumen (media ± sd entre semillas) ----------------
    print('\n===== RESUMEN ENTRE SEMILLAS =====')
    claves = list(espec.keys())
    filas = []
    for c in claves:
        rs = [r for r in resultados if r['clave'] == c]
        rm = [rmse(real, r['pred']) for r in rs]
        hr = [r['topk']['Perceptrón (CineMap)']['HitRate@%d' % TOP_K] for r in rs]
        pr = [r['topk']['Perceptrón (CineMap)']['Precision@%d' % TOP_K] for r in rs]
        filas.append({'modelo': c, 'descripcion': NOMBRES[c], 'entradas': rs[0]['n_entradas'], 'n_semillas': len(rs),
                      'RMSE': np.mean(rm), 'RMSE_sd': np.std(rm), 'HitRate@5': np.mean(hr), 'HitRate@5_sd': np.std(hr),
                      'Precision@5': np.mean(pr), 'Precision@5_sd': np.std(pr),
                      'NDCG@5_catalogo': np.mean([r['topk_catalogo']['Perceptrón (CineMap)']['NDCG@5'] for r in rs]),
                      'Recall@5_catalogo': np.mean([r['topk_catalogo']['Perceptrón (CineMap)']['Recall@5'] for r in rs])})
    tabla = pd.DataFrame(filas).set_index('modelo')
    pop = [r['topk']['Más votadas'] for r in resultados if r['clave'] == claves[0]]
    azr = [r['topk']['Azar'] for r in resultados if r['clave'] == claves[0]]
    base = {'rmse': {'media película': base_rmse['media película'], 'media usuario': base_rmse['media usuario']},
            'hit': {'más votadas': np.mean([p['HitRate@%d' % TOP_K] for p in pop]), 'azar': np.mean([p['HitRate@%d' % TOP_K] for p in azr])},
            'prec': {'más votadas': np.mean([p['Precision@%d' % TOP_K] for p in pop]), 'azar': np.mean([p['Precision@%d' % TOP_K] for p in azr])}}
    print(tabla.round(4).to_string())
    print('Referencias RMSE:', {k: round(v, 4) for k, v in base_rmse.items()})
    print(f'Referencias Top-{TOP_K}: más votadas HitRate {base["hit"]["más votadas"]:.3f} / Prec {base["prec"]["más votadas"]:.3f} | '
          f'azar HitRate {base["hit"]["azar"]:.3f} / Prec {base["prec"]["azar"]:.3f}')
    n_ev = len(resultados[0]['usuarios_eval']); p = tabla['HitRate@5'].mean()
    print(f'Error estándar binomial del Hit Rate con {n_ev} usuarios: ±{np.sqrt(p*(1-p)/n_ev):.3f} '
          f'(diferencias menores a ~2 veces esto no son concluyentes)')
    tabla.to_csv(f'{CARPETA_SALIDA}/comparacion_modelos.csv')

    # ---------------- Comparación pareada por usuario ----------------
    print('\n===== COMPARACIÓN PAREADA (RMSE por usuario, mismas calificaciones ocultas) =====')
    rng_b = np.random.RandomState(SEMILLA)
    u_pr = prueba['u'].to_numpy()
    # Estimando de la tabla pareada: para cada usuario y cada semilla, RMSE del usuario = raíz del error cuadrático medio de SUS
    # calificaciones ocultas; diferencia entre los dos modelos (misma semilla); promedio de esa diferencia entre semillas;
    # el IC es un bootstrap sobre usuarios. Cada usuario pesa igual, sin importar cuántas calificaciones ocultas tenga.
    # Es distinto de la diferencia entre los RMSE agregados de la tabla principal (todas las calificaciones juntas, así que
    # los usuarios con más calificaciones pesan más): ambos se muestran.
    def _rmse_usr(r):
        return np.sqrt(pd.Series((r['pred'] - real)**2).groupby(u_pr).mean())
    def _por_semilla(c, sem):
        return [r for r in resultados if r['clave'] == c and r['semilla'] == sem][0]
    pares = [(x, y) for x, y in [('B', 'A'), ('B+', 'A'), ('B+', 'B'), ('A+VAD', 'A'), ('B+', 'A+VAD'),
                                 ('B(ex)', 'B'), ('A+VAD(ex)', 'A+VAD')] if x in claves and y in claves]
    filas = []
    for x, y in pares:
        dif_s = [(_rmse_usr(_por_semilla(x, sem)) - _rmse_usr(_por_semilla(y, sem))) for sem in SEMILLAS]
        dif = pd.concat(dif_s, axis=1).mean(axis=1).to_numpy()
        agregada = float(np.mean([rmse(real, _por_semilla(x, sem)['pred']) - rmse(real, _por_semilla(y, sem)['pred']) for sem in SEMILLAS]))
        m, lo, hi, p, n_cl = inferencia_pareada(dif, rng_b)
        filas.append({'comparacion': f'{x} - {y}', 'dif_RMSE_por_usuario_media': m, 'IC95_inf': lo, 'IC95_sup': hi,
                      'p_permutacion': p, 'usuarios': n_cl, 'dif_RMSE_agregado_media_semillas': agregada})
    pareada = pd.DataFrame(filas)
    pareada['p_Holm'] = holm(pareada['p_permutacion'])          # familia = todas las comparaciones de esta tabla
    pareada['veredicto'] = [('sin diferencia clara tras corregir por comparaciones múltiples' if ph >= 0.05 else
                             (f'{c.split(" - ")[0]} mejor' if d < 0 else f'{c.split(" - ")[1]} mejor'))
                            for c, d, ph in zip(pareada['comparacion'], pareada['dif_RMSE_por_usuario_media'], pareada['p_Holm'])]
    print('(diferencia de RMSE; negativa = el primer modelo predice mejor. "por_usuario" = promedio de las diferencias de RMSE de cada usuario; '
          '"agregado" = diferencia entre los RMSE de todas las calificaciones juntas, promedio entre semillas)')
    print(pareada.round(4).to_string(index=False))
    pareada.to_csv(f'{CARPETA_SALIDA}/comparacion_pareada.csv', index=False)

    # ---------------- Comparación pareada en métricas de ranking ----------------
    print('\n===== COMPARACIÓN PAREADA EN RANKING (por usuario; mismas listas de usuarios en cada semilla) =====')
    filas = []
    for modo, clave_reg in (('muestra', 'reg_muestra'), ('operativo', 'reg_operativo'), ('catalogo', 'reg_catalogo')):
        for metrica in ('HitRate', 'NDCG'):
            bloque = []
            for x, y in pares:
                difs, ids = [], []
                for sem in SEMILLAS:
                    rx, ry = _por_semilla(x, sem), _por_semilla(y, sem)
                    assert list(rx['usuarios_eval']) == list(ry['usuarios_eval']), 'los modelos deben evaluarse sobre los mismos usuarios'
                    difs.append(np.asarray(rx[clave_reg]['Perceptrón (CineMap)'][metrica], dtype=float)
                                - np.asarray(ry[clave_reg]['Perceptrón (CineMap)'][metrica], dtype=float))
                    ids.append(np.asarray(rx['usuarios_eval']))
                dif = np.concatenate(difs)       # observaciones usuario-semilla; un mismo usuario puede salir en varias semillas
                m, lo, hi, p, n_cl = inferencia_pareada(dif, rng_b, ids=np.concatenate(ids))   # cluster = usuario
                filas.append({'modo': modo, 'metrica': f'{metrica}@{TOP_K}', 'comparacion': f'{x} - {y}', 'dif_media': m,
                              'IC95_inf': lo, 'IC95_sup': hi, 'p_permutacion': p, 'observaciones': dif.size, 'usuarios_unicos': n_cl})
    par_rank = pd.DataFrame(filas)
    par_rank['p_Holm'] = np.nan
    for (modo, metrica), g in par_rank.groupby(['modo', 'metrica']):      # familia = las comparaciones de cada modo y métrica
        par_rank.loc[g.index, 'p_Holm'] = holm(g['p_permutacion'])
    print('(diferencia de la métrica; positiva = el primer modelo recomienda mejor)')
    print(par_rank.round(4).to_string(index=False))
    par_rank.to_csv(f'{CARPETA_SALIDA}/comparacion_pareada_ranking.csv', index=False)

    # ---------------- Todas las métricas de ranking por modelo y modo (media entre semillas) ----------------
    filas = []
    for c in claves:
        for modo, k in (('muestra', 'topk'), ('operativo', 'topk_operativo'), ('catalogo', 'topk_catalogo')):
            for met in ('Perceptrón (CineMap)', 'Más votadas', 'Mejor media suavizada', 'Azar'):
                if c != claves[0] and met != 'Perceptrón (CineMap)':
                    continue            # las referencias no dependen del modelo: se reportan una vez
                vals = [r[k][met] for r in resultados if r['clave'] == c and met in r[k]]   # los modelos de esta extensión no traen media suavizada
                if not vals:
                    continue
                f = {'modelo': c if met == 'Perceptrón (CineMap)' else 'referencia', 'metodo': met, 'modo': modo}
                for col in vals[0]:
                    f[col] = float(np.mean([v[col] for v in vals]))
                filas.append(f)
    pd.DataFrame(filas).to_csv(f'{CARPETA_SALIDA}/metricas_completas.csv', index=False)

    # ---------------- ¿Recomiendan lo mismo? ----------------
    print('\n===== SOLAPE DE LAS LISTAS TOP-5 (semilla %d) =====' % SEMILLAS[0])
    r0 = {r['clave']: r for r in resultados if r['semilla'] == SEMILLAS[0]}
    vistas = {u: g['m'].to_numpy() for u, g in train.groupby('u')}
    usuarios = r0[claves[0]]['usuarios_eval'][:N_SOLAPE]
    tops = {c: top_usuarios(r0[c]['modelo'], usuarios, vistas, candidatas) for c in claves}
    filas = []
    for i, x in enumerate(claves):
        for y in claves[i+1:]:
            jac = [len(set(tops[x][u]) & set(tops[y][u]))/len(set(tops[x][u]) | set(tops[y][u])) for u in usuarios]
            comunes = [len(set(tops[x][u]) & set(tops[y][u])) for u in usuarios]
            filas.append({'par': f'{x} vs {y}', 'jaccard_medio': np.mean(jac), 'peliculas_en_comun_de_5': np.mean(comunes)})
    solape = pd.DataFrame(filas)
    print(solape.round(3).to_string(index=False))
    solape.to_csv(f'{CARPETA_SALIDA}/solape_top5.csv', index=False)

    # ---------------- ¿Qué tono emocional recomienda cada modelo? ----------------
    print('\n===== PERFIL VAD DE LO RECOMENDADO (escala del léxico; promedio del Top-5) =====')
    fila_cand = {'candidatas (referencia)': vad[candidatas].mean(axis=0)}
    for c in claves:
        fila_cand[NOMBRES[c]] = vad[np.concatenate([tops[c][u] for u in usuarios])].mean(axis=0)
    perfil_vad = pd.DataFrame(fila_cand, index=['Valencia', 'Activación', 'Dominancia']).T
    print(perfil_vad.round(4).to_string())
    perfil_vad.to_csv(f'{CARPETA_SALIDA}/perfil_vad_recomendaciones.csv')

    # ---------------- Ejemplo de un usuario ----------------
    u_demo = int(usuarios[0])
    print(f'\n===== EJEMPLO: TOP-5 PARA EL USUARIO {u_demo} =====')
    ej = []
    for c in claves:
        for pos, m in enumerate(tops[c][u_demo], 1):
            ej.append({'modelo': c, 'posicion': pos, 'movieId': int(ids_pel[m]),
                       'titulo': peliculas.loc[ids_pel[m], 'title'],
                       'V': round(float(vad[m, 0]), 3), 'A': round(float(vad[m, 1]), 3), 'D': round(float(vad[m, 2]), 3)})
    ej = pd.DataFrame(ej)
    print(ej.to_string(index=False))
    ej.to_csv(f'{CARPETA_SALIDA}/recomendaciones_ejemplo.csv', index=False)

    # ---------------- Figuras ----------------
    graficar_mapas_vad(mapas_semilla0, vad_z, f'{CARPETA_SALIDA}/mapa_vad.png')
    graficar_comparacion(tabla.loc[[c for c in PRINCIPALES if c in tabla.index]], base, f'{CARPETA_SALIDA}/comparacion_modelos.png')
    pd.DataFrame([{'modelo': r['clave'], 'semilla': r['semilla'], **r['mapa']['calidad_som']} for r in resultados]
                 ).to_csv(f'{CARPETA_SALIDA}/calidad_som_por_modelo.csv', index=False)

    print(f'\nTiempo total: {(time.time()-t0)/60:.1f} min')
    return tabla, pareada, solape, perfil_vad

if __name__ == '__main__':
    principal()

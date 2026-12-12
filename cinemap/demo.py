# -*- coding: utf-8 -*-
"""
Demo interactiva de CineMap (Gradio). La interfaz está en inglés; el código, en español.

Dos formas de pedir recomendaciones, que se pueden combinar:

1. Gusto: el usuario busca películas escribiendo su título (con coincidencias mientras escribe) y dice si las
   amó (5), le gustaron (4) o, entre unas sugerencias populares, cuáles no le gustaron (2). El sistema calcula su
   perfil sobre el mapa de Kohonen, lo asigna a un segmento (K-medias) y el perceptrón estima la calificación
   de las películas que no ha visto.
2. Estado de ánimo: el usuario elige palabras ("calm", "excited"...). Cada palabra tiene un valor VAD en el léxico
   NRC; se promedian y se buscan las películas cuyo VAD (calculado a partir de las etiquetas del genoma) sea más
   cercano. Si se usan ambas, la puntuación combina la calificación estimada y la cercanía al ánimo.

La primera vez entrena el modelo (descarga MovieLens 25M si hace falta) y lo guarda en CARPETA_MODELO. El léxico NRC
VAD se descarga del sitio del NRC (no se redistribuye); si no se puede descargar, la demo funciona sin la parte de ánimo.
"""
import os
import pickle
import ssl
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import config as cfg
from . import nucleo as cm

ARCHIVO_MODELO = os.path.join(cfg.CARPETA_MODELO, 'modelo_demo_v3.pkl')
CALIF_AMO, CALIF_GUSTO, CALIF_NO_GUSTO = 5.0, 4.0, 2.0
MIN_CALIFICADAS = 2      # mínimo técnico: con una sola película (o un solo nivel) todas las calificaciones centradas valen 0
RECOMENDADAS = 5         # sugerido en la interfaz: con más películas el perfil tiene más zonas con información
MAX_CALIFICADAS = 30     # tope de la interfaz (películas que gustaron + que no gustaron)
PALABRAS_ANIMO = ['happy', 'joyful', 'excited', 'energetic', 'hopeful', 'confident', 'calm', 'relaxed', 'content',
                  'romantic', 'nostalgic', 'curious', 'playful', 'bored', 'tired', 'lonely', 'sad', 'melancholy',
                  'anxious', 'tense', 'afraid', 'angry', 'stressed', 'overwhelmed']
# Los valores del léxico no se guardan en el repositorio: solo la lista de palabras candidatas (las que no estén en el
# léxico descargado se omiten) y, en el caché local, el percentil de cada una.


# ----------------------------------------------------------------------------------------------
# Léxico NRC VAD (descarga opcional) y VAD de las películas candidatas
# ----------------------------------------------------------------------------------------------
def _descargar_como_navegador(url, destino):
    """Descarga `url` enviando un User-Agent de navegador: el sitio del NRC responde 406 al de Python (urllib)."""
    try:
        import certifi
        contexto = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        contexto = ssl.create_default_context()
    peticion = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
                      'Chrome/124.0 Safari/537.36',
        'Accept': 'application/zip,application/octet-stream,*/*'})
    try:
        with urllib.request.urlopen(peticion, context=contexto, timeout=60) as resp, open(destino, 'wb') as f:
            while True:
                bloque = resp.read(1 << 20)
                if not bloque:
                    break
                f.write(bloque)
    except Exception:
        if os.path.exists(destino):
            os.remove(destino)
        raise


ERROR_LEXICO = ''          # último motivo por el que no se pudo obtener el léxico (se muestra en la interfaz)


def asegurar_lexico():
    """Descarga el léxico NRC VAD si no existe. Regresa True si queda disponible; nunca lanza excepciones."""
    global ERROR_LEXICO
    if os.path.exists(cfg.RUTA_LEXICO):
        return True
    carpeta = os.path.dirname(cfg.RUTA_LEXICO)
    zip_local = os.path.join(carpeta, 'NRC-VAD-Lexicon-v2.1.zip')
    urls = [cfg.URL_LEXICO]
    alterna = cfg.URL_LEXICO.replace('://', '://www.') if '://www.' not in cfg.URL_LEXICO else cfg.URL_LEXICO.replace('://www.', '://')
    urls.append(alterna)
    os.makedirs(carpeta, exist_ok=True)
    errores = []
    for url in urls:
        try:
            print(f'Descargando el léxico NRC VAD desde {url} ...')
            _descargar_como_navegador(url, zip_local)
            with zipfile.ZipFile(zip_local) as z:
                nombre = next((n for n in z.namelist() if os.path.basename(n) == 'NRC-VAD-Lexicon-v2.1.txt'), None)
                if nombre is None:       # respaldo: el primer .txt cuya primera línea tenga las columnas del léxico
                    for n in z.namelist():
                        if n.endswith('.txt'):
                            enc = z.read(n)[:300].decode('utf-8', 'ignore').lower()
                            if 'term' in enc and 'valence' in enc:
                                nombre = n
                                break
                if nombre is None:
                    raise FileNotFoundError('el zip no contiene el léxico esperado: ' + ', '.join(z.namelist()[:8]))
                with open(cfg.RUTA_LEXICO, 'wb') as f:
                    f.write(z.read(nombre))
            os.remove(zip_local)
            ERROR_LEXICO = ''
            return True
        except Exception as e:           # sin red, URL cambiada, zip distinto, etc.
            errores.append(f'{url} -> {type(e).__name__}: {e}')
            ERROR_LEXICO = ' | '.join(errores)
            print(f'Aviso: no se pudo obtener el léxico NRC VAD ({errores[-1]}).')
    return False


def calcular_vad_demo(df_genoma, modelo):
    """VAD de las películas candidatas (3 números por película) y percentil de cada palabra de ánimo en el léxico."""
    from . import vad as vd
    lexico = vd.cargar_lexico()
    etiquetas = vd.buscar_etiquetas().sort_values('tagId').reset_index(drop=True)
    tabla_vad = vd.vad_etiquetas(etiquetas, lexico)
    vad_pel, masa = vd.vad_peliculas(df_genoma, tabla_vad)
    cand = modelo['candidatas']
    todos = np.array(list(lexico.values()))
    ordenados = np.sort(todos, axis=0)
    palabras = {}
    for w in PALABRAS_ANIMO:
        if w in lexico:
            palabras[w] = np.array([np.searchsorted(ordenados[:, j], lexico[w][j], side='right')/len(todos)
                                    for j in range(3)])
    return {'vad_cand': vad_pel[cand], 'masa_cand': masa[cand], 'masa_min': float(np.percentile(masa[cand], 25)),
            'palabras': palabras}


def zonas_por_genero(neurona_pel, generos, n_neu):
    """Género más sobrerrepresentado en cada neurona (igual que la Figura 1 del reporte). Regresa (zonas, top)."""
    top = generos.sum().sort_values(ascending=False).index[:8].to_list()
    g = generos[top].to_numpy(dtype=float)
    frec = g.mean(axis=0)
    etiquetas = []
    for n in range(n_neu):
        en = neurona_pel == n
        etiquetas.append(top[int(np.argmax(g[en].mean(axis=0)/frec))] if en.sum() else 'no movies')
    return etiquetas, top


def cargar_o_entrenar(forzar=False):
    """Regresa el paquete de la demo (modelo, películas candidatas, zonas, VAD). Usa el caché si existe."""
    if os.path.exists(ARCHIVO_MODELO) and not forzar:
        with open(ARCHIVO_MODELO, 'rb') as f:
            paquete = pickle.load(f)
        if paquete['vad'] is None and asegurar_lexico():     # el caché se hizo sin léxico y ahora sí está disponible
            return cargar_o_entrenar(forzar=True)
        return paquete
    res = cm.ejecutar(rapido=True)
    modelo = res['modelo']
    zonas, top = zonas_por_genero(modelo['neurona_pel'], res['generos'], cfg.ANCHO_MAPA*cfg.ALTO_MAPA)
    ids_cand = modelo['ids_pel'][modelo['candidatas']]
    peliculas = res['peliculas'].loc[ids_cand, ['title', 'genres']].copy()
    vad = None
    if asegurar_lexico():
        try:
            vad = calcular_vad_demo(res['df_genoma'], modelo)
        except Exception as e:
            global ERROR_LEXICO
            ERROR_LEXICO = f'VAD computation failed - {type(e).__name__}: {e}'
            print(f'Aviso: no se pudo calcular el VAD de las películas ({e}).')
    titulos = peliculas['title'].tolist()
    paquete = {'modelo': modelo, 'peliculas': peliculas, 'zonas': zonas, 'generos_top': top, 'vad': vad,
               'titulos': titulos, 'titulo_a_id': {t: int(i) for i, t in zip(peliculas.index, titulos)}}
    os.makedirs(cfg.CARPETA_MODELO, exist_ok=True)
    with open(ARCHIVO_MODELO, 'wb') as f:
        pickle.dump(paquete, f)
    return paquete


# ----------------------------------------------------------------------------------------------
# Búsqueda de títulos y sugerencias
# ----------------------------------------------------------------------------------------------
def buscar_titulos(paquete, texto, maximo=50):
    """Títulos que contienen todas las palabras escritas (sin importar el orden). Los más votados primero."""
    palabras = [p for p in ''.join(c if c.isalnum() or c.isspace() else ' ' for c in texto.lower()).split() if p]
    if not texto or len(texto.strip()) < 2 or not palabras:
        return []
    res = []
    for t in paquete['titulos']:       # ya vienen ordenados por número de votos
        bajo = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in t.lower())
        if all(p in bajo for p in palabras):
            res.append(t)
            if len(res) == maximo:
                break
    return res


def sugerir_no_gusto(paquete, excluir, rng, n=10):
    """Películas muy conocidas de zonas distintas del mapa: es más fácil reconocer lo que no gustó que recordarlo."""
    modelo, zonas = paquete['modelo'], paquete['zonas']
    ids_pel = modelo['ids_pel']
    grupos = {}
    for pos in modelo['candidatas'][:300]:
        t = paquete['peliculas'].loc[int(ids_pel[pos]), 'title']
        if t not in excluir:
            grupos.setdefault(zonas[int(modelo['neurona_pel'][pos])], []).append(t)
    for g in grupos.values():
        rng.shuffle(g)
    claves = list(grupos)
    rng.shuffle(claves)
    elegidas = []
    while len(elegidas) < n and any(grupos.values()):
        for c in claves:
            if grupos[c] and len(elegidas) < n:
                elegidas.append(grupos[c].pop(0))
    return elegidas


# ----------------------------------------------------------------------------------------------
# Recomendación
# ----------------------------------------------------------------------------------------------
def estimar_candidatas(modelo, calif):
    """Calificación estimada de las candidatas no vistas. calif = {movieId: estrellas}.
    Regresa (segmento, posiciones de las candidatas, calificaciones estimadas, perfil del usuario en el mapa)."""
    ids_pel = modelo['ids_pel']
    ids = np.array([i for i in calif if i in set(ids_pel)])
    m_vistas = np.searchsorted(ids_pel, ids)
    r = np.array([calif[i] for i in ids], dtype=float)
    perfil, conteo, media = cm.perfil_usuarios(np.zeros(ids.size, dtype=int), m_vistas, r, 1,
                                               modelo['neurona_pel'], modelo['n_neuronas'])
    perfil = np.clip(perfil/2.0, -1, 1)
    clases, _ = cm.clase(modelo['centros'], pd.DataFrame(perfil))
    perfil_c = cm.completar_perfil(perfil, conteo, modelo['centros'], clases)
    cand = modelo['candidatas']
    cand = cand[~np.isin(cand, m_vistas)]
    X = cm.construir_caracteristicas(perfil_c, clases, media, np.zeros(cand.size, dtype=int), cand,
                                     modelo['neurona_pel'], modelo['k'])
    est = cm.predecir_calificacion(X, modelo['w_h'], modelo['w_o'])
    return int(clases[0]), cand, est, perfil[0]


def _z(x, validos):
    """Estandariza x usando solo las posiciones válidas."""
    mu, sd = x[validos].mean(), max(x[validos].std(), 1e-12)
    return (x - mu)/sd


def palabras_disponibles(paquete):
    return [w for w in PALABRAS_ANIMO if paquete['vad'] is not None and w in paquete['vad']['palabras']]


def evaluar_gusto(picks, no_gusto):
    """
    Revisa si las películas dadas bastan para calcular el perfil de gusto.
    picks = {título: estrellas} (amó/gustó); no_gusto = lista de títulos que no gustaron.
    Regresa {'estado': 'vacio' | 'incompleto' | 'listo', 'n', 'mensaje', 'aviso_no_gusto'}.
    """
    calif = dict(picks)
    calif.update({t: CALIF_NO_GUSTO for t in no_gusto if t not in picks})
    n, niveles_picks = len(calif), set(picks.values())
    if not picks:
        aviso = 'Optional. Add the movies you liked first.'
    elif len(niveles_picks) >= 2:
        aviso = ('Optional: you already have two rating levels. Movies you did not like add extra information: '
                 'they push down the zones of the map those movies belong to.')
    elif no_gusto:
        aviso = 'Done: the movies you ticked give your picks the second rating level the profile needs.'
    else:
        aviso = ('**Required in your case:** all your picks have the same rating, so tick at least one movie '
                 'you did not like below (or change some picks to the other level).')
    if n == 0:
        return {'estado': 'vacio', 'n': 0, 'mensaje': '', 'aviso_no_gusto': aviso}
    if n < MIN_CALIFICADAS:
        return {'estado': 'incompleto', 'n': n, 'aviso_no_gusto': aviso,
                'mensaje': f'Add at least {MIN_CALIFICADAS} movies in total (you have {n}).'}
    if len(set(calif.values())) < 2:
        nivel = 'Loved it' if CALIF_AMO in niveles_picks else 'Liked it'
        return {'estado': 'incompleto', 'n': n, 'aviso_no_gusto': aviso,
                'mensaje': (f'All your picks are "{nivel}". The profile is built from how much you liked each movie '
                            'compared with your own average, so it needs two different levels: rate some picks '
                            '"Loved it" and others "Liked it", or tick a movie you did not like.')}
    consejo = '' if n >= RECOMENDADAS else f' Tip: {RECOMENDADAS} or more movies give the model more to work with.'
    return {'estado': 'listo', 'n': n, 'aviso_no_gusto': aviso, 'mensaje': f'Taste profile ready ({n} movies).' + consejo}


def estado_interfaz(picks, no_gusto, animos, hay_animo):
    """Decide si se puede recomendar y qué decirle al usuario. Regresa {'puede', 'ambos', 'mensaje', 'aviso_no_gusto'}."""
    g = evaluar_gusto(picks, no_gusto)
    tiene_animo = hay_animo and len(animos) > 0
    base = {'aviso_no_gusto': g['aviso_no_gusto'], 'ambos': False, 'puede': False}
    if g['estado'] == 'incompleto':
        salida = ' Or clear your picks to use your mood only.' if tiene_animo else ''
        return {**base, 'mensaje': 'Your taste section is incomplete: ' + g['mensaje'] + salida}
    if g['estado'] == 'listo' and tiene_animo:
        return {**base, 'puede': True, 'ambos': True,
                'mensaje': g['mensaje'] + ' You are using mood and taste: set the slider above.'}
    if g['estado'] == 'listo':
        return {**base, 'puede': True, 'mensaje': g['mensaje'] + ' Using taste only.' +
                (' Choose mood words to use both.' if hay_animo else '')}
    if tiene_animo:
        return {**base, 'puede': True, 'mensaje': 'Using mood only. Add movies in the taste section to personalize it (optional).'}
    return {**base, 'mensaje': ('Choose how you feel today to get recommendations.' if hay_animo
                                else 'Add movies you liked to get recommendations.')}


def recomendar(paquete, calif_titulos, animos=None, peso_animo=0.5, top=cfg.TOP_K):
    """
    calif_titulos = {título: estrellas}; animos = lista de palabras de ánimo; peso_animo en [0, 1].
    Regresa un diccionario con la tabla, el modo usado y los datos para las figuras.
    Lanza ValueError con un mensaje claro si no hay información suficiente.
    """
    modelo, peliculas, t2id = paquete['modelo'], paquete['peliculas'], paquete['titulo_a_id']
    animos = [w for w in (animos or []) if paquete['vad'] is not None and w in paquete['vad']['palabras']]
    desconocidas = [t for t in calif_titulos if t not in t2id]
    if desconocidas:
        raise ValueError(f'Unknown movie title: {desconocidas[0]}. Pick titles from the list of matches.')
    if len(calif_titulos) > MAX_CALIFICADAS:
        raise ValueError(f'Please use at most {MAX_CALIFICADAS} movies in total.')
    g = evaluar_gusto({t: r for t, r in calif_titulos.items() if r != CALIF_NO_GUSTO},
                      [t for t, r in calif_titulos.items() if r == CALIF_NO_GUSTO])
    if g['estado'] == 'incompleto':
        raise ValueError(g['mensaje'])
    usar_gusto = g['estado'] == 'listo'
    usar_animo = len(animos) > 0
    if not usar_gusto and not usar_animo:
        raise ValueError('Choose how you feel today or add movies you liked.')

    ids_pel = modelo['ids_pel']
    vistas = np.searchsorted(ids_pel, [t2id[t] for t in calif_titulos]) if calif_titulos else np.array([], dtype=int)
    if usar_gusto:
        segmento, cand, est, perfil = estimar_candidatas(modelo, {t2id[t]: r for t, r in calif_titulos.items()})
    else:
        segmento, perfil, est = None, None, None
        cand = modelo['candidatas'][~np.isin(modelo['candidatas'], vistas)]
    fila = {int(c): j for j, c in enumerate(modelo['candidatas'])}
    filas = np.array([fila[int(c)] for c in cand])
    validos = np.ones(cand.size, dtype=bool)

    animo = None
    if usar_animo:
        vad = paquete['vad']
        todo = vad['vad_cand']
        mu, sd = todo.mean(axis=0), np.maximum(todo.std(axis=0), 1e-12)
        p = np.mean([vad['palabras'][w] for w in animos], axis=0)         # percentil medio de las palabras elegidas
        objetivo = np.array([np.quantile(todo[:, j], p[j]) for j in range(3)])   # VAD de película en ese percentil
        z_obj = (objetivo - mu)/sd
        z_cand = (todo[filas] - mu)/sd
        dist = np.linalg.norm(z_cand - z_obj, axis=1)
        validos = vad['masa_cand'][filas] >= vad['masa_min']               # VAD poco confiable si casi no hay etiquetas cubiertas
        animo = {'z_obj': z_obj, 'z_todo': (todo - mu)/sd, 'dist': dist, 'palabras': animos}

    if usar_gusto and usar_animo:
        w = peso_animo
        puntaje = (1 - w)*_z(est, validos) + w*(-_z(dist, validos))
        modo = f'taste + mood (mood weight {w:.2f})'
    elif usar_gusto:
        puntaje, modo = est.copy(), 'taste only'
    else:
        puntaje, modo = -dist, 'mood only'
    puntaje = np.where(validos, puntaje, -np.inf)
    # Empates (películas de una misma neurona tienen la misma estimación): al azar con semilla fija, igual que en la evaluación.
    orden = cm._mejores(puntaje, top, np.random.RandomState(cfg.SEMILLA))

    ids_rec = ids_pel[cand[orden]]
    neuronas = [int(modelo['neurona_pel'][c]) for c in cand[orden]]
    tabla = pd.DataFrame({'Movie': peliculas.loc[ids_rec, 'title'].to_numpy(),
                          'Genres': peliculas.loc[ids_rec, 'genres'].str.replace('|', ', ', regex=False).to_numpy()})
    if usar_gusto:
        tabla['Estimated rating'] = np.round(est[orden], 2)
    if usar_animo:
        tabla['Mood-match percentile'] = np.round([100*float(np.mean(dist[validos] > dist[i])) for i in orden], 0).astype(int)
    tabla['Map zone (dominant genre)'] = [paquete['zonas'][n] for n in neuronas]
    if animo:
        animo['z_rec'] = animo['z_todo'][filas[orden]]
    return {'tabla': tabla, 'modo': modo, 'segmento': segmento, 'perfil': perfil, 'neuronas': neuronas, 'animo': animo}


# ----------------------------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------------------------
def _marcar(ax, neuronas):
    """Numera sobre el mapa las zonas de las películas recomendadas."""
    por_zona = {}
    for k, n in enumerate(neuronas, 1):
        por_zona.setdefault(n, []).append(str(k))
    for n, nums in por_zona.items():
        ax.text(n % cfg.ANCHO_MAPA, n//cfg.ANCHO_MAPA, '#' + (','.join(nums) if len(nums) <= 2 else nums[0] + ',…'), ha='center', va='center', fontsize=8,
                fontweight='bold', color='black', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='black', lw=0.8))


def figura_mapas(paquete, perfil, neuronas):
    """Mapa de géneros (referencia) junto al perfil del usuario; ambos con las zonas de las recomendaciones."""
    top, zonas = paquete['generos_top'], paquete['zonas']
    nombres = top + ['no movies']
    colores = {g: (plt.cm.tab10.colors[i] if i < len(top) else (0.8, 0.8, 0.8)) for i, g in enumerate(nombres)}
    mapa = np.array([nombres.index(z) for z in zonas]).reshape(cfg.ALTO_MAPA, cfg.ANCHO_MAPA)
    n_ax = 2 if perfil is not None else 1
    fig, axs = plt.subplots(1, n_ax, figsize=(4.8*n_ax + 1.0, 4.8))
    axs = np.atleast_1d(axs)
    axs[0].imshow(mapa, cmap=ListedColormap([colores[g] for g in nombres]), vmin=0, vmax=len(nombres)-1)
    for n, z in enumerate(zonas):
        axs[0].text(n % cfg.ANCHO_MAPA, n//cfg.ANCHO_MAPA, z[:3] if z != 'no movies' else '', ha='center',
                    va='center', fontsize=6, color='white')
    axs[0].set_title('Movie map (reference):\ndominant genre per zone', fontsize=9)
    axs[0].set_xlabel('#n = zone of recommended movie n', fontsize=7)
    axs[0].legend(handles=[Patch(color=colores[g], label=g) for g in top], loc='upper center',
                  bbox_to_anchor=(0.5, -0.09), ncol=4, fontsize=7, frameon=False)
    _marcar(axs[0], neuronas)
    if perfil is not None:
        im = axs[1].imshow(perfil.reshape(cfg.ALTO_MAPA, cfg.ANCHO_MAPA), cmap='coolwarm', vmin=-1, vmax=1)
        axs[1].set_title('Your profile on the same map\n(red: you like it more than your average)', fontsize=9)
        fig.colorbar(im, ax=axs[1], fraction=0.046)
        _marcar(axs[1], neuronas)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return fig


def figura_animo(animo):
    """Valencia y activación de las películas candidatas, tu estado de ánimo (estrella) y las recomendadas."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    z = animo['z_todo']
    ax.scatter(z[:, 0], z[:, 1], s=6, c='lightgray', label='candidate movies')
    ax.scatter(animo['z_rec'][:, 0], animo['z_rec'][:, 1], s=40, c='tab:red', label='recommended')
    for k, (x, y) in enumerate(animo['z_rec'][:, :2], 1):
        ax.annotate(str(k), (x, y), xytext=(4, 4), textcoords='offset points', fontsize=8, fontweight='bold')
    ax.scatter([animo['z_obj'][0]], [animo['z_obj'][1]], marker='*', s=220, c='gold', edgecolors='black',
               label='your mood', zorder=5)
    ax.axhline(0, c='gray', lw=0.5); ax.axvline(0, c='gray', lw=0.5)
    ax.set_xlabel('Valence (standardized): negative → positive')
    ax.set_ylabel('Arousal (standardized): calm → excited')
    ax.set_title('Emotional tone of the movies vs. your mood', fontsize=9)
    ax.legend(fontsize=7, loc='best')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# Interfaz
# ----------------------------------------------------------------------------------------------
ESTILO_GUIAS = '''<style>
#guia-uso, #guia-resultados {border-left: 5px solid var(--color-accent, #f97316); border-radius: var(--radius-lg, 8px);
    background: var(--background-fill-secondary, transparent);}
#guia-uso > button, #guia-resultados > button, #guia-uso .label-wrap, #guia-resultados .label-wrap {font-weight: 600; font-size: 1.05em}
</style>'''

GUIA_USO = f'''**Two ways to use CineMap (you can also combine them):**
**by mood** (pick a few words) or **by taste** (tell it some movies you have seen). The fastest try: tick one or two mood words and press **Recommend**.

1. **Mood (optional).** In step 1, tick one or more words that describe how you feel. The app looks for movies with a similar emotional tone.
2. **Taste (optional).** In step 2, first choose the rating for the next movie ("Loved it" or "Liked it"), then type at least 2 letters of a title and **click a title in the matches table** to add it. It appears under *Your picks* (untick it to remove it).
   You need at least {MIN_CALIFICADAS} movies with **two different ratings** (some "Loved it" and some "Liked it"), or tick movies you did not like in part C. {RECOMENDADAS} or more movies give better results.
3. **Did not like (optional).** In part C, tick well-known movies you have seen and did not enjoy.
4. **Mix of mood and taste.** The slider turns on only when you have chosen mood words **and** completed your taste. Left = only taste, right = only mood.
5. **Press Recommend.** The button turns on when you are ready. If it is gray, read the ⚠️ message above it: it says what is missing.
6. **Read the results** that appear below the button (a **How to read your results** guide appears right above them).

*The app does not save your choices; they are only used to compute your five recommendations.*'''

GUIA_RESULTADOS = '''**1. The table (Top-5).**
- **Estimated rating:** the stars (about 1 to 5) that the model predicts you would give the movie, based on your taste. It is an estimate, not a promise.
- **Mood-match percentile:** how close the movie's emotional tone is to your mood. 90 means it is closer than 90% of the candidate movies. It is a ranking, **not** the probability that you will like it.
- **Map zone:** the dominant genre of the group of similar movies the film belongs to (see the map below).
- The **Mode** line says what was used (taste, mood or both). **Taste segment** is the group of users with similar tastes (1 of 4) that the app matched you with; it fills in the map zones where you gave no information.

**2. The movie map (left).** The SOM (Kohonen map) arranges all the movies on an 8×8 grid so that **similar movies (by their tag genome) are in the same or neighboring squares**. Each color is the dominant genre of the square; gray squares have no movies. The label **#n** marks where recommended movie *n* lives.

**3. Your profile (right).** The same grid painted with *your* taste: **red** squares are zones you like **more than your own average**, **blue** squares are zones you like less, and **white** squares are neutral or have no information. Recommendations tend to favor zones you like more, but they also depend on each movie's estimated rating. This panel appears only when you gave taste information.

**4. The mood plot.** Each gray dot is a candidate movie placed by its emotional tone: **horizontal = valence** (negative to positive), **vertical = arousal** (calm to excited); 0 is the average movie. The **gold star** is your mood, built from your words. The numbered **red dots** are the recommended movies: **the closer to the star, the better the mood match**. (The model also uses dominance, which a 2-D plot cannot show.)

*These are heuristics from an academic project: the mapping from mood to movies has not been validated with users, so treat the results as suggestions to explore.*'''


def construir_app():
    import gradio as gr
    paquete = cargar_o_entrenar()
    hay_animo = paquete['vad'] is not None and len(palabras_disponibles(paquete)) > 0
    rng = np.random.RandomState(cfg.SEMILLA)
    NIVELES = {'Loved it (5 stars)': CALIF_AMO, 'Liked it (4 stars)': CALIF_GUSTO}
    VACIO = pd.DataFrame({'Matching movies': []})

    def opciones_picks(picks):
        etiqueta = {CALIF_AMO: 'Loved it', CALIF_GUSTO: 'Liked it'}
        return [(f'{t}  ·  {etiqueta[r]}', t) for t, r in picks.items()]

    def al_escribir(texto):
        res = buscar_titulos(paquete, texto)
        if len(texto.strip()) < 2:
            return VACIO, 'Type at least 2 letters.'
        if not res:
            return VACIO, 'No matches.'
        return (pd.DataFrame({'Matching movies': res}),
                (f'{len(res)}{"+" if len(res) == 50 else ""} match' + ('es' if len(res) != 1 else '') +
                 '. Scroll the list and click a title to add it.'))

    def agregar(evento: gr.SelectData, nivel, picks, no_gusto):
        titulo = evento.value
        if titulo not in paquete['titulo_a_id']:
            return picks, gr.update(), gr.update(), no_gusto, gr.update(), gr.update(), gr.update()
        nuevo_total = len(set(picks) | set(no_gusto) | {titulo})
        if nuevo_total > MAX_CALIFICADAS:
            gr.Warning(f'You can use at most {MAX_CALIFICADAS} movies in total. Remove one to add another.')
            return picks, gr.update(), gr.update(), no_gusto, gr.update(), gr.update(), gr.update()
        picks = dict(picks); picks[titulo] = NIVELES[nivel]
        no_gusto = [t for t in no_gusto if t != titulo]
        return (picks, gr.update(choices=opciones_picks(picks), value=list(picks)), gr.update(value=''),
                no_gusto, gr.update(value=no_gusto), VACIO, 'Added. Search for another movie.')

    def quitar(marcados, picks):
        picks = {t: r for t, r in picks.items() if t in marcados}
        return picks, gr.update(choices=opciones_picks(picks), value=list(picks))

    def limpiar():
        return ({}, [], gr.update(choices=[], value=[]), gr.update(value=[]), VACIO, '', '')

    def cambiar_no_gusto(elegidas, picks):
        lista = [t for t in elegidas if t not in picks]
        if len(set(picks) | set(lista)) > MAX_CALIFICADAS:
            gr.Warning(f'You can use at most {MAX_CALIFICADAS} movies in total.')
            lista = lista[:max(0, MAX_CALIFICADAS - len(picks))]
        return lista, gr.update(value=lista)

    def otras_sugerencias(picks, elegidas):
        nuevas = sugerir_no_gusto(paquete, set(picks) | set(elegidas), rng)
        return gr.update(choices=list(dict.fromkeys(list(elegidas) + nuevas)), value=list(elegidas))

    def refrescar(picks, no_gusto, animos):
        e = estado_interfaz(picks, no_gusto, animos if hay_animo else [], hay_animo)
        icono = '✅' if e['puede'] else '⚠️'
        extra = ('' if e['ambos'] else '\n\n*The slider above turns on when you use both your mood and a complete taste profile.*')
        return (f'{icono} {e["mensaje"]}{extra}', e['aviso_no_gusto'],
                gr.update(interactive=e['puede']), gr.update(interactive=e['ambos']))

    def accion(picks, no_gusto, animos, peso):
        calif = dict(picks)
        calif.update({t: CALIF_NO_GUSTO for t in no_gusto if t not in picks})
        try:
            r = recomendar(paquete, calif, animos if hay_animo else [], peso)
        except ValueError as e:
            raise gr.Error(str(e))
        lineas = [f'**Mode:** {r["modo"]}']
        if r['segmento'] is not None:
            lineas.append(f'**Taste segment:** {r["segmento"]} of {paquete["modelo"]["k"]}')
        if r['animo'] is not None:
            v, a, d = r['animo']['z_obj']
            lineas.append(f'**Mood** ({", ".join(r["animo"]["palabras"])}) → target tone for movies: '
                          f'valence {v:+.1f}, arousal {a:+.1f}, dominance {d:+.1f} (standardized)')
        fig_m = figura_mapas(paquete, r['perfil'], r['neuronas'])
        fig_a = figura_animo(r['animo']) if r['animo'] is not None else None
        return ('\n\n'.join(lineas), gr.update(value=r['tabla'], visible=True), gr.update(value=fig_m, visible=True),
                gr.update(value=fig_a, visible=fig_a is not None), gr.update(visible=True))

    with gr.Blocks(title='CineMap') as app:
        gr.Markdown('# CineMap: Movie Recommendation with a SOM, K-means, and an MLP\n'
                    'Kohonen map + K-means + multilayer perceptron, written in NumPy, on MovieLens 25M. '
                    + ('Tell it how you feel today and, optionally, which movies you like, and get five recommendations.'
                       if hay_animo else 'Tell it which movies you like and get five recommendations.'))
        gr.HTML(ESTILO_GUIAS)
        with gr.Accordion('👋 New here? Quick guide: how to use CineMap in 1 minute', open=False, elem_id='guia-uso'):
            gr.Markdown(GUIA_USO)
        picks = gr.State({})
        no_gusto = gr.State([])
        if hay_animo:
            gr.Markdown('### 1. How do you feel today?\n'
                        'Pick one or more words. Each word has valence, arousal and dominance scores in the NRC VAD lexicon, '
                        'and the app looks for movies with a similar emotional tone.')
            animos = gr.CheckboxGroup(choices=palabras_disponibles(paquete), value=[], label='Mood words')
        else:
            gr.Markdown('*The mood option is unavailable: the NRC VAD lexicon could not be obtained at start-up '
                        f'({ERROR_LEXICO or "unknown reason"}). You can still get recommendations from your taste.*')
            animos = gr.CheckboxGroup(choices=[], value=[], visible=False)
        gr.Markdown(f'### {"2" if hay_animo else "1"}. Your taste' + (' (optional)' if hay_animo else '') + '\n'
                    f'Add movies you liked to personalize the ranking. **Requirements:** at least {MIN_CALIFICADAS} movies '
                    f'in total with **two different ratings** (rate some "Loved it" and others "Liked it", or also tick '
                    f'movies you did not like in step C); {RECOMENDADAS} or more are recommended; at most {MAX_CALIFICADAS}.')
        with gr.Row():
            with gr.Column():
                gr.Markdown('**A. Search and add**')
                nivel = gr.Radio(list(NIVELES), value='Loved it (5 stars)',
                                 label='Rating for the next movie you add')
                buscador = gr.Textbox(label='Type a movie title', placeholder='e.g. matrix, toy story, godfather...')
                info_busqueda = gr.Markdown('Type at least 2 letters.')
                coincidencias = gr.Dataframe(value=VACIO, headers=['Matching movies'], interactive=False,
                                             max_height=230, wrap=True, label='Matches: scroll and click a title to add it')
            with gr.Column():
                gr.Markdown('**B. Your picks** (to change a rating, add the movie again with the other level)')
                lista = gr.CheckboxGroup(choices=[], value=[], label='Your picks (untick to remove)')
                limpiar_btn = gr.Button('Clear my picks', size='sm')
        gr.Markdown('**C. Anything you did not like?**')
        aviso_no_gusto = gr.Markdown('Optional. Add the movies you liked first.')
        gr.Markdown('It is easier to recognize than to remember, so here are some well-known movies. '
                    'Tick the ones you have seen and did not enjoy.')
        sugeridas = gr.CheckboxGroup(choices=sugerir_no_gusto(paquete, set(), rng), value=[],
                                     label='Seen it and did not like it')
        otras = gr.Button('Show other suggestions', size='sm')
        gr.Markdown('### Mix of mood and taste')
        gr.Markdown('Every movie gets two scores: how well it fits **your taste** (the rating the perceptron estimates) and '
                    'how close its emotional tone is to **your mood**. The slider sets how much each score counts in the '
                    'final ranking. It turns on only when you have chosen mood words **and** completed your taste profile.')
        peso = gr.Slider(0, 1, value=0.5, step=0.05, interactive=False, show_label=False, elem_id='peso-slider')
        gr.HTML('<style>#peso-slider .min_value, #peso-slider .max_value {visibility: hidden}</style>'
                '<div style="display:flex;justify-content:space-between;font-size:0.9em;opacity:0.85">'
                '<span>◀ Use only taste</span><span>Use taste and mood</span><span>Use only mood ▶</span></div>')
        estado = gr.Markdown('⚠️ ' + ('Choose how you feel today to get recommendations.' if hay_animo
                                      else 'Add movies you liked to get recommendations.'))
        boton = gr.Button('Recommend', variant='primary', interactive=False)
        resumen = gr.Markdown()
        with gr.Accordion('📖 How to read your results (table, movie map, profile and mood plot)', open=False,
                          visible=False, elem_id='guia-resultados') as guia_res:
            gr.Markdown(GUIA_RESULTADOS)
        tabla = gr.Dataframe(label='Top-5 recommended', interactive=False, wrap=True, visible=False)
        mapas = gr.Plot(label='Where your profile falls on the movie map', show_label=False, visible=False)
        fig_animo = gr.Plot(label='Mood', show_label=False, visible=False)

        revisar = dict(fn=refrescar, inputs=[picks, no_gusto, animos], outputs=[estado, aviso_no_gusto, boton, peso],
                       show_progress='hidden')
        buscador.input(al_escribir, buscador, [coincidencias, info_busqueda], show_progress='hidden',
                       trigger_mode='always_last')
        coincidencias.select(agregar, [nivel, picks, no_gusto],
                             [picks, lista, buscador, no_gusto, sugeridas, coincidencias, info_busqueda]).then(**revisar)
        lista.input(quitar, [lista, picks], [picks, lista]).then(**revisar)
        sugeridas.input(cambiar_no_gusto, [sugeridas, picks], [no_gusto, sugeridas]).then(**revisar)
        otras.click(otras_sugerencias, [picks, no_gusto], sugeridas)
        limpiar_btn.click(limpiar, None, [picks, no_gusto, lista, sugeridas, coincidencias, buscador, info_busqueda]).then(**revisar)
        animos.input(**revisar)
        boton.click(accion, [picks, no_gusto, animos, peso], [resumen, tabla, mapas, fig_animo, guia_res])
        gr.Markdown('Academic project (ITESO, Master\'s in Data Science). The goal is not to beat industrial systems, '
                    'but to show what each classic method contributes; see the report and the comparison in the '
                    '[GitHub repository](https://github.com/sanrodma/cinemap). '
                    'Data: MovieLens 25M, GroupLens (Harper & Konstan, 2015; tag genome: Vig, Sen & Riedl, 2012). '
                    'Mood: NRC VAD Lexicon v2.1 (Mohammad, 2025), National Research Council Canada, free for non-commercial '
                    'research and education and downloaded at start-up from [its home page](https://saifmohammad.com/WebPages/nrc-vad.html); '
                    'it is not redistributed. The mood-to-movie mapping is a heuristic that has not been validated with users. '
                    '"Mood-match percentile" is a ranking percentile: the share of the candidate movies whose emotional tone is farther '
                    'from your target than this movie. It is not a probability that you will like it.')
    return app

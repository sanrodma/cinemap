# -*- coding: utf-8 -*-
"""
Demo interactiva de CineMap (Gradio).

El usuario elige películas que le gustaron y que no le gustaron; el sistema calcula su perfil sobre
el mapa de Kohonen, lo asigna a un segmento de gusto (K-medias) y el perceptrón estima la calificación
de las películas que no ha visto. Se muestran las cinco con mayor calificación estimada.

La primera vez entrena el modelo (descarga MovieLens 25M si hace falta) y lo guarda en CARPETA_MODELO.
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import config as cfg
from . import nucleo as cm

ARCHIVO_MODELO = os.path.join(cfg.CARPETA_MODELO, 'modelo_demo.pkl')
CALIF_ME_GUSTO, CALIF_NO_ME_GUSTO = 4.5, 2.0


def zonas_por_genero(neurona_pel, generos, n_neu):
    """Género más sobrerrepresentado en cada neurona (igual que la Figura 1 del reporte)."""
    top = generos.sum().sort_values(ascending=False).index[:8].to_list()
    g = generos[top].to_numpy(dtype=float)
    frec = g.mean(axis=0)
    etiquetas = []
    for n in range(n_neu):
        en = neurona_pel == n
        etiquetas.append(top[int(np.argmax(g[en].mean(axis=0)/frec))] if en.sum() else 'sin películas')
    return etiquetas


def cargar_o_entrenar(forzar=False):
    """Regresa (modelo, peliculas, zonas). Usa el modelo guardado si existe."""
    if os.path.exists(ARCHIVO_MODELO) and not forzar:
        with open(ARCHIVO_MODELO, 'rb') as f:
            return pickle.load(f)
    res = cm.ejecutar()
    modelo = res['modelo']
    n_neu = cfg.ANCHO_MAPA*cfg.ALTO_MAPA
    zonas = zonas_por_genero(modelo['neurona_pel'], res['generos'], n_neu)
    ids_cand = modelo['ids_pel'][modelo['candidatas']]
    peliculas = res['peliculas'].loc[ids_cand, ['title', 'genres']].copy()
    paquete = (modelo, peliculas, zonas)
    os.makedirs(cfg.CARPETA_MODELO, exist_ok=True)
    with open(ARCHIVO_MODELO, 'wb') as f:
        pickle.dump(paquete, f)
    return paquete


def recomendar(modelo, peliculas, zonas, me_gusto, no_me_gusto, titulo_a_id, top=cfg.TOP_K):
    """Regresa (segmento, tabla de recomendaciones, figura del perfil) o lanza ValueError con un mensaje claro."""
    if not me_gusto or not no_me_gusto:
        raise ValueError('Elige al menos una película que te gustó y una que no te gustó '
                         '(el perfil se calcula con tus calificaciones relativas a tu promedio).')
    calif = {titulo_a_id[t]: CALIF_ME_GUSTO for t in me_gusto}
    calif.update({titulo_a_id[t]: CALIF_NO_ME_GUSTO for t in no_me_gusto})
    segmento, tabla = cm.recomendar_usuario_nuevo(calif, modelo, _peliculas_completas(peliculas), top)
    pos = {int(i): k for k, i in enumerate(modelo['ids_pel'])}
    neu = [int(modelo['neurona_pel'][pos[int(i)]]) for i in tabla['movieId']]
    tabla['zona_del_mapa'] = [zonas[n] for n in neu]
    tabla = tabla.rename(columns={'titulo': 'Película', 'calificacion_estimada': 'Calificación estimada',
                                  'zona_del_mapa': 'Zona del mapa (género dominante)'}).drop(columns='movieId')
    return segmento, tabla, _figura_perfil(modelo, calif)


def _peliculas_completas(peliculas):
    return peliculas


def _figura_perfil(modelo, calif):
    ids_pel = modelo['ids_pel']
    ids = np.array([i for i in calif if i in set(ids_pel)])
    m = np.searchsorted(ids_pel, ids)
    r = np.array([calif[i] for i in ids], dtype=float)
    perfil, conteo, _ = cm.perfil_usuarios(np.zeros(ids.size, dtype=int), m, r, 1, modelo['neurona_pel'], modelo['n_neuronas'])
    perfil = np.clip(perfil/2.0, -1, 1)[0].reshape(cfg.ALTO_MAPA, cfg.ANCHO_MAPA)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(perfil, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_title('Tu perfil sobre el mapa\n(rojo: zonas que te gustan más que tu promedio)', fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def construir_app():
    import gradio as gr
    modelo, peliculas, zonas = cargar_o_entrenar()
    titulos = peliculas['title'].tolist()
    titulo_a_id = {t: int(i) for i, t in zip(peliculas.index, peliculas['title'])}
    # Las más votadas primero: el orden de candidatas ya es por número de votos
    ids_cand = modelo['ids_pel'][modelo['candidatas']]
    titulos = [peliculas.loc[i, 'title'] for i in ids_cand]
    titulo_a_id = {peliculas.loc[i, 'title']: int(i) for i in ids_cand}

    def accion(me_gusto, no_me_gusto):
        try:
            segmento, tabla, fig = recomendar(modelo, peliculas, zonas, me_gusto, no_me_gusto, titulo_a_id)
        except ValueError as e:
            raise gr.Error(str(e))
        return f'Segmento de gusto asignado: {segmento} de {modelo["k"]}', tabla, fig

    with gr.Blocks(title='CineMap') as app:
        gr.Markdown('# CineMap: recomendador de películas con redes neuronales clásicas\n'
                    'Mapa de Kohonen + K-medias + perceptrón multicapa, programados en NumPy sobre MovieLens 25M. '
                    'Elige películas que te gustaron y que no te gustaron para recibir cinco recomendaciones.')
        with gr.Row():
            gusto = gr.Dropdown(titulos, multiselect=True, label='Me gustaron (calificación 4.5)')
            no_gusto = gr.Dropdown(titulos, multiselect=True, label='No me gustaron (calificación 2.0)')
        boton = gr.Button('Recomendar', variant='primary')
        seg = gr.Textbox(label='Segmento', interactive=False)
        with gr.Row():
            tabla = gr.Dataframe(label='Top-5 recomendado', interactive=False)
            fig = gr.Plot(label='Perfil sobre el mapa')
        boton.click(accion, [gusto, no_gusto], [seg, tabla, fig])
        gr.Markdown('Proyecto académico (ITESO, Maestría en Ciencia de Datos). No se persigue superar a los '
                    'sistemas industriales; ver el reporte y la comparación en el repositorio. '
                    'Datos: MovieLens 25M, GroupLens (Harper y Konstan, 2015).')
    return app

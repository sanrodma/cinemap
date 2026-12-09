# -*- coding: utf-8 -*-
"""
Experimentos de validación adicionales de CineMap (v2 de la evaluación).

  arranque_frio()  Usuarios que NUNCA se ven al entrenar (ni K-medias ni perceptrón) reciben solo
                   s calificaciones (s = 2, 5, 10, 20, 50); se mide qué tan bien se estiman las demás.
                   Es la prueba directa de la hipótesis de arranque en frío.
  ablacion()       El MISMO perceptrón, con los mismos datos y presupuesto, quitando entradas: sin segmentos
                   (sin K-medias), sin perfil del mapa, solo promedio del usuario.
  repeticiones()   Repite el pipeline completo con varias semillas (cambian usuarios, corte y muestra) y
                   resume media ± desviación.

Todo se escribe en CARPETA_SALIDA/experimentos. Ninguno redistribuye datos.
"""
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as cfg
from . import nucleo as cm

CARPETA = os.path.join(cfg.CARPETA_SALIDA, 'experimentos')


def _perfil_desde_soporte(sop, n_usr, modelo):
    """Perfil, segmento y promedio de usuarios nuevos a partir de SUS calificaciones conocidas (soporte)."""
    perfil, conteo, media = cm.perfil_usuarios(sop['u'], sop['m'], sop['rating'], n_usr,
                                               modelo['neurona_pel'], modelo['n_neuronas'])
    perfil = np.clip(perfil/2.0, -1, 1)
    clases, _ = cm.clase(modelo['centros'], pd.DataFrame(perfil))
    return cm.completar_perfil(perfil, conteo, modelo['centros'], clases), clases, media


def arranque_frio(calif, neurona_pel, ids_pel, tamanos=None, semilla: int = cfg.SEMILLA, guardar: bool = True):
    """
    Protocolo:
      1. Se separan al azar PROP_USUARIOS_NUEVOS de los usuarios (solo entre los que tienen >= max(tamanos)+10
         calificaciones). Esos usuarios NO participan en K-medias ni en el perceptrón.
      2. Con los demás se entrena el modelo (K-medias + perceptrón con perfil sin fuga). El mapa (SOM) solo usa el
         genoma de las películas, no a los usuarios.
      3. Cada usuario nuevo tiene un orden aleatorio fijo de sus calificaciones; sus primeras s son el soporte
         (los soportes son anidados) y el resto se oculta. Se estima lo oculto y se evalúa el Top-5.
    """
    tamanos = tamanos or cfg.TAM_SOPORTE
    os.makedirs(CARPETA, exist_ok=True)
    rng = np.random.RandomState(semilla)
    n_pel = len(ids_pel)
    cuenta = calif.groupby('u').size()
    elegibles = cuenta[cuenta >= max(tamanos)+10].index.to_numpy()
    n_nuevos = int(round(cfg.PROP_USUARIOS_NUEVOS*cuenta.size))
    nuevos = rng.choice(elegibles, size=min(n_nuevos, elegibles.size), replace=False)
    es_nuevo = np.isin(calif['u'].to_numpy(), nuevos)
    ent = calif[~es_nuevo].copy()
    ent['u'] = pd.factorize(ent['u'])[0]
    n_ent = int(ent['u'].nunique())
    print(f'Arranque en frío: {n_ent} usuarios de entrenamiento | {nuevos.size} usuarios nuevos (nunca vistos al entrenar)')

    n_neu = cm.ANCHO_MAPA*cm.ALTO_MAPA
    perfil, conteo, media = cm.construir_perfiles(ent, n_ent, neurona_pel, n_neu)
    centros, clases, perfil_c = cm.segmentar(perfil, conteo)
    red = cm.entrenar_red(ent, n_ent, neurona_pel, n_neu, perfil_c, clases, media, centros, rng)
    cnt, media_pel, media_bayes = cm.estadisticas_peliculas(ent, n_pel)
    base = cm.armar_modelo(perfil_c, clases, media, neurona_pel, centros, red, cnt, media_bayes, ids_pel, n_neu)
    base['n_usr_train'] = n_ent
    print(f'Modelo de arranque en frío: RMSE validación {red["rmse_val"]:.4f} (30% de la muestra de entrenamiento)')

    nu = calif[es_nuevo].copy()
    nu['u'] = pd.factorize(nu['u'])[0]
    nu = nu.assign(_o=rng.rand(len(nu)))
    nu = nu.sort_values(['u', '_o']).reset_index(drop=True)
    nu['pos'] = nu.groupby('u').cumcount()
    tam_max = max(tamanos)
    rel_ultimas = nu[(nu['pos'] >= tam_max) & (nu['rating'] >= 4)].groupby('u').size()
    usuarios_rank = rel_ultimas.index.to_numpy()[:cfg.N_USUARIOS_EVAL]      # mismos usuarios para todo s

    filas = []
    for s in tamanos:
        sop = nu[nu['pos'] < s][['u', 'm', 'rating']].reset_index(drop=True)
        oc = nu[nu['pos'] >= s][['u', 'm', 'rating']].reset_index(drop=True)
        n_nu = int(nu['u'].nunique())
        perfil_n, clases_n, media_n = _perfil_desde_soporte(sop, n_nu, base)
        X = cm.construir_caracteristicas(perfil_n, clases_n, media_n, oc['u'].to_numpy(), oc['m'].to_numpy(),
                                         neurona_pel, centros.shape[0])
        pred = cm.predecir_calificacion(X, red['w_h'], red['w_o'])
        real = oc['rating'].to_numpy()
        fila_rmse = {'CineMap (perceptrón)': (cm.rmse(real, pred), cm.mae(real, pred)),
                     'Media de las s calificaciones del usuario': (cm.rmse(real, media_n[oc['u']]), cm.mae(real, media_n[oc['u']])),
                     'Media bayesiana de la película': (cm.rmse(real, media_bayes[oc['m']]), cm.mae(real, media_bayes[oc['m']])),
                     'Media de la película + sesgo del usuario': None}
        sesgo_u = media_n[oc['u']] - ent['rating'].mean()
        p_sesgo = np.clip(media_bayes[oc['m']] + sesgo_u, 0.5, 5.0)
        fila_rmse['Media de la película + sesgo del usuario'] = (cm.rmse(real, p_sesgo), cm.mae(real, p_sesgo))
        modelo_s = dict(base, perfil=perfil_n, clases=clases_n, media=media_n)
        rank = {}
        for modo in ('operativo', 'catalogo'):
            r, _ = cm.evaluar_ranking(modelo_s, sop, oc, np.random.RandomState(semilla), modo, usuarios=usuarios_rank)
            rank[modo] = r
        metodos = ['Perceptrón (CineMap)', 'Lo más popular', 'Mejor calificada (media bayesiana)', 'Azar']
        for met in metodos:
            f = {'s_calificaciones_conocidas': s, 'metodo': met, 'usuarios_RMSE': n_nu, 'pares_ocultos': len(oc),
                 'usuarios_ranking': len(usuarios_rank)}
            clave = 'CineMap (perceptrón)' if met == 'Perceptrón (CineMap)' else {
                'Mejor calificada (media bayesiana)': 'Media bayesiana de la película'}.get(met)
            if clave in fila_rmse:
                f['RMSE'], f['MAE'] = fila_rmse[clave]
            for modo in ('operativo', 'catalogo'):
                for k, v in rank[modo][met].items():
                    f[f'{k} [{modo}]'] = v
            filas.append(f)
        for nom, (r_, m_) in fila_rmse.items():
            if nom in ('Media de las s calificaciones del usuario', 'Media de la película + sesgo del usuario'):
                filas.append({'s_calificaciones_conocidas': s, 'metodo': nom, 'usuarios_RMSE': n_nu,
                              'pares_ocultos': len(oc), 'RMSE': r_, 'MAE': m_})
        print(f's={s:2d}: RMSE CineMap {fila_rmse["CineMap (perceptrón)"][0]:.4f} | media del usuario '
              f'{fila_rmse["Media de las s calificaciones del usuario"][0]:.4f} | película+sesgo '
              f'{fila_rmse["Media de la película + sesgo del usuario"][0]:.4f}')
    tabla = pd.DataFrame(filas)
    if guardar:
        tabla.to_csv(os.path.join(CARPETA, 'arranque_frio.csv'), index=False)
        _figura_arranque(tabla, os.path.join(CARPETA, 'arranque_frio.png'))
    return tabla


def _figura_arranque(tabla, archivo):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for met, g in tabla.dropna(subset=['RMSE']).groupby('metodo'):
        ax[0].plot(g['s_calificaciones_conocidas'], g['RMSE'], 'o-', label=met)
    ax[0].set_xlabel('Calificaciones conocidas del usuario nuevo (s)'); ax[0].set_ylabel('RMSE (estrellas)')
    ax[0].set_xscale('log'); ax[0].grid(True); ax[0].legend(fontsize=7)
    col = f'NDCG@{cfg.TOP_K} [catalogo]'
    if col in tabla:
        for met, g in tabla.dropna(subset=[col]).groupby('metodo'):
            ax[1].plot(g['s_calificaciones_conocidas'], g[col], 'o-', label=met)
        ax[1].set_xlabel('Calificaciones conocidas (s)'); ax[1].set_ylabel(col); ax[1].set_xscale('log')
        ax[1].grid(True); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(archivo, dpi=150, bbox_inches='tight'); plt.close()


VARIANTES = {
    'Completo (perfil + posición + segmento + media)': lambda c: c,
    'Sin segmentos (sin K-medias)': lambda c: [x for x in c if not x.startswith('seg')],
    'Sin perfil del mapa ni segmento (posición + media)': lambda c: [x for x in c if x in ('pos_x', 'pos_y', 'media_usuario', 'sesgo')],
    'Solo promedio del usuario': lambda c: [x for x in c if x in ('media_usuario', 'sesgo')],
}


def ablacion(res, guardar: bool = True):
    """
    Mismo perceptrón, mismos pares de entrenamiento (misma semilla), mismas calificaciones ocultas y
    mismos usuarios de ranking; solo cambian las entradas. Mide qué aporta cada pieza (mapa, segmentos).
    Limitación: una variante 'sin SOM' (p. ej. perfil sobre géneros o genoma reducido) sería otro modelo;
    queda como trabajo futuro (ver docs/LIMITATIONS_AND_FUTURE_WORK.md).
    """
    os.makedirs(CARPETA, exist_ok=True)
    modelo, train, prueba, n_usr = res['modelo'], res['train'], res['prueba'], res['n_usr']
    n_neu = modelo['n_neuronas']
    base_cols = res['red']['columnas']
    real = prueba['rating'].to_numpy()
    X_full = cm.construir_caracteristicas(modelo['perfil'], modelo['clases'], modelo['media'], prueba['u'].to_numpy(),
                                          prueba['m'].to_numpy(), modelo['neurona_pel'], modelo['k'])
    filas = []
    for nombre, f in VARIANTES.items():
        cols = f(base_cols)
        if nombre.startswith('Completo'):
            red = res['red']
        else:
            red = cm.entrenar_red(train, n_usr, modelo['neurona_pel'], n_neu, modelo['perfil'], modelo['clases'],
                                  modelo['media'], modelo['centros'], np.random.RandomState(cfg.SEMILLA), columnas=cols)
        pred = cm.predecir_calificacion(X_full[cols], red['w_h'], red['w_o'])
        mv = dict(modelo, w_h=red['w_h'], w_o=red['w_o'],
                  constructor=lambda u, m, cols=cols: cm.construir_caracteristicas(
                      modelo['perfil'], modelo['clases'], modelo['media'], u, m, modelo['neurona_pel'], modelo['k'])[cols])
        fila = {'variante': nombre, 'entradas': len(cols), 'RMSE_ocultas': cm.rmse(real, pred), 'MAE_ocultas': cm.mae(real, pred),
                'RMSE_validacion_muestra': red['rmse_val'], 'epocas': len(red['historial'])}
        for modo in ('operativo', 'catalogo'):
            r, _ = cm.evaluar_ranking(mv, train, res['test'], np.random.RandomState(cfg.SEMILLA), modo, usuarios=res['usuarios_eval'])
            for k, v in r['Perceptrón (CineMap)'].items():
                fila[f'{k} [{modo}]'] = v
        filas.append(fila)
        print(f'{nombre}: RMSE ocultas {fila["RMSE_ocultas"]:.4f}')
    tabla = pd.DataFrame(filas)
    if guardar:
        tabla.to_csv(os.path.join(CARPETA, 'ablacion.csv'), index=False)
    return tabla


def repeticiones(semillas=(42, 43, 44), carpeta_base=None):
    """
    Repite el pipeline completo (nucleo.ejecutar) en procesos separados con distintas CINEMAP_SEMILLA.
    La semilla cambia los usuarios muestreados, el corte de prueba y la muestra del perceptrón (no la
    inicialización del SOM/K-medias/pesos, que usan su propia semilla fija). Resume media ± desviación.
    """
    carpeta_base = carpeta_base or os.path.join(cfg.CARPETA_SALIDA, 'repeticiones')
    rmse_f, topk_f = [], []
    for s in semillas:
        sal = os.path.join(carpeta_base, f'semilla_{s}')
        env = dict(os.environ, CINEMAP_SEMILLA=str(s), CINEMAP_OUT_DIR=sal)
        subprocess.run([sys.executable, '-c', 'from cinemap import nucleo; nucleo.ejecutar()'], env=env,
                       check=True, cwd=str(cfg.RAIZ))
        r = pd.read_csv(os.path.join(sal, 'resultados_rmse.csv')); r['semilla'] = s; rmse_f.append(r)
        t = pd.read_csv(os.path.join(sal, 'resultados_topk_catalogo.csv'), index_col=0); t['semilla'] = s; topk_f.append(t.reset_index())
    rm = pd.concat(rmse_f); tk = pd.concat(topk_f).rename(columns={'index': 'Método'})
    res_rmse = rm.groupby('Método')[['RMSE', 'MAE']].agg(['mean', 'std'])
    res_topk = tk.groupby('Método').agg(['mean', 'std']).drop(columns='semilla')
    os.makedirs(carpeta_base, exist_ok=True)
    res_rmse.to_csv(os.path.join(carpeta_base, 'resumen_rmse.csv')); res_topk.to_csv(os.path.join(carpeta_base, 'resumen_topk_catalogo.csv'))
    print(res_rmse.round(4).to_string()); print(res_topk.round(4).to_string())
    return res_rmse, res_topk

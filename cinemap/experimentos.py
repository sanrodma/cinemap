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


def _rmse_por_usuario(u, real, pred):
    """RMSE y MAE de CADA usuario (sobre sus calificaciones ocultas), como Series indexadas por usuario."""
    e = pd.DataFrame({'u': u, 'e2': (real - pred)**2, 'ea': np.abs(real - pred)})
    g = e.groupby('u')
    return np.sqrt(g['e2'].mean()), g['ea'].mean()


def arranque_frio(calif, neurona_pel, ids_pel, tamanos=None, semilla: int = cfg.SEMILLA, guardar: bool = True,
                  ordenes=None):
    """
    Protocolo (todo lo que condiciona los resultados está aquí y se escribe en arranque_frio_metadatos.json):
      1. Elegibilidad. Solo pueden ser "usuarios nuevos" los que tienen al menos max(tamanos) + MARGEN_USUARIOS_NUEVOS
         calificaciones (60 con los valores por omisión): hace falta que sobren calificaciones para ocultar. Por tanto son
         usuarios nuevos PARA EL MODELO pero usuarios activos de MovieLens; no representan a alguien recién registrado que
         nunca pasará de unas pocas calificaciones.
      2. Se separan al azar PROP_USUARIOS_NUEVOS de los usuarios (entre los elegibles). Esos usuarios NO participan en
         K-medias ni en el perceptrón; con los demás se entrena el modelo (perfil sin fuga). El mapa (SOM) solo usa el
         genoma de las películas, no a los usuarios.
      3. Soporte: las s calificaciones conocidas de cada usuario nuevo (s = 2, 5, 10, 20, 50; anidadas) se eligen de dos maneras:
           'aleatorio'    un subconjunto al azar de sus calificaciones (simula recibir una muestra de lo que calificará);
           'cronologico'  las s PRIMERAS por fecha (simula a quien apenas empieza); necesita la columna 'ts'.
         El resto de sus calificaciones se oculta y se estima.
      4. RMSE y MAE en dos versiones: 'micro' (todas las calificaciones ocultas juntas, así que los usuarios con más
         calificaciones pesan más) y 'macro' (promedio de los RMSE/MAE de cada usuario: todos pesan igual). Además, en las
         filas de las referencias, el porcentaje de usuarios en los que CineMap tiene menor RMSE que esa referencia.
      5. Top-5: se evalúan N_USUARIOS_EVAL usuarios elegidos AL AZAR (semilla fija) entre los que tienen al menos una
         calificación >= 4 fuera de los soportes de TODAS las s y de ambos órdenes; son los mismos usuarios para todo s.
    """
    tamanos = tamanos or cfg.TAM_SOPORTE
    ordenes = [o for o in (ordenes or cfg.ORDENES_SOPORTE)]
    if 'cronologico' in ordenes and 'ts' not in calif.columns:
        print("Aviso: no hay timestamps ('ts'); se omite el soporte cronológico.")
        ordenes = [o for o in ordenes if o != 'cronologico']
    os.makedirs(CARPETA, exist_ok=True)
    rng = np.random.RandomState(semilla)
    n_pel = len(ids_pel)
    cuenta = calif.groupby('u').size()
    minimo = max(tamanos) + cfg.MARGEN_USUARIOS_NUEVOS
    elegibles = cuenta[cuenta >= minimo].index.to_numpy()
    n_nuevos = int(round(cfg.PROP_USUARIOS_NUEVOS*cuenta.size))
    nuevos = rng.choice(elegibles, size=min(n_nuevos, elegibles.size), replace=False)
    es_nuevo = np.isin(calif['u'].to_numpy(), nuevos)
    ent = calif[~es_nuevo].copy()
    ent['u'] = pd.factorize(ent['u'])[0]
    n_ent = int(ent['u'].nunique())
    print(f'Arranque en frío: {n_ent} usuarios de entrenamiento | {nuevos.size} usuarios nuevos (nunca vistos al entrenar) '
          f'elegidos entre {elegibles.size} con >= {minimo} calificaciones (de {cuenta.size} usuarios)')

    n_neu = cm.ANCHO_MAPA*cm.ALTO_MAPA
    perfil, conteo, media = cm.construir_perfiles(ent, n_ent, neurona_pel, n_neu)
    centros, clases, perfil_c = cm.segmentar(perfil, conteo)
    red = cm.entrenar_red(ent, n_ent, neurona_pel, n_neu, perfil_c, clases, media, centros, rng)
    cnt, media_pel, media_bayes = cm.estadisticas_peliculas(ent, n_pel)
    base = cm.armar_modelo(perfil_c, clases, media, neurona_pel, centros, red, cnt, media_bayes, ids_pel, n_neu)
    base['n_usr_train'] = n_ent
    print(f'Modelo de arranque en frío: RMSE validación {red["rmse_val"]:.4f} (30% de la muestra de entrenamiento)')

    nu0 = calif[es_nuevo].copy()
    nu0['u'] = pd.factorize(nu0['u'])[0]
    n_nu = int(nu0['u'].nunique())
    tam_max = max(tamanos)
    rng_orden = np.random.RandomState(semilla + 1)
    nu0 = nu0.assign(_o=rng_orden.rand(len(nu0)))
    ordenado = {}
    for o in ordenes:
        if o == 'aleatorio':
            x = nu0.sort_values(['u', '_o'])
        else:
            x = nu0.assign(_t=nu0['ts'].astype(float) + 0.5*nu0['_o']).sort_values(['u', '_t'])   # ts entero: el ruido <1 solo desempata
        x = x.reset_index(drop=True); x['pos'] = x.groupby('u').cumcount()
        ordenado[o] = x
    # usuarios del Top-5: AL AZAR entre los que tienen una relevante (>=4) fuera de todos los soportes, en todos los órdenes
    aptos = None
    for o, x in ordenado.items():
        s_o = set(x[(x['pos'] >= tam_max) & (x['rating'] >= 4)]['u'].unique())
        aptos = s_o if aptos is None else aptos & s_o
    aptos = np.array(sorted(aptos))
    usuarios_rank = np.random.RandomState(semilla + 2).choice(aptos, size=min(cfg.N_USUARIOS_EVAL, aptos.size), replace=False)
    print(f'Top-5: {usuarios_rank.size} usuarios elegidos al azar entre {aptos.size} aptos (de {n_nu} usuarios nuevos)')

    filas = []
    for o in ordenes:
        nu = ordenado[o]
        for s in tamanos:
            sop = nu[nu['pos'] < s][['u', 'm', 'rating']].reset_index(drop=True)
            oc = nu[nu['pos'] >= s][['u', 'm', 'rating']].reset_index(drop=True)
            perfil_n, clases_n, media_n = _perfil_desde_soporte(sop, n_nu, base)
            X = cm.construir_caracteristicas(perfil_n, clases_n, media_n, oc['u'].to_numpy(), oc['m'].to_numpy(),
                                             neurona_pel, centros.shape[0])
            pred = cm.predecir_calificacion(X, red['w_h'], red['w_o'])
            real = oc['rating'].to_numpy(); u_oc = oc['u'].to_numpy()
            sesgo_u = media_n[u_oc] - ent['rating'].mean()
            preds = {'CineMap (perceptrón)': pred,
                     'Media de las s calificaciones del usuario': media_n[u_oc],
                     'Media suavizada de la película': media_bayes[oc['m']],
                     'Media suavizada de la película + sesgo del usuario': np.clip(media_bayes[oc['m']] + sesgo_u, 0.5, 5.0)}
            por_usr = {k: _rmse_por_usuario(u_oc, real, p) for k, p in preds.items()}
            rmse_cm = por_usr['CineMap (perceptrón)'][0]
            fila_rmse = {}
            for k, p in preds.items():
                r_u, m_u = por_usr[k]
                fila_rmse[k] = {'RMSE': cm.rmse(real, p), 'MAE': cm.mae(real, p),          # micro
                                'RMSE_macro': float(r_u.mean()), 'MAE_macro': float(m_u.mean()),
                                'pct_usuarios_donde_CineMap_tiene_menor_RMSE': (None if k == 'CineMap (perceptrón)'
                                                                              else float((rmse_cm < r_u.reindex(rmse_cm.index)).mean()))}
            modelo_s = dict(base, perfil=perfil_n, clases=clases_n, media=media_n)
            rank = {}
            for modo in ('operativo', 'catalogo'):
                r, _ = cm.evaluar_ranking(modelo_s, sop, oc, np.random.RandomState(semilla), modo, usuarios=usuarios_rank)
                rank[modo] = r
            metodos = ['Perceptrón (CineMap)', 'Más votadas', 'Mejor media suavizada', 'Azar']
            clave_rmse = {'Perceptrón (CineMap)': 'CineMap (perceptrón)', 'Mejor media suavizada': 'Media suavizada de la película'}
            comun = {'soporte': o, 's_calificaciones_conocidas': s, 'usuarios_RMSE': n_nu, 'pares_ocultos': len(oc),
                     'usuarios_ranking': len(usuarios_rank)}
            for met in metodos:
                f = dict(comun, metodo=met)
                if met in clave_rmse:
                    f.update(fila_rmse[clave_rmse[met]])
                for modo in ('operativo', 'catalogo'):
                    for k, v in rank[modo][met].items():
                        f[f'{k} [{modo}]'] = v
                filas.append(f)
            for nom in ('Media de las s calificaciones del usuario', 'Media suavizada de la película + sesgo del usuario'):
                filas.append(dict(comun, metodo=nom, **fila_rmse[nom]))
            fr = fila_rmse
            print(f'[{o}] s={s:2d}: RMSE micro/macro CineMap {fr["CineMap (perceptrón)"]["RMSE"]:.4f}/{fr["CineMap (perceptrón)"]["RMSE_macro"]:.4f} | '
                  f'media del usuario {fr["Media de las s calificaciones del usuario"]["RMSE"]:.4f}/{fr["Media de las s calificaciones del usuario"]["RMSE_macro"]:.4f} | '
                  f'película+sesgo {fr["Media suavizada de la película + sesgo del usuario"]["RMSE"]:.4f}/{fr["Media suavizada de la película + sesgo del usuario"]["RMSE_macro"]:.4f}')
    tabla = pd.DataFrame(filas)
    meta = {'semilla': semilla, 'usuarios_totales': int(cuenta.size), 'minimo_calificaciones_para_ser_nuevo': int(minimo),
            'usuarios_elegibles': int(elegibles.size), 'usuarios_nuevos': int(nuevos.size), 'usuarios_entrenamiento': n_ent,
            'ordenes_soporte': ordenes, 'tamanos_soporte': list(map(int, tamanos)),
            'usuarios_aptos_top5': int(aptos.size), 'usuarios_top5_muestreados_al_azar': int(usuarios_rank.size),
            'calificaciones_por_usuario_nuevo_mediana': float(cuenta.loc[nuevos].median()),
            'calificaciones_por_usuario_nuevo_min_max': [int(cuenta.loc[nuevos].min()), int(cuenta.loc[nuevos].max())]}
    print('Metadatos del experimento:', meta)
    if guardar:
        import json
        tabla.to_csv(os.path.join(CARPETA, 'arranque_frio.csv'), index=False)
        with open(os.path.join(CARPETA, 'arranque_frio_metadatos.json'), 'w', encoding='utf8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        for o in ordenes:
            _figura_arranque(tabla[tabla['soporte'] == o], os.path.join(CARPETA, f'arranque_frio_{o}.png'))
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

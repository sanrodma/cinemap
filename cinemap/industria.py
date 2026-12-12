# -*- coding: utf-8 -*-
"""
Comparación de CineMap contra métodos y bibliotecas de uso común en la industria.

Todos los modelos se entrenan con las MISMAS calificaciones de entrenamiento y se evalúan con
las MISMAS calificaciones ocultas (RMSE) y las MISMAS candidatas por usuario (Hit Rate@5):

  CineMap (Kohonen + K-medias + perceptrón propio, NumPy)       <- el proyecto del curso
  MLP único, scikit-learn (MLPRegressor)                        <- ¿hace falta Kohonen/K-medias?
  Factorización de matrices SVD, Surprise                       <- método clásico de la industria
  Red con embeddings, PyTorch (estilo filtrado colaborativo     <- "redes con embeddings"
      neuronal); opcional si PyTorch está instalado

Información que usa el "MLP único" (la misma que CineMap, sin el mapa ni los segmentos):
  genoma de la película (1,128) + perfil de contenido del usuario (promedio del genoma de las
  películas que calificó, ponderado por su calificación centrada) + media del usuario.
La factorización y la red con embeddings solo usan (usuario, película, calificación).

Se mide también el tiempo de entrenamiento y de predicción (eficiencia).
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse

from . import config as cfg
from . import nucleo as cm


# ----------------------------------------------------------------------------
# Rasgos para el MLP único (sin Kohonen ni K-medias)
# ----------------------------------------------------------------------------
def perfil_contenido(train, genoma, n_usr):
    """Perfil de usuario en el espacio del genoma: promedio ponderado del genoma de lo que calificó."""
    u = train['u'].to_numpy(); m = train['m'].to_numpy(); r = train['rating'].to_numpy(dtype=float)
    cnt = np.bincount(u, minlength=n_usr)
    media = np.bincount(u, weights=r, minlength=n_usr)/np.maximum(cnt, 1)
    centrada = r - media[u]
    S = sparse.csr_matrix((centrada, (u, m)), shape=(n_usr, genoma.shape[0]))
    perfil = (S @ genoma)/np.maximum(cnt, 1)[:, None]
    return perfil.astype(np.float32), media


class MLPUnico:
    """MLP de scikit-learn con entradas [genoma película | perfil de contenido usuario | media usuario]."""
    nombre = 'MLP único (scikit-learn)'
    biblioteca = 'scikit-learn'

    def __init__(self, genoma, n_muestras, semilla):
        self.G = genoma.astype(np.float32)
        self.n_muestras = n_muestras
        self.semilla = semilla

    def _X(self, u, m):
        u = np.asarray(u); m = np.asarray(m)
        return np.hstack([self.G[m], self.perfil[u], ((self.media[u]-0.5)/4.5)[:, None]])

    def ajustar(self, train, n_usr):
        from sklearn.neural_network import MLPRegressor
        self.perfil, self.media = perfil_contenido(train, self.G, n_usr)
        rng = np.random.RandomState(self.semilla)
        idx = rng.choice(len(train), size=min(self.n_muestras, len(train)), replace=False)
        t = train.iloc[idx]
        self.red = MLPRegressor(hidden_layer_sizes=(64,), early_stopping=True, max_iter=200,
                                random_state=self.semilla)
        self.red.fit(self._X(t['u'], t['m']), t['rating'].to_numpy(dtype=float))
        self.muestras = len(t)
        return self

    def predecir(self, u, m):
        return np.clip(self.red.predict(self._X(u, m)), 0.5, 5.0)


class SVDSurprise:
    """Factorización de matrices tipo Funk-SVD de la biblioteca Surprise."""
    nombre = 'Factorización SVD (Surprise)'
    biblioteca = 'scikit-surprise'

    def __init__(self, semilla):
        self.semilla = semilla

    def ajustar(self, train, n_usr):
        from surprise import SVD, Dataset, Reader
        datos = Dataset.load_from_df(train[['u', 'm', 'rating']], Reader(rating_scale=(0.5, 5.0)))
        self.ts = datos.build_full_trainset()
        self.algo = SVD(n_factors=100, n_epochs=20, random_state=self.semilla)
        self.algo.fit(self.ts)
        self.muestras = len(train)
        return self

    def predecir(self, u, m):
        a, ts = self.algo, self.ts
        pred = np.empty(len(u), dtype=float)
        for k, (uu, mm) in enumerate(zip(np.asarray(u), np.asarray(m))):
            try:
                iu = ts.to_inner_uid(int(uu))
            except ValueError:
                iu = None
            try:
                ii = ts.to_inner_iid(int(mm))
            except ValueError:
                ii = None
            est = ts.global_mean
            if iu is not None:
                est += a.bu[iu]
            if ii is not None:
                est += a.bi[ii]
            if iu is not None and ii is not None:
                est += a.qi[ii] @ a.pu[iu]
            pred[k] = est
        return np.clip(pred, 0.5, 5.0)


class RedEmbeddingsTorch:
    """Red neuronal con embeddings de usuario y película (PyTorch), entrenada con todas las calificaciones."""
    nombre = 'Red con embeddings (PyTorch)'
    biblioteca = 'PyTorch'

    def __init__(self, semilla, epocas=5, dim=32):
        self.semilla, self.epocas, self.dim = semilla, epocas, dim

    def ajustar(self, train, n_usr, n_pel=None):
        import torch
        from torch import nn
        torch.manual_seed(self.semilla)
        n_pel = n_pel or int(train['m'].max())+1
        d = self.dim

        class Red(nn.Module):
            def __init__(self):
                super().__init__()
                self.eu, self.em = nn.Embedding(n_usr, d), nn.Embedding(n_pel, d)
                self.mlp = nn.Sequential(nn.Linear(2*d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
            def forward(self, u, m):
                return self.mlp(torch.cat([self.eu(u), self.em(m)], dim=1)).squeeze(1)

        self.torch, self.red = torch, Red()
        u = torch.as_tensor(train['u'].to_numpy().copy(), dtype=torch.long)
        m = torch.as_tensor(train['m'].to_numpy().copy(), dtype=torch.long)
        y = torch.as_tensor(train['rating'].to_numpy().copy(), dtype=torch.float32)
        self.media = float(y.mean())
        opt = torch.optim.Adam(self.red.parameters(), lr=3e-3, weight_decay=1e-6)
        g = torch.Generator().manual_seed(self.semilla)
        for _ in range(self.epocas):
            orden = torch.randperm(len(y), generator=g)
            for ini in range(0, len(y), 4096):
                b = orden[ini:ini+4096]
                opt.zero_grad()
                perdida = nn.functional.mse_loss(self.red(u[b], m[b])+self.media, y[b])
                perdida.backward(); opt.step()
        self.muestras = len(train)
        return self

    def predecir(self, u, m):
        t = self.torch
        with t.no_grad():
            p = self.red(t.as_tensor(np.array(u), dtype=t.long), t.as_tensor(np.array(m), dtype=t.long))
        return np.clip(p.numpy()+self.media, 0.5, 5.0)


# ----------------------------------------------------------------------------
# Comparación
# ----------------------------------------------------------------------------
def comparar(res, incluir=('sklearn', 'surprise', 'torch'), muestras_mlp=None, guardar=True, igualar_datos=None):
    """
    res: diccionario que regresa nucleo.ejecutar(). Entrena cada método y evalúa con el mismo protocolo.
    Regresa un DataFrame con RMSE, Hit Rate@5, Precisión@5 y tiempos.

    igualar_datos=N: COMPARACIÓN CONTROLADA. Los tres métodos externos se entrenan con las mismas N
    calificaciones (una submuestra común de entrenamiento; por defecto N = N_MUESTRAS_PMC, las que ve el
    perceptrón de CineMap). Sin ello, SVD y la red de PyTorch ven todas las calificaciones de entrenamiento
    (~40 veces más que CineMap) y la comparación NO es de igual a igual. Nota: aun así CineMap construye
    el perfil del usuario con todas sus calificaciones de entrenamiento; solo su red usa N pares.
    """
    modelo, train, test, prueba = res['modelo'], res['train'], res['test'], res['prueba']
    genoma = res['df_genoma'].to_numpy(dtype=np.float32)
    n_usr = res['n_usr']
    real = prueba['rating'].to_numpy()
    muestras_mlp = muestras_mlp or cfg.N_MUESTRAS_PMC
    train_ext = train
    if igualar_datos:
        train_ext = train.sample(n=min(int(igualar_datos), len(train)), random_state=cfg.SEMILLA).reset_index(drop=True)
        print(f'Comparación controlada: los métodos externos se entrenan con {len(train_ext)} calificaciones (las mismas para todos).')

    cand = []
    if 'sklearn' in incluir:
        cand.append(MLPUnico(genoma, muestras_mlp, cfg.SEMILLA))
    if 'surprise' in incluir:
        cand.append(SVDSurprise(cfg.SEMILLA))
    if 'torch' in incluir:
        cand.append(RedEmbeddingsTorch(cfg.SEMILLA, dim=cfg.DIM_EMBEDDING))

    filas, puntuadores = [], {}
    for c in cand:
        try:
            t0 = time.time()
            if isinstance(c, RedEmbeddingsTorch):      # el tamaño de la tabla de embeddings es el del catálogo, no el máximo visto
                c.ajustar(train_ext, n_usr, n_pel=modelo['n_peliculas'])
            else:
                c.ajustar(train_ext, n_usr)
            t_fit = time.time()-t0
        except ImportError as e:
            print(f'[omitido] {c.nombre}: falta la biblioteca ({e}). Ver requirements-benchmark.txt')
            continue
        t0 = time.time()
        pred = c.predecir(prueba['u'].to_numpy(), prueba['m'].to_numpy())
        t_pred = time.time()-t0
        print(f'{c.nombre}: RMSE={cm.rmse(real, pred):.4f} | entrenamiento {t_fit:.1f} s | predicción {t_pred:.2f} s')
        filas.append({'Método': c.nombre, 'Biblioteca': c.biblioteca, 'Calificaciones de entrenamiento': c.muestras,
                      'RMSE': cm.rmse(real, pred), 'Entrenamiento (s)': t_fit, 'Predicción del conjunto de prueba (s)': t_pred})
        puntuadores[c.nombre] = (lambda u, cand_, c=c: c.predecir(np.full(len(cand_), u), cand_))

    # Top-5 con las mismas candidatas para todos
    tablas_topk, _ = cm.evaluar_todos_los_modos(modelo, train, test, semilla=cfg.SEMILLA, extra=puntuadores)
    topk = tablas_topk['muestra'].to_dict('index')

    t = res['tiempos']
    t_cine = t.get('som', 0)+t.get('kmedias', 0)+t.get('perceptron', 0)
    t0 = time.time()
    X = cm.construir_caracteristicas(modelo['perfil'], modelo['clases'], modelo['media'], prueba['u'].to_numpy(),
                                     prueba['m'].to_numpy(), modelo['neurona_pel'], modelo['k'])
    pred_cine = cm.predecir_calificacion(X, modelo['w_h'], modelo['w_o'])
    t_pred_cine = time.time()-t0
    filas.insert(0, {'Método': 'CineMap (Kohonen + K-medias + perceptrón)', 'Biblioteca': 'NumPy (propio)',
                     'Calificaciones de entrenamiento': cfg.N_MUESTRAS_PMC, 'RMSE': cm.rmse(real, pred_cine),
                     'Entrenamiento (s)': t_cine, 'Predicción del conjunto de prueba (s)': t_pred_cine})

    nombres_topk = {'CineMap (Kohonen + K-medias + perceptrón)': 'Perceptrón (CineMap)'}
    for f in filas:
        clave = nombres_topk.get(f['Método'], f['Método'])
        f[f'Hit Rate@{cfg.TOP_K}'] = topk[clave][f'HitRate@{cfg.TOP_K}']
        f[f'Precisión@{cfg.TOP_K}'] = topk[clave][f'Precision@{cfg.TOP_K}']
    refs = res['resultados_rmse'].set_index('Método')['RMSE']
    # Referencias. 'Media de la película' es un predictor de calificaciones (solo RMSE); 'Más votadas' es un ranking por número de
    # calificaciones (solo Top-5). Son métodos distintos y van en filas distintas.
    for nom, clave_rmse, clave_top in [('Media del usuario', 'Media del usuario', None),
                                       ('Media de la película', 'Media de la película', None),
                                       ('Más votadas', None, 'Más votadas'),
                                       ('Azar', 'Azar', 'Azar')]:
        f = {'Método': nom, 'Biblioteca': 'referencia'}
        if clave_rmse:
            f['RMSE'] = float(refs[clave_rmse])
        if clave_top:
            f[f'Hit Rate@{cfg.TOP_K}'] = topk[clave_top][f'HitRate@{cfg.TOP_K}']
            f[f'Precisión@{cfg.TOP_K}'] = topk[clave_top][f'Precision@{cfg.TOP_K}']
        filas.append(f)
    tabla = pd.DataFrame(filas)
    # métricas con candidatas realistas (operativo) y catálogo completo, además del protocolo original ('muestra')
    claves_ext = {'CineMap (Kohonen + K-medias + perceptrón)': 'Perceptrón (CineMap)'}
    for modo in ('operativo', 'catalogo'):
        t = tablas_topk[modo]
        for met in (f'NDCG@{cfg.TOP_K}', f'Recall@{cfg.TOP_K}', f'HitRate@{cfg.TOP_K}'):
            tabla[f'{met} [{modo}]'] = [t[met].get(claves_ext.get(m, m), np.nan) if met in t else np.nan
                                        for m in tabla['Método']]
    tabla['Entrenamiento con N calificaciones'] = tabla['Calificaciones de entrenamiento']

    if guardar:
        carpeta = os.path.join(cfg.CARPETA_SALIDA, 'industria')
        os.makedirs(carpeta, exist_ok=True)
        suf = f'_igualada_{len(train_ext)}' if igualar_datos else ''
        tabla.to_csv(os.path.join(carpeta, f'comparacion_industria{suf}.csv'), index=False)
        for modo, t in tablas_topk.items():
            t.to_csv(os.path.join(carpeta, f'topk_{modo}{suf}.csv'))
        with open(os.path.join(carpeta, f'comparacion_industria{suf}.md'), 'w', encoding='utf8') as f:
            f.write(tabla.round(3).fillna('--').to_markdown(index=False) if _tiene_tabulate() else tabla.round(3).to_string(index=False))
        _grafica(tabla, os.path.join(carpeta, f'comparacion_industria{suf}.png'))
    return tabla


def _tiene_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _grafica(tabla, archivo):
    t = tabla.dropna(subset=['RMSE'])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    etiquetas = [m.split(' (')[0] for m in t['Método']]
    ax[0].barh(etiquetas, t['RMSE']); ax[0].set_xlabel('RMSE (estrellas, menor es mejor)'); ax[0].invert_yaxis()
    h = tabla.dropna(subset=[f'Hit Rate@{cfg.TOP_K}'])
    ax[1].barh([m.split(' (')[0] for m in h['Método']], h[f'Hit Rate@{cfg.TOP_K}'])
    ax[1].set_xlabel(f'Hit Rate@{cfg.TOP_K} (mayor es mejor)'); ax[1].invert_yaxis()
    e = tabla.dropna(subset=['Entrenamiento (s)'])
    ax[2].barh([m.split(' (')[0] for m in e['Método']], e['Entrenamiento (s)'])
    ax[2].set_xlabel('Tiempo de entrenamiento (s)'); ax[2].invert_yaxis()
    plt.tight_layout(); plt.savefig(archivo, dpi=150, bbox_inches='tight'); plt.close()


def latencia_usuario_nuevo(res, n: int = 30, tam_soporte: int = 10):
    """
    Tiempo de punta a punta para recomendar a un usuario nuevo con CineMap (perfil + segmento + estimación
    sobre las candidatas + Top-5), promediado sobre n usuarios de prueba. Los otros métodos de la
    comparación no tienen un equivalente directo para usuarios que no vieron en el entrenamiento
    (SVD y la red con embeddings necesitarían reentrenarse o ajustar un embedding nuevo), por eso no se miden.
    """
    modelo, train, peliculas = res['modelo'], res['train'], res['peliculas']
    ids_pel = modelo['ids_pel']
    ts = []
    for u in res['usuarios_eval'][:n]:
        g = train[train['u'] == u].head(tam_soporte)
        calif = {int(ids_pel[m]): float(r) for m, r in zip(g['m'], g['rating'])}
        t0 = time.time()
        cm.recomendar_usuario_nuevo(calif, modelo, peliculas)
        ts.append(time.time()-t0)
    return {'usuarios': len(ts), 'soporte': tam_soporte, 'segundos_medio': float(np.mean(ts)),
            'segundos_p95': float(np.percentile(ts, 95))}

"""Genera un conjunto sintético con la misma estructura que MovieLens 25M (solo para pruebas)."""
import os
import numpy as np
import pandas as pd


def generar(carpeta, n_pel=400, n_tag=60, n_usr=300, seed=0):
    rng = np.random.RandomState(seed)
    os.makedirs(carpeta, exist_ok=True)
    gen = ['Drama', 'Comedy', 'Thriller', 'Action', 'Romance', 'Crime', 'Adventure', 'Horror']
    z = rng.randn(n_pel, 5)
    movies = pd.DataFrame({'movieId': np.arange(1, n_pel+1)*3,
                           'title': [f'Pelicula {i} ({1980+i % 40})' for i in range(n_pel)],
                           'genres': ['|'.join(rng.choice(gen, size=rng.randint(1, 3), replace=False)) for _ in range(n_pel)]})
    W = rng.randn(5, n_tag)
    rel = 1/(1+np.exp(-(z@W+0.3*rng.randn(n_pel, n_tag)-1)))
    scores = pd.DataFrame({'movieId': np.repeat(movies['movieId'].to_numpy(), n_tag),
                           'tagId': np.tile(np.arange(1, n_tag+1), n_pel), 'relevance': rel.ravel()})
    palabras = ['happy', 'sad', 'dark', 'funny', 'violent', 'calm', 'angry', 'love', 'war', 'space']
    tags = pd.DataFrame({'tagId': np.arange(1, n_tag+1),
                         'tag': [palabras[i % 10]+('' if i < 10 else f' {palabras[(i*3) % 10]}') for i in range(n_tag)]})
    zu = rng.randn(n_usr, 5)
    filas = []
    pop = rng.dirichlet(np.ones(n_pel)*0.5)
    for u in range(n_usr):
        n = rng.randint(40, 160)
        ms = rng.choice(n_pel, size=n, replace=False, p=pop)
        r = 3.4+0.5*(zu[u]@z[ms].T)/2+0.3*rng.randn(n)+0.3*rng.randn()
        r = np.clip(np.round(r*2)/2, 0.5, 5)
        filas.append(pd.DataFrame({'userId': u+1, 'movieId': movies['movieId'].to_numpy()[ms], 'rating': r}))
    ratings = pd.concat(filas, ignore_index=True)
    ratings['timestamp'] = rng.randint(9*10**8, 16*10**8, len(ratings))
    movies.to_csv(f'{carpeta}/movies.csv', index=False)
    scores.to_csv(f'{carpeta}/genome-scores.csv', index=False)
    tags.to_csv(f'{carpeta}/genome-tags.csv', index=False)
    ratings.to_csv(f'{carpeta}/ratings.csv', index=False)
    return carpeta

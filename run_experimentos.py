"""Experimentos de validación adicionales: arranque en frío real, ablaciones y repeticiones con varias semillas.

  python run_experimentos.py frio          # usuarios nunca vistos al entrenar, con 2/5/10/20/50 calificaciones (soporte aleatorio y cronológico; RMSE micro y macro)
  python run_experimentos.py ablacion      # mismo perceptrón quitando entradas (K-medias, perfil del mapa)
  python run_experimentos.py repeticiones  # 3 semillas completas (tarda ~3 veces el pipeline)
  python run_experimentos.py todo          # frío + ablación (con un solo pipeline)

El corte temporal NO es un experimento aparte: ejecuta el pipeline con
  CINEMAP_SPLIT=temporal CINEMAP_OUT_DIR=resultados_temporal python run_cinemap.py
"""
import argparse
from cinemap import nucleo, experimentos

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('que', choices=['frio', 'ablacion', 'repeticiones', 'todo'])
    a = ap.parse_args()
    if a.que == 'repeticiones':
        experimentos.repeticiones()
    else:
        nucleo.descargar_datos()
        res = None
        if a.que in ('ablacion', 'todo'):
            res = nucleo.ejecutar()
            experimentos.ablacion(res)
        if a.que in ('frio', 'todo'):
            if res is not None:
                df_genoma, calif, neurona = res['df_genoma'], None, res['modelo']['neurona_pel']
                import pandas as pd
                calif = pd.concat([res['train'], res['test']], ignore_index=True)
                ids = res['modelo']['ids_pel']
            else:
                import numpy as np
                df_genoma, _, calif = nucleo.cargar_datos()
                c, _ = nucleo.entrenar_som(df_genoma)
                neurona = nucleo.clase(c, df_genoma)[0] - 1
                ids = df_genoma.index.to_numpy()
            experimentos.arranque_frio(calif, neurona, ids)

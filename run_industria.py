"""Compara CineMap contra un MLP único (scikit-learn), SVD (Surprise) y una red con embeddings (PyTorch)."""
import argparse
from cinemap import nucleo, industria, config

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--omitir', nargs='*', default=[], choices=['sklearn', 'surprise', 'torch'],
                    help='métodos que no se ejecutan')
    ap.add_argument('--muestras-mlp', type=int, default=None,
                    help='calificaciones de entrenamiento del MLP único (por defecto las mismas que CineMap)')
    ap.add_argument('--igualar-datos', type=int, nargs='?', const=-1, default=None, metavar='N',
                    help='comparación CONTROLADA: todos los métodos externos se entrenan con las mismas N calificaciones '
                         '(sin valor: N = las del perceptrón de CineMap)')
    a = ap.parse_args()
    res = nucleo.ejecutar()
    tabla = industria.comparar(res, incluir=[m for m in ('sklearn', 'surprise', 'torch') if m not in a.omitir],
                               muestras_mlp=a.muestras_mlp,
                               igualar_datos=(None if a.igualar_datos is None else
                                              (config.N_MUESTRAS_PMC if a.igualar_datos == -1 else a.igualar_datos)))
    print(tabla.round(3).to_string(index=False))
    print('Latencia para recomendar a un usuario nuevo (CineMap, de punta a punta):', industria.latencia_usuario_nuevo(res))

"""Compara CineMap contra un MLP único (scikit-learn), SVD (Surprise) y una red con embeddings (PyTorch)."""
import argparse
from cinemap import nucleo, industria

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--omitir', nargs='*', default=[], choices=['sklearn', 'surprise', 'torch'],
                    help='métodos que no se ejecutan')
    ap.add_argument('--muestras-mlp', type=int, default=None,
                    help='calificaciones de entrenamiento del MLP único (por defecto las mismas que CineMap)')
    a = ap.parse_args()
    res = nucleo.ejecutar()
    tabla = industria.comparar(res, incluir=[m for m in ('sklearn', 'surprise', 'torch') if m not in a.omitir],
                               muestras_mlp=a.muestras_mlp)
    print(tabla.round(3).to_string(index=False))

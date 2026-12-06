"""Configura un conjunto sintético pequeño ANTES de importar cinemap (los parámetros se leen al importar)."""
import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix='cinemap_test_')
os.environ.update({
    'CINEMAP_DATA_DIR': f'{_tmp}/data', 'CINEMAP_OUT_DIR': f'{_tmp}/out', 'CINEMAP_MODEL_DIR': f'{_tmp}/cache',
    'CINEMAP_N_USUARIOS': '200', 'CINEMAP_MIN_CALIF_USUARIO': '30', 'CINEMAP_N_MUESTRAS_PMC': '3000',
    'CINEMAP_MAX_EPOCAS_PMC': '8', 'CINEMAP_N_USUARIOS_EVAL': '30', 'CINEMAP_N_PARES_PRUEBA': '2000',
    'CINEMAP_MIN_VOTOS_REC': '5', 'CINEMAP_SOM_MAX_EPOCAS': '3',
})
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / 'tests'))

from datos_sinteticos import generar  # noqa: E402
generar(f'{_tmp}/data/ml-25m', n_pel=300, n_usr=200)

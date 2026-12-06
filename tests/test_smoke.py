"""Pruebas de humo con datos sintéticos (no descargan MovieLens)."""
import numpy as np
import pytest

from cinemap import nucleo, demo, config


@pytest.fixture(scope='module')
def res():
    return nucleo.ejecutar()


def test_pipeline_y_metricas(res):
    r = res['resultados_rmse'].set_index('Método')['RMSE']
    assert r['Perceptrón (CineMap)'] < r['Azar']
    assert {'Perceptrón (CineMap)', 'Lo más popular', 'Azar'} <= set(res['tabla_topk'].index)


def test_extra_puntuadores_en_topk(res):
    rng = np.random.RandomState(0)
    topk, _ = nucleo.evaluar_topk(res['modelo'], res['train'], res['test'], rng,
                                  extra={'Constante': lambda u, cand: np.zeros(len(cand))})
    assert 'Constante' in topk and 0 <= topk['Constante']['HitRate@5'] <= 1


def test_semilla_reproducible():
    import pandas as pd
    datos = pd.DataFrame(np.random.RandomState(0).rand(50, 4))
    a = nucleo.c_ini(datos, 3, semilla=7)
    b = nucleo.c_ini(datos, 3, semilla=7)
    assert np.allclose(a, b)


def test_demo_recomienda(res):
    modelo, peliculas, zonas = demo.cargar_o_entrenar(forzar=True)
    ids = modelo['ids_pel'][modelo['candidatas']]
    t = [peliculas.loc[i, 'title'] for i in ids]
    t2id = {peliculas.loc[i, 'title']: int(i) for i in ids}
    seg, tabla, fig = demo.recomendar(modelo, peliculas, zonas, t[:3], t[3:6], t2id)
    assert len(tabla) == config.TOP_K and 1 <= seg <= config.K_SEGMENTOS
    assert not set(tabla['Película']) & set(t[:6])          # no recomienda lo que ya calificó
    with pytest.raises(ValueError):
        demo.recomendar(modelo, peliculas, zonas, t[:3], [], t2id)


def test_industria_sklearn_y_surprise(res):
    pytest.importorskip('sklearn'); pytest.importorskip('surprise')
    from cinemap import industria
    tabla = industria.comparar(res, incluir=('sklearn', 'surprise'), guardar=False)
    assert tabla['RMSE'].notna().all()

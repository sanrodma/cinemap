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


def _lexico_sintetico():
    """Escribe un léxico NRC VAD falso (valores aleatorios) para probar la parte de ánimo sin descargar nada."""
    import os
    palabras = ['happy', 'sad', 'dark', 'funny', 'violent', 'calm', 'angry', 'love', 'war', 'space'] + demo.PALABRAS_ANIMO
    rng = np.random.RandomState(1)
    os.makedirs(os.path.dirname(config.RUTA_LEXICO), exist_ok=True)
    with open(config.RUTA_LEXICO, 'w', encoding='utf8') as f:
        f.write('term\tvalence\tarousal\tdominance\n')
        for w in dict.fromkeys(palabras):
            f.write(w + '\t' + '\t'.join(f'{x:.3f}' for x in rng.uniform(-1, 1, 3)) + '\n')


@pytest.fixture(scope='module')
def paquete(res):
    _lexico_sintetico()
    return demo.cargar_o_entrenar(forzar=True)


def test_demo_gusto(paquete):
    t = paquete['titulos']
    calif = {**{x: 5.0 for x in t[:2]}, **{x: 4.0 for x in t[2:4]}, **{x: 2.0 for x in t[4:6]}}
    r = demo.recomendar(paquete, calif)
    assert len(r['tabla']) == config.TOP_K and 1 <= r['segmento'] <= config.K_SEGMENTOS
    assert not set(r['tabla']['Movie']) & set(calif)          # no recomienda lo que ya calificó
    assert r['modo'] == 'taste only' and 'Estimated rating' in r['tabla']
    demo.figura_mapas(paquete, r['perfil'], r['neuronas'])
    with pytest.raises(ValueError):                           # un solo nivel de calificación no sirve para el perfil
        demo.recomendar(paquete, {x: 4.0 for x in t[:3]})


def test_demo_animo_y_mezcla(paquete):
    palabras = demo.palabras_disponibles(paquete)
    assert palabras, 'el léxico sintético debe cubrir las palabras de ánimo'
    r = demo.recomendar(paquete, {}, palabras[:2])
    assert r['modo'] == 'mood only' and 'Mood match (%)' in r['tabla'] and len(r['tabla']) == config.TOP_K
    demo.figura_animo(r['animo'])
    t = paquete['titulos']
    mezcla = demo.recomendar(paquete, {t[0]: 5.0, t[1]: 4.0}, palabras[:2], 0.5)
    assert mezcla['modo'].startswith('taste + mood') and {'Estimated rating', 'Mood match (%)'} <= set(mezcla['tabla'])
    with pytest.raises(ValueError):
        demo.recomendar(paquete, {})


def test_demo_busqueda_y_sugerencias(paquete):
    t = paquete['titulos'][10]
    assert t in demo.buscar_titulos(paquete, t.split()[0] + ' ' + t.split()[1])
    assert demo.buscar_titulos(paquete, 'x') == []
    sug = demo.sugerir_no_gusto(paquete, {t}, np.random.RandomState(0))
    assert sug and t not in sug and len(set(sug)) == len(sug)


def test_demo_construye_interfaz(paquete):
    pytest.importorskip('gradio')
    assert demo.construir_app() is not None


def test_industria_sklearn_y_surprise(res):
    pytest.importorskip('sklearn'); pytest.importorskip('surprise')
    from cinemap import industria
    tabla = industria.comparar(res, incluir=('sklearn', 'surprise'), guardar=False)
    assert tabla['RMSE'].notna().all()

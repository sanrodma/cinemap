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
    assert r['modo'] == 'mood only' and 'Mood-match percentile' in r['tabla'] and len(r['tabla']) == config.TOP_K
    demo.figura_animo(r['animo'])
    t = paquete['titulos']
    mezcla = demo.recomendar(paquete, {t[0]: 5.0, t[1]: 4.0}, palabras[:2], 0.5)
    assert mezcla['modo'].startswith('taste + mood') and {'Estimated rating', 'Mood-match percentile'} <= set(mezcla['tabla'])
    with pytest.raises(ValueError):
        demo.recomendar(paquete, {})


def test_demo_busqueda_y_sugerencias(paquete):
    t = paquete['titulos'][10]
    assert t in demo.buscar_titulos(paquete, t.split()[0] + ' ' + t.split()[1])
    assert demo.buscar_titulos(paquete, 'x') == []
    sug = demo.sugerir_no_gusto(paquete, {t}, np.random.RandomState(0))
    assert sug and t not in sug and len(set(sug)) == len(sug)


def test_demo_requisitos_del_gusto():
    amo, gusto = demo.CALIF_AMO, demo.CALIF_GUSTO
    assert demo.evaluar_gusto({}, [])['estado'] == 'vacio'
    assert demo.evaluar_gusto({'A': amo}, [])['estado'] == 'incompleto'                  # una sola película
    g = demo.evaluar_gusto({'A': amo, 'B': amo, 'C': amo}, [])
    assert g['estado'] == 'incompleto' and 'Required' in g['aviso_no_gusto']              # un solo nivel: faltan "no gustó"
    assert demo.evaluar_gusto({'A': amo, 'B': amo}, ['X'])['estado'] == 'listo'           # el "no gustó" aporta el 2.º nivel
    g = demo.evaluar_gusto({'A': amo, 'B': gusto}, [])
    assert g['estado'] == 'listo' and 'Optional' in g['aviso_no_gusto']
    assert 'Tip' in g['mensaje']                                                          # menos de RECOMENDADAS
    assert 'Tip' not in demo.evaluar_gusto({str(i): (amo if i % 2 else gusto) for i in range(demo.RECOMENDADAS)}, [])['mensaje']


def test_demo_estado_interfaz():
    amo, gusto = demo.CALIF_AMO, demo.CALIF_GUSTO
    e = demo.estado_interfaz({}, [], [], True)
    assert not e['puede']
    assert demo.estado_interfaz({}, [], ['calm'], True)['puede'] and not demo.estado_interfaz({}, [], ['calm'], True)['ambos']
    e = demo.estado_interfaz({'A': amo, 'B': amo}, [], ['calm'], True)                    # gusto incompleto: bloquea aunque haya ánimo
    assert not e['puede'] and 'clear your picks' in e['mensaje']
    e = demo.estado_interfaz({'A': amo, 'B': gusto}, [], ['calm'], True)
    assert e['puede'] and e['ambos']                                                      # el deslizador solo se activa con ambos
    e = demo.estado_interfaz({'A': amo, 'B': gusto}, [], [], True)
    assert e['puede'] and not e['ambos']
    assert not demo.estado_interfaz({}, [], [], False)['puede']                           # sin léxico, el gusto es obligatorio


def test_demo_rechaza_titulos_desconocidos(paquete):
    t = paquete['titulos']
    with pytest.raises(ValueError):
        demo.recomendar(paquete, {'TITANIC': 5.0, t[0]: 4.0})


def test_demo_construye_interfaz(paquete):
    pytest.importorskip('gradio')
    assert demo.construir_app() is not None


def test_industria_sklearn_y_surprise(res):
    pytest.importorskip('sklearn'); pytest.importorskip('surprise')
    from cinemap import industria
    tabla = industria.comparar(res, incluir=('sklearn', 'surprise'), guardar=False)
    assert tabla['RMSE'].notna().all()


# ----------------------------- Validación v2 -----------------------------
def test_gradiente_numerico():
    assert nucleo.verificar_gradiente() < 1e-8


def test_prediccion_vectorizada_igual_a_forward(res):
    m = res['modelo']
    X = nucleo.construir_caracteristicas(m['perfil'], m['clases'], m['media'], np.zeros(5, dtype=int),
                                         np.arange(5), m['neurona_pel'], m['k'])
    lenta = 0.5 + 4.5*np.array(nucleo.pmc_prueba(X, m['w_h'], m['w_o'])).flatten()
    assert np.allclose(nucleo.predecir_calificacion(X, m['w_h'], m['w_o']), lenta)


def test_perfil_sin_fuga_no_contiene_la_calificacion(res):
    """Cambiar SOLO la calificación objetivo no debe cambiar su vector de entrada (leave-one-out)."""
    m, train = res['modelo'], res['train']
    n_usr = res['n_usr']
    par = train.iloc[[0]].copy()
    a = nucleo.caracteristicas_sin_fuga(train, par, n_usr, m['neurona_pel'], m['n_neuronas'], m['centros'])
    t2 = train.copy(); t2.loc[0, 'rating'] = 0.5 if par['rating'].iloc[0] > 2 else 5.0
    b = nucleo.caracteristicas_sin_fuga(t2, t2.iloc[[0]], n_usr, m['neurona_pel'], m['n_neuronas'], m['centros'])
    assert np.allclose(a[0], b[0]) and np.allclose(a[2], b[2]) and (a[1] == b[1]).all()


def test_historial_en_estrellas_y_paro_temprano(res):
    h = res['red']['historial']
    assert h and {'MAE_validacion_estrellas', 'RMSE_validacion_estrellas'} <= set(h[0])
    assert all(0 <= x['MAE_validacion_estrellas'] <= 4.5 for x in h)


def test_cuatro_modos_de_evaluacion(res):
    t = res['tablas_topk']
    assert set(t) == set(nucleo.MODOS_EVAL)
    for modo, tab in t.items():
        assert {'HitRate@5', 'Precision@5', 'Recall@5', 'NDCG@5', 'Cobertura'} <= set(tab.columns)
        assert ((tab[['HitRate@5', 'NDCG@5', 'Recall@5']] >= 0) & (tab[['HitRate@5', 'NDCG@5', 'Recall@5']] <= 1)).all().all()
    assert 'Mejor calificada (media bayesiana)' in t['catalogo'].index


def test_corte_temporal_oculta_lo_mas_reciente(res):
    import pandas as pd
    c = pd.concat([res['train'], res['test']], ignore_index=True)
    tr, te = nucleo.ocultar_calificaciones(c, modo='temporal')
    ult_tr = tr.groupby('u')['ts'].max(); prim_te = te.groupby('u')['ts'].min()
    assert (prim_te.reindex(ult_tr.index) >= ult_tr).mean() > 0.99
    with pytest.raises(ValueError):
        nucleo.ocultar_calificaciones(c, modo='otro')


def test_seleccion_de_k(res):
    t = res['seleccion_k']
    assert {'silhouette', 'Davies_Bouldin', 'ARI_entre_inicializaciones'} <= set(t.columns) and len(t) == len(config.LISTA_K)
    a = np.array([1, 1, 2, 2, 3, 3])
    assert nucleo.rand_ajustado(a, a[::-1] % 3 + 1) == pytest.approx(1.0)


def test_convergencia_som_usa_desplazamiento_por_neurona(res):
    assert 'cambio' in nucleo.INFO_SOM and nucleo.INFO_SOM['cambio'] >= 0


def test_arranque_en_frio_y_ablacion(res):
    from cinemap import experimentos
    import pandas as pd
    calif = pd.concat([res['train'], res['test']], ignore_index=True)
    t = experimentos.arranque_frio(calif, res['modelo']['neurona_pel'], res['modelo']['ids_pel'], tamanos=[2, 10], guardar=False)
    assert set(t['s_calificaciones_conocidas']) == {2, 10} and t['RMSE'].notna().any()
    ab = experimentos.ablacion(res, guardar=False)
    assert len(ab) == len(experimentos.VARIANTES) and ab['entradas'].iloc[0] > ab['entradas'].iloc[-1]


def test_extension_vad_de_punta_a_punta(paquete, monkeypatch):
    """Corre la extensión VAD completa (1 semilla, datos y léxico sintéticos) con perfil sin fuga, p de Holm y diagnósticos."""
    from cinemap import vad
    monkeypatch.setattr(vad, 'SEMILLAS', [42])
    monkeypatch.setattr(vad, 'N_USUARIOS_EVAL_VAD', 40)
    tabla, pareada, solape, perfil = vad.principal()
    assert {'p_Holm', 'veredicto'} <= set(pareada.columns) and (pareada['p_Holm'] >= pareada['p_bootstrap'] - 1e-12).all()
    assert 'NDCG@5_catalogo' in tabla.columns
    import os
    assert os.path.exists(os.path.join(vad.CARPETA_SALIDA, 'peso_por_tipo_de_coincidencia.csv'))


def test_holm_y_preferencia_afectiva_sin_fuga():
    from cinemap import vad
    import pandas as pd
    assert np.allclose(vad.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.RandomState(0)
    tr = pd.DataFrame({'u': np.repeat(np.arange(300), 30), 'm': np.tile(np.arange(30), 300), 'rating': rng.randint(1, 6, 9000).astype(float)})
    vad_n = rng.uniform(-1, 1, (30, 3))
    a = vad.preferencia_afectiva_loo(tr, tr.iloc[[0]], vad_n, 300)
    t2 = tr.copy(); t2.loc[0, 'rating'] = 1.0 if tr.loc[0, 'rating'] > 2 else 5.0
    assert np.allclose(a, vad.preferencia_afectiva_loo(t2, t2.iloc[[0]], vad_n, 300), atol=0.02)


def test_industria_sklearn_igualada_y_latencia(res):
    """Comparación controlada (mismas N calificaciones) solo con scikit-learn; no requiere Surprise ni PyTorch."""
    pytest.importorskip('sklearn')
    from cinemap import industria
    tabla = industria.comparar(res, incluir=('sklearn',) + (('torch',) if __import__('importlib').util.find_spec('torch') else ()), guardar=False, igualar_datos=2000)
    assert (tabla['Método'] == 'MLP único (scikit-learn)').any()
    assert 'NDCG@5 [catalogo]' in tabla.columns and tabla.loc[tabla['Método'] == 'MLP único (scikit-learn)', 'Calificaciones de entrenamiento'].iloc[0] <= 2000
    lat = industria.latencia_usuario_nuevo(res, n=3)
    assert lat['segundos_medio'] > 0

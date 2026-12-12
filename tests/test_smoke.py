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
    assert {'Perceptrón (CineMap)', 'Más votadas', 'Azar'} <= set(res['tabla_topk'].index)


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
    assert tabla.loc[tabla['Método'] != 'Más votadas', 'RMSE'].notna().all()      # 'Más votadas' es un ranking: no tiene RMSE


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
    assert 'Mejor media suavizada' in t['catalogo'].index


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
    assert set(t['soporte']) == {'aleatorio', 'cronologico'}
    assert {'RMSE_macro', 'MAE_macro', 'pct_usuarios_donde_CineMap_tiene_menor_RMSE'} <= set(t.columns)
    cm_ = t[t['metodo'] == 'CineMap (perceptrón)'] if 'CineMap (perceptrón)' in set(t['metodo']) else t[t['metodo'] == 'Perceptrón (CineMap)']
    assert cm_['RMSE_macro'].notna().all()
    refs = t[t['metodo'] == 'Media de las s calificaciones del usuario']
    assert refs['pct_usuarios_donde_CineMap_tiene_menor_RMSE'].between(0, 1).all()
    assert (t['usuarios_ranking'] <= config.N_USUARIOS_EVAL).all()
    ab = experimentos.ablacion(res, guardar=False)
    assert len(ab) == len(experimentos.VARIANTES) and ab['entradas'].iloc[0] > ab['entradas'].iloc[-1]


def test_extension_vad_de_punta_a_punta(paquete, monkeypatch):
    """Corre la extensión VAD completa (1 semilla, datos y léxico sintéticos) con perfil sin fuga, p de Holm y diagnósticos."""
    from cinemap import vad
    monkeypatch.setattr(vad, 'SEMILLAS', [42])
    monkeypatch.setattr(vad, 'N_USUARIOS_EVAL_VAD', 40)
    tabla, pareada, solape, perfil = vad.principal()
    assert {'p_Holm', 'veredicto'} <= set(pareada.columns) and (pareada['p_Holm'] >= pareada['p_permutacion'] - 1e-12).all()
    assert 'NDCG@5_catalogo' in tabla.columns
    assert {'B(ex)', 'A+VAD(ex)'} <= set(tabla.index)
    assert {'dif_RMSE_por_usuario_media', 'dif_RMSE_agregado_media_semillas'} <= set(pareada.columns)
    assert {'B(ex) - B', 'A+VAD(ex) - A+VAD'} <= set(pareada['comparacion'])
    import os, pandas as pd
    pr = pd.read_csv(os.path.join(vad.CARPETA_SALIDA, 'comparacion_pareada_ranking.csv'))
    assert {'HitRate@5', 'NDCG@5'} == set(pr['metrica']) and {'muestra', 'operativo', 'catalogo'} == set(pr['modo'])
    assert (pr['p_Holm'] >= pr['p_permutacion'] - 1e-12).all()
    sens = pd.read_csv(os.path.join(vad.CARPETA_SALIDA, 'sensibilidad_solo_exactas.csv'))
    assert {'pearson', 'spearman', 'kendall_tau'} <= set(sens.columns) and sens['spearman'].between(-1, 1).all()
    mc = pd.read_csv(os.path.join(vad.CARPETA_SALIDA, 'metricas_completas.csv'))
    assert {'Recall@5', 'Cobertura', 'Novedad', 'Diversidad_zonas'} <= set(mc.columns)
    assert os.path.exists(os.path.join(vad.CARPETA_SALIDA, 'lexico_conteo.csv'))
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


def test_torch_con_peliculas_no_vistas_en_el_entrenamiento(res):
    """Regresión: con pocas calificaciones de entrenamiento faltan películas del final del catálogo; el modo 'catalogo' no debe fallar."""
    pytest.importorskip('torch')
    from cinemap import industria
    n_pel = res['modelo']['n_peliculas']
    tr = res['train'][res['train']['m'] < n_pel - 20]
    red = industria.RedEmbeddingsTorch(0, epocas=1).ajustar(tr, res['n_usr'], n_pel=n_pel)
    assert red.predecir(np.zeros(3, dtype=int), np.array([0, n_pel - 1, n_pel - 5])).shape == (3,)


def test_arranque_en_frio_usuarios_top5_al_azar_y_metadatos(res, tmp_path, monkeypatch):
    """Los usuarios del Top-5 se muestrean al azar (no son los primeros que cumplen) y el experimento documenta la elegibilidad."""
    import json
    import pandas as pd
    from cinemap import experimentos
    monkeypatch.setattr(experimentos, 'CARPETA', str(tmp_path))
    calif = pd.concat([res['train'], res['test']], ignore_index=True)
    experimentos.arranque_frio(calif, res['modelo']['neurona_pel'], res['modelo']['ids_pel'], tamanos=[2, 10], guardar=True)
    meta = json.load(open(tmp_path / 'arranque_frio_metadatos.json', encoding='utf8'))
    assert meta['minimo_calificaciones_para_ser_nuevo'] == 10 + config.MARGEN_USUARIOS_NUEVOS
    assert meta['usuarios_elegibles'] >= meta['usuarios_nuevos'] > 0
    assert meta['usuarios_top5_muestreados_al_azar'] <= meta['usuarios_aptos_top5']
    assert (tmp_path / 'arranque_frio_aleatorio.png').exists() and (tmp_path / 'arranque_frio_cronologico.png').exists()


def test_soporte_cronologico_usa_las_primeras_calificaciones(res):
    """Con soporte cronológico, las s conocidas son las más antiguas de cada usuario nuevo."""
    import pandas as pd
    from cinemap import experimentos
    calif = pd.concat([res['train'], res['test']], ignore_index=True)
    t = experimentos.arranque_frio(calif, res['modelo']['neurona_pel'], res['modelo']['ids_pel'], tamanos=[2, 10],
                                   guardar=False, ordenes=['cronologico'])
    assert set(t['soporte']) == {'cronologico'}
    with pytest.raises(Exception):
        experimentos.arranque_frio(calif.drop(columns='ts'), res['modelo']['neurona_pel'], res['modelo']['ids_pel'],
                                   tamanos=[2, 10], guardar=False, ordenes=['otro'])


def test_calidad_del_som(res):
    c = res['calidad_som']
    assert 0 < c['error_cuantizacion_rel'] <= 1 and 0 <= c['error_topografico'] <= 1
    assert c['error_topografico_azar'] >= 0


def test_calidad_som_mapa_ordenado_mejor_que_azar():
    """Con datos sobre una rejilla 2D y prototipos ordenados en ella, el error topográfico es ~0 y el aleatorio no."""
    import numpy as np
    g = np.array([(x, y) for y in range(6) for x in range(6)], dtype=float)
    rng = np.random.RandomState(0)
    X = np.repeat(g, 10, axis=0) + 0.05*rng.randn(360, 2)
    c = nucleo.calidad_som(X, g, ancho=6, alto=6, n_permutaciones=30)
    assert c['error_topografico'] < 0.2 < c['error_topografico_azar']


def test_desempate_en_recomendacion_es_aleatorio_pero_reproducible(res):
    import numpy as np
    m, pel = res['modelo'], res['peliculas']
    ids = m['ids_pel']
    visto = {int(ids[i]): 4.0 for i in range(10)}
    a = nucleo.recomendar_usuario_nuevo(visto, m, pel)[1]
    b = nucleo.recomendar_usuario_nuevo(visto, m, pel)[1]
    assert list(a['movieId']) == list(b['movieId'])                       # misma entrada, misma lista
    listas = {tuple(nucleo.recomendar_usuario_nuevo(visto, m, pel, rng=np.random.RandomState(s))[1]['movieId']) for s in range(25)}
    est = a['calificacion_estimada'].to_numpy()
    assert (est[:-1] >= est[1:]).all()                                    # el orden por estimación se respeta
    assert len(listas) > 1                                               # y los empates dependen de la semilla


def test_registro_por_usuario_coincide_con_el_agregado(res):
    import numpy as np
    reg = {}
    r, sel = nucleo.evaluar_ranking(res['modelo'], res['train'], res['test'], np.random.RandomState(3), 'muestra', registro=reg)
    for met, d in reg.items():
        assert len(d['HitRate']) == len(sel)
        assert np.isclose(np.mean(d['HitRate']), r[met]['HitRate@5']) and np.isclose(np.mean(d['NDCG']), r[met]['NDCG@5'])


def test_media_suavizada_formula():
    import numpy as np, pandas as pd
    tr = pd.DataFrame({'m': [0, 0, 1], 'rating': [5.0, 3.0, 1.0]})
    cnt, simple, suave = nucleo.estadisticas_peliculas(tr, 3, k_bayes=2)
    mu = 3.0
    assert np.allclose(simple[:2], [4.0, 1.0]) and simple[2] == mu           # sin calificaciones: media global
    assert np.allclose(suave, [(8 + 2*mu)/(2 + 2), (1 + 2*mu)/(1 + 2), mu])
    assert config.K_BAYES == 20


def test_ejecutar_rapido_para_la_demo():
    """El camino que usa la demo (sin selección de k ni los 4 modos) sigue funcionando con los cambios de calidad del SOM."""
    r = nucleo.ejecutar(rapido=True)
    assert 'calidad_som' in r and set(r['tablas_topk']) == {'muestra'}


def test_inferencia_pareada_p_permutacion_y_clusters():
    """El valor p viene de una permutación por inversión de signos (calibrado bajo H0) y respeta los clusters de usuario."""
    from cinemap import vad
    rng = np.random.RandomState(0)
    nulo = rng.normal(0, 1, 400)
    m, lo, hi, p, k = vad.inferencia_pareada(nulo, np.random.RandomState(1), n_boot=500, n_perm=999)
    assert k == 400 and lo <= m <= hi and p > 0.05
    # un efecto claro da el p mínimo posible, 1/(n_perm+1)
    m, lo, hi, p, k = vad.inferencia_pareada(nulo + 1.0, np.random.RandomState(1), n_boot=500, n_perm=999)
    assert lo > 0 and abs(p - 1/1000) < 1e-12
    # bajo H0 los valores p son ~uniformes: la proporción con p <= 0.05 debe ser cercana a 0.05
    rechazos = [vad.inferencia_pareada(np.random.RandomState(s).normal(0, 1, 60), np.random.RandomState(s + 100), n_boot=50, n_perm=199)[3] <= 0.05
                for s in range(150)]
    assert 0.0 <= np.mean(rechazos) <= 0.12
    # clusters: 3 observaciones iguales de cada uno de 50 usuarios son 50 clusters, no 150 observaciones independientes
    base = rng.normal(0.1, 1, 50)
    ids = np.repeat(np.arange(50), 3)
    m, lo, hi, p, k = vad.inferencia_pareada(np.repeat(base, 3), np.random.RandomState(2), ids=ids, n_boot=500, n_perm=999)
    assert k == 50 and abs(m - base.mean()) < 1e-12
    # peso igual por usuario único: quien aparece 3 veces no pesa más que quien aparece 1 vez
    d2 = np.array([1.0, 1.0, 1.0, -1.0]); ids2 = np.array([0, 0, 0, 1])
    m2, _, _, _, k3 = vad.inferencia_pareada(d2, np.random.RandomState(3), ids=ids2, n_boot=50, n_perm=99)
    assert k3 == 2 and abs(m2 - 0.0) < 1e-12           # media por usuario (1 y -1) = 0; el promedio de observaciones sería 0.5
    _, lo2, hi2, _, k2 = vad.inferencia_pareada(np.repeat(base, 3), np.random.RandomState(2), n_boot=500, n_perm=999)
    assert k2 == 150 and (hi - lo) > (hi2 - lo2)       # tratar las repeticiones como independientes subestima la incertidumbre


def test_seleccionar_prueba_todas_o_muestra():
    import pandas as pd
    from cinemap import nucleo
    test = pd.DataFrame({'u': range(100), 'm': range(100), 'rating': [3.0]*100})
    assert len(nucleo.seleccionar_prueba(test, 0)) == 100 and len(nucleo.seleccionar_prueba(test, 500)) == 100
    a, b = nucleo.seleccionar_prueba(test, 30, 7), nucleo.seleccionar_prueba(test, 30, 7)
    assert len(a) == 30 and a.index.equals(b.index)


def test_top_usuarios_rompe_empates_al_azar_con_semilla_fija(paquete):
    from cinemap import nucleo, vad
    cand = np.arange(30)
    est = np.full(30, 0.5)
    a = cand[nucleo._mejores(est, 5, np.random.RandomState(3))]
    b = cand[nucleo._mejores(est, 5, np.random.RandomState(3))]
    c = cand[nucleo._mejores(est, 5, np.random.RandomState(4))]
    assert list(a) == list(b) and list(a) != list(range(5)) and list(a) != list(c)

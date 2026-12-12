# Limitaciones, decisiones de diseño y trabajo futuro / Limitations, design decisions and future work

> **Estado / Status.** Este documento describe el protocolo de evaluación **v2** (este repositorio), con el que se generaron las cifras de los reportes PDF.
> Las diferencias entre v1 y v2 están en la sección 1. / *This document describes evaluation protocol **v2** (this repository), which produced the figures in the PDF
> reports. The v1→v2 differences are in section 1.*

## 1. Qué cambió de v1 a v2 / What changed from v1 to v2

| Tema / Topic | v1 | v2 |
|---|---|---|
| Perfil de entrenamiento / Training profile | Incluía la calificación que se predice (fuga leve) / included the rating being predicted (mild leakage) | Leave-one-out exacto por par: `nucleo.caracteristicas_sin_fuga`, `vad.preferencia_afectiva_loo` (`CINEMAP_PERFIL_SIN_FUGA=0` reproduce v1) |
| "Error" del perceptrón / Perceptron "error" | Norma L1 de los deltas de salida (incluye la derivada de la sigmoide) / L1 norm of output deltas | Se conserva por compatibilidad, pero se reporta **MAE y RMSE en estrellas** (entrenamiento y validación) por época: `historial_pmc.csv`, `error_pmc_estrellas.png` |
| Paro del entrenamiento / Stopping | 40 épocas fijas / 40 fixed epochs | Paro temprano por RMSE de validación (paciencia 5) y restauración de los mejores pesos |
| Derivadas / Gradients | Sin verificación / unchecked | `nucleo.verificar_gradiente()` compara con diferencias finitas (prueba automática) |
| Convergencia del SOM / SOM convergence | Norma 1 de la **matriz** de cambios | Mayor desplazamiento de **una** neurona (`axis=1`); se reporta si paró por tolerancia o por el tope de épocas |
| Candidatas del Top-5 / Top-5 candidates | Ocultas + 99 negativas al azar | 4 modos sobre los mismos usuarios: `muestra` (original), `muestra_dificil`, `operativo` (mismas candidatas que el recomendador real) y `catalogo` (todo el catálogo no visto) |
| Métricas de ranking / Ranking metrics | HitRate@5, Precision@5 | + Recall@5, NDCG@5, cobertura, novedad, diversidad de zonas; línea base nueva «Mejor media suavizada» además de «más popular» |
| Empates / Ties | Orden arbitrario | Al azar (importa porque las películas de una neurona tienen la misma estimación) |
| Elección de k / Choice of k | Solo codo (SSE) | + silhouette, Davies-Bouldin y estabilidad (ARI entre 5 inicializaciones): `seleccion_k.csv` |
| Corte de prueba / Split | Aleatorio | Aleatorio o temporal por usuario (`CINEMAP_SPLIT=temporal`) |
| Arranque en frío / Cold start | Perfil con el 80 % de usuarios con ≥ 50 calificaciones | Experimento con usuarios **nunca vistos al entrenar** y soportes de 2, 5, 10, 20 y 50 calificaciones (`run_experimentos.py frio`) |
| Aportes de cada pieza / Component contribution | — | Ablaciones con el mismo perceptrón (`run_experimentos.py ablacion`) |
| Comparación con la industria / Industry comparison | SVD y red con todas las calificaciones; CineMap con 20,000 pares | Se mantiene, y se agrega la **comparación controlada** `--igualar-datos` (mismas N calificaciones para todos), todos los modos de evaluación y la latencia para un usuario nuevo |
| Extensión VAD / VAD extension | 300 usuarios; IC 95 % sin corrección | 1,000 usuarios (configurable), IC bootstrap y valor p por **permutación de signos** con **corrección de Holm**, perfil sin fuga, peso por tipo de coincidencia y sensibilidad «solo coincidencias exactas» |
| Demo | «Mood match (%)» | «Mood-match percentile»: percentil de ranking entre las candidatas, no una probabilidad |
| Descarga de MovieLens / Download | Sin verificación | MD5 verificado antes de descomprimir (el publicado por GroupLens o `CINEMAP_MD5_DATOS`) |
| Elegibilidad y soporte del arranque en frío / Cold-start eligibility and support | Sin documentar | Se documenta que los usuarios nuevos tienen ≥ 60 calificaciones; el soporte se elige de dos maneras (`aleatorio` y `cronologico`: las s primeras por fecha) y se guarda `arranque_frio_metadatos.json` |
| Usuarios del Top-5 en arranque en frío / Cold-start Top-5 users | Los primeros 300 que cumplían la condición | 300 elegidos **al azar** (semilla fija) entre los aptos |
| RMSE en arranque en frío / Cold-start RMSE | Solo agregado (cada calificación cuenta igual, así que pesan más los usuarios con más calificaciones) | Agregado («micro») **y** promedio por usuario («macro»), más el % de usuarios en que CineMap supera a cada referencia |
| Estimando de la comparación pareada VAD / VAD paired estimand | Raíz del error cuadrático medio por usuario, con el error promediado antes entre semillas | Diferencia de RMSE de cada usuario **por semilla**, promediada entre semillas; se añade la diferencia de los RMSE agregados para poder compararlas |
| Significancia en ranking / Ranking significance | Error estándar binomial de cada modelo por separado | Inferencia **pareada por clusters de usuario** (IC bootstrap y permutación de signos; primero se promedia, por usuario, la diferencia entre las semillas en que aparece; el estimando es la media con el mismo peso para cada usuario único) del Hit Rate@5 y NDCG@5 (modos `muestra`, `operativo`, `catalogo`) con Holm: `comparacion_pareada_ranking.csv` |
| Sensibilidad a etiquetas parciales / Partial-tag sensitivity | Correlación de Pearson | Pearson, Spearman, Kendall, coincidencia de extremos, y modelos **B(ex)** y **A+VAD(ex)** entrenados solo con VAD de etiquetas exactas |
| Calidad del SOM / SOM quality | Solo el cambio entre épocas | + error de cuantización y error topográfico (con referencia al azar): `calidad_som.csv` |
| Desempate al recomendar / Tie-breaking at inference | `np.argsort` (orden interno de NumPy) | Al azar con semilla fija (`recomendar_usuario_nuevo`, `demo`), igual que en la evaluación |
| Nombres de líneas base / Baseline names | «Lo más popular» para dos cosas distintas | `Media de la película` (predictor de calificaciones), `Más votadas` (ranking por número de calificaciones), `Mejor media suavizada` (ranking por media suavizada) |
| Media suavizada / Smoothed mean | `K` = `MIN_VOTOS_REC` | `K_BAYES` (20) independiente: `(suma + K·μ)/(n + K)` |
| Todas las métricas / All metrics | Solo algunas en las tablas | `metricas_completas.csv` (VAD) y `resultados_topk_<modo>.csv` con Hit Rate, Precisión, Recall, NDCG, cobertura, novedad y diversidad |

## 2. Limitaciones conocidas / Known limitations

1. **Una sola partición en el pipeline principal.** `experimentos.repeticiones()` repite el pipeline con varias semillas (cambian usuarios, corte y muestra del perceptrón; no la inicialización del SOM/K-medias/pesos). Las diferencias pequeñas no son concluyentes sin repeticiones. / *One partition in the main pipeline; use `repeticiones()` for variability.*
2. **La evaluación por Top-5 depende del protocolo.** Con negativas al azar, `Más votadas` está inflado (las ocultas tienden a ser populares y las negativas al azar no). Los modos `operativo` y `catalogo` existen para no depender de ese muestreo. / *Random negatives inflate the most-rated baseline; use the operational and full-catalog modes.*
3. **Residuo de fuga.** El mapa (solo usa el genoma) y los centroides de K-medias se ajustan con todos los usuarios de entrenamiento; una sola calificación influye de forma despreciable pero no nula. La estandarización de la preferencia afectiva usa estadísticas de todos los usuarios. / *Residual leakage through fitted SOM/K-means centroids and VAD standardization.*
4. **Corte temporal por usuario, no global.** Se ocultan las calificaciones más recientes de cada usuario, pero distintos usuarios pueden estar en épocas distintas. / *Per-user, not global, temporal split.*
5. **Todas las películas de una neurona reciben la misma estimación** (el perceptrón solo conoce su zona). Los empates se rompen al azar. Es el costo de la interpretabilidad del mapa. Ver 3.1. / *Movies in one neuron share an estimate.*
6. **K-medias trata las zonas sin calificaciones como 0 (gusto promedio).** Es una decisión de diseño, documentada; ver 3.2. / *Unobserved zones are treated as average preference.*
7. **Los segmentos (k = 4) son operativos, no «descubiertos».** `seleccion_k.csv` permite juzgar si hay estructura (silhouette bajo y ARI alto indican segmentos estables pero poco separados). / *Segments are operational.*
8. **VAD.** (a) El léxico cubre ≈ 77 % de las etiquetas del genoma y solo en inglés. (b) Las etiquetas «parciales» promedian el VAD de sus palabras (los nombres propios y las negaciones, como *not funny*, no se tratan; se marcan en `cobertura_etiquetas.csv`). (c) La mejora por VAD es **preliminar**: una partición por semilla, sin estudio con personas. No se afirma que el VAD mejore la recomendación en general. / *VAD coverage, partial matches and preliminary evidence.*
9. **Mood-match.** Es un ranking entre candidatas con un mapeo heurístico palabra→percentil→película que **no ha sido validado con usuarios**. / *Mood mapping is an unvalidated heuristic.*
10. **No es comparable con sistemas industriales.** Mismo protocolo y datos, pero distinto presupuesto de entrenamiento, sin búsqueda de hiperparámetros y con implementaciones propias (más lentas). La comparación controlada reduce, no elimina, esa diferencia (CineMap sigue construyendo el perfil con todas las calificaciones de entrenamiento del usuario). / *Industry comparison is a reference, not a benchmark.*
11. **Tamaño.** 5,000 usuarios y 20,000 pares de entrenamiento por el costo de Python puro. / *Sample size set by pure-Python cost.*
12. **Arranque en frío: quiénes son los «usuarios nuevos».** Solo son elegibles usuarios con ≥ max(s) + 10 = 60 calificaciones en MovieLens (hace falta que sobren para ocultar). Son nuevos *para el modelo* pero usuarios activos; no representan a quien se registra y no pasa de unas pocas calificaciones. El soporte se elige de dos maneras (`aleatorio`: un subconjunto al azar de lo que calificará; `cronologico`: sus s primeras calificaciones por fecha) y se reportan por separado; el cronológico es el más cercano a un usuario real que empieza. / *Cold-start users have ≥ 60 ratings; support is random or chronological and both are reported.*
13. **Arranque en frío: RMSE micro y macro.** El RMSE agregado («micro») da más peso a quien tiene más calificaciones ocultas; el promedio por usuario («macro») y el % de usuarios en que CineMap supera a cada referencia muestran si la mejora es general o la impulsan unos pocos usuarios. / *Micro vs macro RMSE.*
14. **Comparación pareada.** La diferencia por usuario (cada usuario pesa igual) no es igual a la diferencia entre los RMSE agregados de la tabla principal (pesan más los usuarios con más calificaciones); ambas se reportan. En ranking, los modelos se comparan sobre los mismos usuarios con inferencia por clusters: como las semillas sortean usuarios de la misma población, un usuario puede repetirse entre semillas, así que sus diferencias se promedian primero y el análisis sigue con una observación por usuario único (mismo peso para cada usuario, no para cada par usuario-semilla). El IC es un bootstrap de usuarios y el valor p una permutación por inversión de signos de la diferencia de cada usuario (mínimo reportable 1/(N_PERMUTACIONES + 1) = 0.0001); después se aplica Holm. / *Per-user vs aggregate differences; paired bootstrap for ranking.*
15. **Calidad del SOM.** Además del cambio entre épocas (convergencia) se reportan el error de cuantización y el topográfico con una referencia al azar (neuronas en posiciones aleatorias de la rejilla). El silhouette se calcula con una muestra de `N_SILHOUETTE` = 2,000 de los 5,000 usuarios (cuesta O(n²)). / *SOM quality metrics; silhouette uses a 2,000-user sample.*
16. **Desempate.** Las películas de una neurona tienen la misma estimación; tanto la evaluación como la recomendación (y la demo) rompen los empates al azar con semilla fija. No se usa popularidad para desempatar porque eso modificaría el método (ver trabajo futuro). / *Ties are broken at random with a fixed seed in evaluation, recommendation and the demo.*
17. **Línea base «película + sesgo del usuario».** Está en el experimento de arranque en frío (donde supera a CineMap) pero no en la tabla principal de RMSE. / *The movie + user-bias baseline appears only in the cold-start experiment.*
18. **Léxico NRC VAD: conteo de términos.** El programa reporta cuántas filas tiene el archivo y cuántos términos únicos retiene (`lexico_conteo.csv`); no se afirma una causa de la diferencia con el número de entradas publicado sin haberla medido. / *Lexicon row counts are reported; no unverified explanation is given.*
19. **RMSE y MAE sobre todas las calificaciones ocultas.** `N_PARES_PRUEBA = 0` (valor por defecto) evalúa con TODAS las calificaciones ocultas (20 % de cada usuario); un valor n > 0 las reduce a una muestra aleatoria de n con semilla fija y solo sirve para pruebas rápidas. La corrida principal, la extensión VAD y la comparación con la industria usan el mismo conjunto. / *RMSE/MAE use all held-out ratings by default.*
20. **Cobertura.** Es la *cobertura del catálogo*: fracción de TODAS las películas con genoma (13,816) que se recomiendan al menos una vez a algún usuario evaluado; el denominador no cambia con el modo (en `operativo` solo se puede recomendar el conjunto de candidatas, por lo que su techo es menor que 1). / *Catalog coverage; the denominator is the whole genome catalog in every mode.*

## 3. Decisiones de diseño y su justificación / Design decisions and rationale

1. **Mapa de Kohonen sobre el genoma completo, sin información por película adicional.** Propósito: interpretabilidad (un mapa de 8×8 que se puede mirar) y el pipeline del curso. Costo: pérdida de resolución por película. Se mide con `evaluar_ranking` (empates al azar) y con la ablación; no se añade información por película porque eso sería otro modelo (ver 4.1).
2. **Zonas sin datos = promedio del segmento (K-medias) en la entrada, y 0 en el perfil que alimenta K-medias.** Durante el entrenamiento de K-medias, una zona sin observar queda representada por 0 y participa en la distancia como una coordenada de valor 0: el algoritmo no la distingue de una preferencia neutra observada. El conteo de calificaciones por zona se conserva y se usa después, al completar el perfil. Alternativas más fieles a los datos faltantes (indicadores, pesos por confianza, K-medias ponderado) cambian el modelo y quedan como trabajo futuro (4.2).
3. **k = 4.** Elegido con el criterio del codo y la lectura de los segmentos; v2 agrega silhouette, Davies-Bouldin y estabilidad para que el lector pueda juzgarlo. Los segmentos se describen como operativos.
4. **Entrenamiento con 20,000 pares.** Python puro; se documenta como limitación y se compara con un entrenamiento igualado.
5. **Léxico NRC VAD sin redistribuir.** La demo lo descarga al arrancar para cada instancia; el repositorio no lo contiene.

## 4. Trabajo futuro / Future work (fuera del alcance de esta versión / out of scope for this version)

1. **Información por película (v2 del modelo).** Comparar (A) solo neurona (el modelo actual), (B) neurona + genoma reducido (PCA/autocodificador) y (C) genoma completo; añadir sesgo o embedding de película, distancia al centroide de la neurona.
2. **Datos faltantes en el perfil.** Indicadores de «zona no observada», pesos de confianza por número de calificaciones, encogimiento (shrinkage) hacia el segmento, K-medias ponderado o con datos faltantes.
3. **VAD.** Tratar coincidencias parciales con niveles de confianza (y «sin coincidencia» como dato faltante, no como promedio de palabras); manejo de negaciones y nombres propios; validar el mapeo de ánimo con un estudio con personas; análisis con múltiples particiones y más usuarios en todas las métricas.
4. **Corte temporal global** (todos los usuarios con la misma fecha de corte) y evaluación fuera de línea con registros de interacción reales.
5. **Entrenamiento a mayor escala** (versión vectorizada/por lotes del perceptrón) para igualar el presupuesto de los métodos industriales y búsqueda de hiperparámetros para todos.
6. **Diversidad con géneros** (hoy se mide como distancia entre zonas del mapa) y evaluación de calidad percibida.
7. **Línea base «película + sesgo del usuario»** (regularizada) en la tabla principal de RMSE, para una versión académica.
8. **Desempate por popularidad o por el VAD de la película** en la recomendación y la demo, medido contra el desempate al azar.
9. **Cold start con calificaciones más escasas:** usuarios nuevos con menos de 60 calificaciones en total (hoy no es posible porque hay que ocultar para evaluar); requeriría otra fuente de datos o un protocolo en línea.

## 5. Cómo reproducir el protocolo v2 / How to reproduce v2

```bash
python run_cinemap.py                                   # pipeline principal (4 modos, selección de k, historial en estrellas, calidad del SOM)
CINEMAP_SPLIT=temporal CINEMAP_OUT_DIR=resultados_temporal python run_cinemap.py   # (Windows: ver README)
python run_experimentos.py todo                         # ablación + arranque en frío (soporte aleatorio y cronológico)
python run_experimentos.py repeticiones                 # 3 semillas completas
CINEMAP_N_USUARIOS_EVAL_VAD=1000 python run_vad.py      # extensión VAD: pareado en RMSE y ranking, Holm, sensibilidad, modelos (ex)
python run_industria.py                                 # comparación (todas las calificaciones)
python run_industria.py --igualar-datos                 # comparación controlada (mismas N calificaciones para todos)
```

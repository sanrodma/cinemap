# Limitaciones, decisiones de diseño y trabajo futuro / Limitations, design decisions and future work

> **Estado / Status.** Este documento describe el protocolo de evaluación **v2** (este repositorio). Las cifras de los reportes PDF
> corresponden al protocolo **v1** hasta que se vuelva a ejecutar todo; las diferencias entre v1 y v2 están en la sección 1.
> *This document describes evaluation protocol **v2** (this repository). The numbers in the PDF reports come from protocol **v1**
> until everything is re-run; the v1→v2 differences are in section 1.*

## 1. Qué cambió de v1 a v2 / What changed from v1 to v2

| Tema / Topic | v1 | v2 |
|---|---|---|
| Perfil de entrenamiento / Training profile | Incluía la calificación que se predice (fuga leve) / included the rating being predicted (mild leakage) | Leave-one-out exacto por par: `nucleo.caracteristicas_sin_fuga`, `vad.preferencia_afectiva_loo` (`CINEMAP_PERFIL_SIN_FUGA=0` reproduce v1) |
| "Error" del perceptrón / Perceptron "error" | Norma L1 de los deltas de salida (incluye la derivada de la sigmoide) / L1 norm of output deltas | Se conserva por compatibilidad, pero se reporta **MAE y RMSE en estrellas** (entrenamiento y validación) por época: `historial_pmc.csv`, `error_pmc_estrellas.png` |
| Paro del entrenamiento / Stopping | 40 épocas fijas / 40 fixed epochs | Paro temprano por RMSE de validación (paciencia 5) y restauración de los mejores pesos |
| Derivadas / Gradients | Sin verificación / unchecked | `nucleo.verificar_gradiente()` compara con diferencias finitas (prueba automática) |
| Convergencia del SOM / SOM convergence | Norma 1 de la **matriz** de cambios | Mayor desplazamiento de **una** neurona (`axis=1`); se reporta si paró por tolerancia o por el tope de épocas |
| Candidatas del Top-5 / Top-5 candidates | Ocultas + 99 negativas al azar | 4 modos sobre los mismos usuarios: `muestra` (original), `muestra_dificil`, `operativo` (mismas candidatas que el recomendador real) y `catalogo` (todo el catálogo no visto) |
| Métricas de ranking / Ranking metrics | HitRate@5, Precision@5 | + Recall@5, NDCG@5, cobertura, novedad, diversidad de zonas; línea base nueva «mejor calificada (media bayesiana)» además de «más popular» |
| Empates / Ties | Orden arbitrario | Al azar (importa porque las películas de una neurona tienen la misma estimación) |
| Elección de k / Choice of k | Solo codo (SSE) | + silhouette, Davies-Bouldin y estabilidad (ARI entre 5 inicializaciones): `seleccion_k.csv` |
| Corte de prueba / Split | Aleatorio | Aleatorio o temporal por usuario (`CINEMAP_SPLIT=temporal`) |
| Arranque en frío / Cold start | Perfil con el 80 % de usuarios con ≥ 50 calificaciones | Experimento con usuarios **nunca vistos al entrenar** y soportes de 2, 5, 10, 20 y 50 calificaciones (`run_experimentos.py frio`) |
| Aportes de cada pieza / Component contribution | — | Ablaciones con el mismo perceptrón (`run_experimentos.py ablacion`) |
| Comparación con la industria / Industry comparison | SVD y red con todas las calificaciones; CineMap con 20,000 pares | Se mantiene, y se agrega la **comparación controlada** `--igualar-datos` (mismas N calificaciones para todos), todos los modos de evaluación y la latencia para un usuario nuevo |
| Extensión VAD / VAD extension | 300 usuarios; IC 95 % sin corrección | 1,000 usuarios (configurable), p-valor bootstrap con **corrección de Holm**, perfil sin fuga, peso por tipo de coincidencia y sensibilidad «solo coincidencias exactas» |
| Demo | «Mood match (%)» | «Mood-match percentile»: percentil de ranking entre las candidatas, no una probabilidad |
| Descarga de MovieLens / Download | Sin verificación | MD5 verificado antes de descomprimir (el publicado por GroupLens o `CINEMAP_MD5_DATOS`) |

## 2. Limitaciones conocidas / Known limitations

1. **Una sola partición en el pipeline principal.** `experimentos.repeticiones()` repite el pipeline con varias semillas (cambian usuarios, corte y muestra del perceptrón; no la inicialización del SOM/K-medias/pesos). Hasta que se ejecute, las diferencias pequeñas no son concluyentes. / *One partition in the main pipeline; use `repeticiones()` for variability.*
2. **La evaluación por Top-5 depende del protocolo.** Con negativas al azar, «lo más popular» está inflado (las ocultas tienden a ser populares y las negativas al azar no). Los modos `operativo` y `catalogo` existen para no depender de ese muestreo. / *Random negatives inflate the popularity baseline; use the operational and full-catalog modes.*
3. **Residuo de fuga.** El mapa (solo usa el genoma) y los centroides de K-medias se ajustan con todos los usuarios de entrenamiento; una sola calificación influye de forma despreciable pero no nula. La estandarización de la preferencia afectiva usa estadísticas de todos los usuarios. / *Residual leakage through fitted SOM/K-means centroids and VAD standardization.*
4. **Corte temporal por usuario, no global.** Se ocultan las calificaciones más recientes de cada usuario, pero distintos usuarios pueden estar en épocas distintas. / *Per-user, not global, temporal split.*
5. **Todas las películas de una neurona reciben la misma estimación** (el perceptrón solo conoce su zona). Los empates se rompen al azar. Es el costo de la interpretabilidad del mapa. Ver 3.1. / *Movies in one neuron share an estimate.*
6. **K-medias trata las zonas sin calificaciones como 0 (gusto promedio).** Es una decisión de diseño, documentada; ver 3.2. / *Unobserved zones are treated as average preference.*
7. **Los segmentos (k = 4) son operativos, no «descubiertos».** `seleccion_k.csv` permite juzgar si hay estructura (silhouette bajo y ARI alto indican segmentos estables pero poco separados). / *Segments are operational.*
8. **VAD.** (a) El léxico cubre ≈ 77 % de las etiquetas del genoma y solo en inglés. (b) Las etiquetas «parciales» promedian el VAD de sus palabras (los nombres propios y las negaciones, como *not funny*, no se tratan; se marcan en `cobertura_etiquetas.csv`). (c) La mejora por VAD es **preliminar**: una partición por semilla, sin estudio con personas. No se afirma que el VAD mejore la recomendación en general. / *VAD coverage, partial matches and preliminary evidence.*
9. **Mood-match.** Es un ranking entre candidatas con un mapeo heurístico palabra→percentil→película que **no ha sido validado con usuarios**. / *Mood mapping is an unvalidated heuristic.*
10. **No es comparable con sistemas industriales.** Mismo protocolo y datos, pero distinto presupuesto de entrenamiento, sin búsqueda de hiperparámetros y con implementaciones propias (más lentas). La comparación controlada reduce, no elimina, esa diferencia (CineMap sigue construyendo el perfil con todas las calificaciones de entrenamiento del usuario). / *Industry comparison is a reference, not a benchmark.*
11. **Tamaño.** 5,000 usuarios y 20,000 pares de entrenamiento por el costo de Python puro. / *Sample size set by pure-Python cost.*

## 3. Decisiones de diseño y su justificación / Design decisions and rationale

1. **Mapa de Kohonen sobre el genoma completo, sin información por película adicional.** Propósito: interpretabilidad (un mapa de 8×8 que se puede mirar) y el pipeline del curso. Costo: pérdida de resolución por película. Se mide con `evaluar_ranking` (empates al azar) y con la ablación; no se añade información por película porque eso sería otro modelo (ver 4.1).
2. **Zonas sin datos = promedio del segmento (K-medias) en la entrada, y 0 en el perfil que alimenta K-medias.** Alternativas más fieles a los datos faltantes (indicadores, pesos por confianza, K-medias ponderado) cambian el modelo y quedan como trabajo futuro (4.2).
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

## 5. Cómo reproducir el protocolo v2 / How to reproduce v2

```bash
python run_cinemap.py                                   # pipeline principal (4 modos de evaluación, selección de k, historial en estrellas)
CINEMAP_SPLIT=temporal CINEMAP_OUT_DIR=resultados_temporal python run_cinemap.py
python run_experimentos.py todo                         # ablación + arranque en frío
python run_experimentos.py repeticiones                 # 3 semillas completas
CINEMAP_N_USUARIOS_EVAL_VAD=1000 python run_vad.py      # extensión VAD con Holm y diagnósticos
python run_industria.py                                 # comparación (todas las calificaciones)
python run_industria.py --igualar-datos                 # comparación controlada (mismas N calificaciones para todos)
```

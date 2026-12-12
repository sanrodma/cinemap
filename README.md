# CineMap: recomendación de películas con un SOM, K-medias y un MLP

**Español** · [English](README.en.md)

[![CI](https://github.com/sanrodma/cinemap/actions/workflows/ci.yml/badge.svg)](https://github.com/sanrodma/cinemap/actions/workflows/ci.yml)
[![Demo en Hugging Face](https://img.shields.io/badge/demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/chicotillox/cinemap)

**ES** Sistema de recomendación para usuarios nuevos o con pocas calificaciones, construido con tres algoritmos
programados desde cero en NumPy (mapa autoorganizado de Kohonen, K-medias y perceptrón multicapa) sobre
MovieLens 25M. Incluye una extensión que mide qué aporta el léxico afectivo NRC VAD frente al genoma de etiquetas,
y una comparación contra métodos de la industria (scikit-learn, Surprise, PyTorch).
**EN** Cold-start movie recommender built from scratch with a Kohonen SOM, K-means and a multilayer perceptron
(NumPy) on MovieLens 25M, with an NRC VAD (valence–arousal–dominance) extension and a benchmark against
scikit-learn, Surprise and PyTorch.

> Proyecto final de *IDI2: Introducción al aprendizaje automático* (ITESO, Maestría en Ciencia de Datos, otoño 2026,
> profesor Fernando Becerra). El objetivo no es superar a los sistemas industriales, sino mostrar qué aporta cada
> método clásico y dónde se queda corto. Reporte completo: [español](docs/CineMap_reporte_final.pdf) · [English](docs/CineMap_final_report_EN.pdf).

## Cómo funciona

```
Genoma (1,128 rasgos por película)
        │  Paso 1: Kohonen 8×8  → cada película cae en una de 64 zonas del mapa
        ▼
Calificaciones del usuario ──► Paso 2: perfil = gusto promedio (centrado) por zona
        │  Paso 3: K-medias (k = 4) agrupa perfiles; las zonas sin datos se rellenan con el segmento
        ▼
Paso 4: perceptrón multicapa (73 entradas, 12 neuronas ocultas) estima la calificación
        ▼
Paso 5: Top-5 de películas no vistas con mayor calificación estimada
```

## Resultados principales (protocolo v2, datos reales)

Cifras de la **versión final** (protocolo v2 más las correcciones de la segunda auditoría: perfil sin fuga, paro temprano, 4 modos de evaluación, arranque en frío con usuarios nunca vistos, ablaciones, pruebas pareadas con corrección de Holm y calidad del mapa). El reporte
PDF las detalla, con todas las métricas por tabla y un resumen de las revisiones que llevaron a estos resultados. Ver también [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md).

| Modelo | RMSE (menor es mejor) | Hit Rate@5 (muestra) | NDCG@5 (catálogo) |
|---|---|---|---|
| A: genoma (CineMap) | 0.883 ± 0.005 | 0.673 | 0.004 |
| B: VAD puro | 0.938 ± 0.004 | 0.588 | 0.003 |
| B+: VAD + preferencia afectiva | 0.921 ± 0.005 | 0.498 | 0.000 |
| A+VAD (genoma + VAD) | 0.872 ± 0.002 | 0.783 | 0.013 |
| Media del usuario / de la película | 0.945 / 0.957 | – | – |
| Más votadas (ranking por número de calificaciones) | – | 0.968 | 0.201 |
| Azar | 1.943 | 0.480 | 0.002 |

*Cómo leer la tabla.* Resume el experimento del VAD: tres semillas sobre la misma partición de datos (cambian la inicialización del mapa y del perceptrón y el sorteo de los usuarios de evaluación); el RMSE usa las 219,895 calificaciones ocultas, y el Hit Rate y el NDCG, 1,000 usuarios por semilla. Por eso el RMSE de A (0.883 ± 0.005) difiere ligeramente del 0.879 de la corrida principal (que es el valor de la semilla 42 de esta tabla) y del 0.877 ± 0.004 de las repeticiones del pipeline principal, que además vuelven a muestrear usuarios y partición. El RMSE mide la predicción de calificaciones y el Hit Rate y el NDCG miden la calidad de la recomendación; las dos cosas no coinciden.

Lectura honesta:

- El perceptrón **sí mejora la predicción de calificaciones** frente a las medias (RMSE 0.879 contra 0.945, semilla 42; estable entre tres semillas y con corte temporal).
- **No recomienda mejor que las películas más votadas**, y con las candidatas reales del recomendador su Hit Rate@5 (0.047) es igual al del azar (0.053): todas las películas de una neurona reciben la misma estimación y el Top-5 se decide al azar dentro de la zona. El protocolo v1 (negativas al azar) ocultaba esto.
- En **arranque en frío** (usuarios con al menos 60 calificaciones cuyo historial se trunca a s = 2 a 50) supera a la media de las calificaciones del propio usuario (gana en 57 % a 74 % de los usuarios), pero no a la regla sencilla «media suavizada de la película + sesgo del usuario» con ningún s (gana en solo 25 % a 37 % de los usuarios).
- El VAD **no sustituye** al genoma; como entrada adicional el RMSE baja 0.012 estrellas por usuario (IC 95 %: 0.011 a 0.013; Holm p = 0.0007) y el Hit Rate@5 sube en los tres modos (+0.032 con el catálogo completo, p de Holm 0.0007; sigue muy por debajo de las más votadas), cambia el tono emocional de las listas y representa cada película con 3 números en lugar de 1,128. Es evidencia **preliminar** (una partición, sin estudio con personas).
- El segmento de K-medias, como entrada, no aporta nada visible en la ablación.
- Calidad del mapa de Kohonen: error de cuantización de 3.24 (79.6 % de la distancia al centro global) y error topográfico de 0.222 (0.900 con neuronas en posiciones al azar).

## Demo

La demo ([Hugging Face Space](https://huggingface.co/spaces/chicotillox/cinemap) o `python app.py`) tiene la interfaz en inglés y ofrece dos formas de pedir recomendaciones. La principal es el estado de ánimo; el gusto es opcional, y se pueden combinar:

- **Estado de ánimo (principal).** Elige palabras como *calm*, *excited* o *lonely*. Cada palabra tiene valencia, activación y dominancia en el léxico NRC VAD; se ubica el percentil medio de tus palabras en el léxico y se buscan las películas cuyo VAD (calculado con las etiquetas del genoma) esté en ese mismo percentil de la distribución de películas. Se muestra el «Mood-match percentile»: un percentil de ranking entre las candidatas (a cuántas candidatas les gana esa película en cercanía a tu ánimo), no la probabilidad de que te guste.
- **Gusto (opcional).** Escribe el título de una película: la lista de coincidencias se llena mientras escribes, se recorre con scroll y se agrega con un clic, con el nivel elegido (*Loved it*, 5 estrellas, o *Liked it*, 4). Para lo que **no** te gustó, recordar es difícil, así que la demo propone diez películas muy conocidas de zonas distintas del mapa y marcas las que viste y no disfrutaste.
- **Ambas.** La puntuación combina la calificación estimada por el perceptrón y la cercanía al ánimo. Un deslizador (de *Use only taste* a *Use only mood*, con *Use taste and mood* al centro) fija el peso de cada una; solo se activa cuando hay palabras de ánimo y un perfil de gusto completo.

**Requisitos del gusto.** El perfil se calcula con calificaciones relativas a tu propio promedio, así que se necesitan **al menos 2 películas en total y al menos 2 niveles distintos de calificación**: mezcla *Loved it* y *Liked it*, o marca también alguna película que no te gustó (si todas tus películas tienen el mismo nivel, este paso es obligatorio). Se recomiendan 5 o más y el máximo es 30. El botón *Recommend* permanece desactivado, con un mensaje que explica qué falta, mientras no se cumplan. Son mínimos técnicos del modelo: no se midió cómo cambia la calidad de las recomendaciones con el número de películas.

El resultado incluye el Top-5, el **mapa de géneros** de las películas como referencia y **tu perfil sobre ese mismo mapa**, con las zonas de las recomendaciones numeradas; con ánimo, también un gráfico de valencia contra activación.

El Space descarga MovieLens 25M y el léxico NRC VAD al iniciar (ninguno se redistribuye) y guarda el modelo entrenado en un caché, de modo que los reinicios posteriores son rápidos mientras el caché exista; si el léxico no se puede descargar, la demo funciona sin la parte de ánimo y el gusto pasa a ser obligatorio. La conversión de palabras de ánimo a películas es una heurística que **no se ha validado con usuarios**.

## Comparación con la industria

`run_industria.py` entrena, con las mismas calificaciones y evaluando con las mismas candidatas, los siguientes métodos:

| Método | Biblioteca | Qué responde |
|---|---|---|
| CineMap (Kohonen + K-medias + perceptrón) | NumPy propio | línea base del curso |
| MLP único | scikit-learn `MLPRegressor` | ¿hace falta el mapa y los segmentos? Usa genoma de la película + perfil de contenido del usuario + media del usuario |
| Factorización de matrices SVD | Surprise | método clásico de la industria (solo usuario, película y calificación) |
| Red con embeddings | PyTorch (opcional) | enfoque neuronal de la industria |

Mide RMSE, Hit Rate@5, Precisión@5 y tiempos de entrenamiento y predicción (eficacia y eficiencia). Los resultados se
guardan en `resultados/industria/` (`.csv`, `.md` y `.png`).

Resultados (una partición, semilla 42, 300 usuarios para el Top-5; un solo equipo). Comparación con **todas** las calificaciones de entrenamiento:

| Método | Entrenamiento | RMSE | Hit Rate@5 (muestra) | NDCG@5 (catálogo) | Entrenamiento (s) | Predicción (s) |
|---|---|---|---|---|---|---|
| CineMap (NumPy propio) | 20,000 pares | 0.879 | 0.673 | 0.002 | 37.7 | 0.161 |
| MLP único (scikit-learn) | 20,000 pares | 0.859 | 0.817 | 0.004 | 21.3 | 3.590 |
| SVD (Surprise) | 869,653 | **0.824** | 0.913 | 0.088 | 4.5 | 0.361 |
| Red con embeddings (PyTorch) | 869,653 | 0.854 | 0.910 | 0.032 | 7.5 | 0.026 |
| Media del usuario | – | 0.945 | – | – | – | – |
| Media de la película | – | 0.957 | – | – | – | – |
| Más votadas | – | – | **0.967** | **0.201** | – | – |
| Azar | – | 1.938 | 0.490 | 0.001 | – | – |

Comparación **controlada** (`--igualar-datos`: las mismas 20,000 calificaciones para los métodos externos): RMSE de 0.879 (CineMap), 1.181 (MLP único), 0.957 (SVD) y 1.041 (embeddings); en NDCG@5 con el catálogo, CineMap es el último (0.002 contra 0.100 de SVD). Recomendar a un usuario nuevo con 10 calificaciones tarda 8.4 ms (percentil 95: 9.0 ms).

Con los mismos 20,000 pares, un MLP único supera a CineMap (poco en RMSE, mucho en Top-5): el mapa y los segmentos no mejoran la precisión (su valor es
la interpretabilidad y el manejo del usuario nuevo, que no se midió). SVD es el más preciso y rápido, pero usa 43 veces más
calificaciones. «Más votadas» sigue ganando en Top-5. Es una referencia, no un benchmark: una partición, una semilla y sin búsqueda de hiperparámetros.

## Instalación

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/sanrodma/cinemap.git
cd cinemap
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # núcleo
pip install -r requirements-demo.txt                      # + demo (Gradio)
pip install -r requirements-benchmark.txt                 # + comparación con la industria
```

## Datos y licencias (importante)

| Recurso | Cómo se obtiene | Redistribución |
|---|---|---|
| **MovieLens 25M** (GroupLens) | **Automática:** el programa lo descarga de `files.grouplens.org` a `data/ml-25m` la primera vez (~250 MB) | No permitida: por eso no está en el repositorio |
| **NRC VAD Lexicon v2.1** (Mohammad, 2025) | **`app.py` (demo): automática** desde el sitio del NRC. **`run_vad.py`: manual**, descárgalo de <https://saifmohammad.com/WebPages/nrc-vad.html> y guarda `NRC-VAD-Lexicon-v2.1.txt` en `data/` (o define `CINEMAP_LEXICO_VAD`) | No permitida; uso no comercial (investigación y educación) |

Si la descarga automática falla (por ejemplo, `CERTIFICATE_VERIFY_FAILED`), ejecuta `pip install certifi` y vuelve a intentar; si persiste, baja <https://files.grouplens.org/datasets/movielens/ml-25m.zip> con el navegador y guárdalo como `data/ml-25m.zip` (el programa lo descomprime solo).

Antes de descomprimir, el programa verifica el MD5 del zip de MovieLens (el que publica GroupLens, o el de `CINEMAP_MD5_DATOS`).

**Condiciones de uso de MovieLens** (según el README oficial de GroupLens): debe citarse el conjunto de datos; no puede redistribuirse sin permiso aparte; no puede usarse con fines comerciales o con ingresos sin permiso previo de un profesor del proyecto GroupLens Research (Universidad de Minnesota); y no puede sugerirse que la Universidad de Minnesota o GroupLens respaldan este proyecto. CineMap es un proyecto académico y no comercial, y no redistribuye los datos. Consulta los términos vigentes en <https://files.grouplens.org/datasets/movielens/ml-25m-README.html>.

Si usas los datos, cita a Harper y Konstan (2015) y, por usar el genoma de etiquetas, a Vig, Sen y Riedl (2012); si usas el léxico, a Mohammad (2025). La licencia MIT (ver [`LICENSE`](LICENSE)) cubre **solo el
código de CineMap**; **no** cubre MovieLens ni el léxico NRC VAD (ver [`NOTICE.md`](NOTICE.md)). Atribución: *NRC VAD Lexicon v2.1,
Saif M. Mohammad, National Research Council Canada*.

## Uso

```bash
python run_cinemap.py          # pipeline completo: mapa, perfiles, segmentos, perceptrón, validación
python run_vad.py              # extensión NRC VAD (modelos A, B, B+, A+VAD; 3 semillas)
python run_industria.py        # comparación con MLP único, SVD y red con embeddings
python run_industria.py --omitir torch               # sin PyTorch
python run_industria.py --muestras-mlp 100000        # MLP único con más muestras
python run_experimentos.py todo        # validación v2: ablaciones + arranque en frío real (usuarios nunca vistos al entrenar)
python run_experimentos.py repeticiones  # el pipeline con 3 semillas (media ± desviación)
CINEMAP_SPLIT=temporal CINEMAP_OUT_DIR=resultados_temporal python run_cinemap.py   # corte temporal por usuario
python run_industria.py --igualar-datos              # comparación controlada: mismas N calificaciones para todos
python app.py                  # demo web en http://127.0.0.1:7860 (entrena el modelo la primera vez; interfaz en inglés)
pytest                         # pruebas con datos sintéticos (no descargan MovieLens)
```

Con los datos y parámetros por defecto, `run_cinemap.py` tarda del orden de minutos en Python puro (la lectura de
`ratings.csv` es la parte más lenta); `run_vad.py` entrena 12 modelos (3 semillas × 4) y puede tardar decenas de minutos.
Salidas en `resultados/`.

## Configuración

Todos los parámetros están en [`cinemap/config.py`](cinemap/config.py) y se pueden sobrescribir con variables de
entorno `CINEMAP_*` sin editar código, por ejemplo:

```bash
CINEMAP_N_USUARIOS=1000 CINEMAP_SEMILLA=7 python run_cinemap.py       # Linux / macOS
$env:CINEMAP_N_USUARIOS=1000; python run_cinemap.py                   # Windows PowerShell
```

| Variable | Por defecto | Qué controla |
|---|---|---|
| `CINEMAP_DATA_DIR` | `./data` | dónde se descargan los datos |
| `CINEMAP_OUT_DIR` | `./resultados` | carpeta de salidas |
| `CINEMAP_LEXICO_VAD` | `./data/NRC-VAD-Lexicon-v2.1.txt` | ruta del léxico |
| `CINEMAP_SEMILLA` | 42 | semilla |
| `CINEMAP_N_USUARIOS` | 5000 | usuarios muestreados |
| `CINEMAP_ANCHO_MAPA` / `ALTO_MAPA` | 8 / 8 | tamaño del mapa de Kohonen |
| `CINEMAP_K_SEGMENTOS` | 4 | segmentos de gusto |
| `CINEMAP_NEURONAS_OCULTAS` | 12 | neuronas ocultas del perceptrón |
| `CINEMAP_MOSTRAR_GRAFICAS` | false | abrir las figuras en pantalla |

## Estructura

```
cinemap/
├── cinemap/
│   ├── config.py      parámetros y rutas (variables de entorno CINEMAP_*)
│   ├── nucleo.py      Kohonen, K-medias, perceptrón, evaluación y pipeline (ejecutar)
│   ├── vad.py         extensión NRC VAD (modelos A, B, B+, A+VAD)
│   ├── industria.py   MLP único, SVD (Surprise) y red con embeddings (PyTorch)
│   ├── experimentos.py arranque en frío real, ablaciones y repeticiones con semillas
│   └── demo.py        lógica de la demo (Gradio)
├── run_cinemap.py  run_vad.py  run_industria.py  run_experimentos.py  app.py
├── NOTICE.md  requirements-lock.txt
├── tests/             pruebas con datos sintéticos
├── docs/              reporte final y guía de publicación
├── huggingface/       README del Space
└── .github/workflows/ CI y sincronización con Hugging Face
```

## Limitaciones

Lista completa, decisiones de diseño y trabajo futuro: [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md). Lo esencial:

- Las cifras son del protocolo v2 (perfil sin fuga, paro temprano, cuatro modos de Top-5). Una sola partición en el pipeline principal; las repeticiones con 3 semillas no cambian la inicialización del mapa.
- `Más votadas` gana en Top-5 con negativas al azar; los modos `operativo` y `catalogo` existen para no depender de ese muestreo. Con las candidatas reales, el Top-5 de CineMap está al nivel del azar.
- Arranque en frío: los «usuarios nuevos» tienen ≥ 60 calificaciones en MovieLens (usuarios nuevos para el modelo, no recién registrados); el soporte se evalúa aleatorio y cronológico; el RMSE se reporta agregado y por usuario.
- Los empates entre películas de una neurona se rompen al azar con semilla fija, también en la demo.
- Todas las películas de una misma neurona reciben la misma estimación (costo de la interpretabilidad del mapa).
- Los segmentos (k = 4) son operativos; `seleccion_k.csv` permite juzgar si hay estructura.
- El VAD cubre ≈ 77 % de las etiquetas del genoma, solo en inglés; su aporte es preliminar y el mapeo ánimo→película es una heurística no validada con personas.
- Los algoritmos programados a mano son más lentos que los de bibliotecas; por eso se usa una muestra de 5,000 usuarios y 20,000 pares.

## Autoría y uso de IA

**Autor:** Mario A. Sánchez Rodríguez ([GitHub](https://github.com/sanrodma) · [Hugging Face](https://huggingface.co/chicotillox)).

**Contribuciones del autor:** dirección del proyecto, decisiones de diseño (Kohonen + K-medias + perceptrón multicapa), ejecución de
todos los experimentos, revisión y verificación de los resultados, y decisión sobre qué recomendaciones de revisión adoptar.

**Agradecimientos:** a Adrián Franco Tovar, por proponer la predicción con MovieLens y la incorporación del léxico VAD,
y a Pablo Keiji Teramoto Estrada, por plantear verificar si el genoma y el VAD son complementarios y no solo compararlos.
Ambos participaron en la versión del proyecto sin perceptrón, que no forma parte de este repositorio.

**Uso de IA (Claude, Anthropic), por componente:**

| Componente | Origen |
|---|---|
| Funciones base del curso (`c_ini`, `centroides`, `clase`, `fx`, `forward`, `backward`, `perceptron_mc`, `test_train`) | Del curso IDI2 (Tarea 10 y perceptrón multicapa), con modificaciones marcadas en el código |
| Pipeline CineMap, extensión VAD, comparación con la industria, demo web, validación v2, pruebas y CI | Desarrollados con asistencia sustancial de IA; el autor definió los objetivos, los revisó y ejecutó |
| Reporte y README | Redactados con asistencia de IA; el autor revisó el contenido |
| Revisión técnica y académica independiente | ChatGPT (OpenAI), como herramienta aparte de Claude: metodología estadística, matemáticas, consistencia de la implementación, interpretación, licencias, atribución y redacción |

ChatGPT **no ejecutó los experimentos ni generó cifras**; solo emitió observaciones. El autor verificó de forma independiente cada hallazgo y decidió cuáles recomendaciones adoptar.

El autor es responsable del proyecto. Declaración completa en el reporte.

## Referencias

Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM TiiS, 5*(4), 19. ·
Vig, J., Sen, S., & Riedl, J. (2012). The tag genome. *ACM TiiS, 2*(3), 13. ·
Mohammad, S. M. (2025). NRC VAD Lexicon v2. arXiv:2503.23547 ·
Mohammad, S. M. (2025). Breaking Bad: Norms for valence, arousal, and dominance for over 10k English multiword expressions. *Proceedings of IJCNLP-AACL 2025*, 1964–1988. https://doi.org/10.18653/v1/2025.ijcnlp-long.107 ·
Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8). ·
Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *RecSys '16*.

# CineMap: recomendador de películas con redes neuronales clásicas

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

## Resultados principales (corrida con los datos reales descritos en el reporte)

| Modelo | RMSE (menor es mejor) | Hit Rate@5 | Precisión@5 |
|---|---|---|---|
| A: genoma (CineMap) | 0.903 ± 0.005 | 0.664 | 0.246 |
| B: VAD puro | 0.985 ± 0.007 | 0.486 | 0.147 |
| B+: VAD + preferencia afectiva | 0.978 ± 0.005 | 0.493 | 0.143 |
| A+VAD (genoma + VAD) | 0.895 ± 0.003 | 0.713 | 0.268 |
| Media del usuario / de la película | 0.945 / 0.963 | – | – |
| Lo más popular | – | 0.968 | 0.626 |
| Azar | 1.947 | 0.498 | 0.140 |

Lectura honesta: el perceptrón mejora la predicción de calificaciones frente a las medias, pero **recomendar lo más popular
supera al sistema en Top-5**. El VAD **no sustituye** al genoma; como entrada adicional mejora el RMSE en 0.010 estrellas
(IC 95 %: 0.008 a 0.013), permite describir el tono emocional de las listas y representa cada película con 3 números
interpretables en lugar de 1,128. El Hit Rate se midió con 300 usuarios (error estándar ≈ ±0.028).

## Demo

La demo ([Hugging Face Space](https://huggingface.co/spaces/chicotillox/cinemap) o `python app.py`) tiene la interfaz en inglés y ofrece dos formas de pedir recomendaciones, que se pueden combinar:

- **Gusto.** Escribe el título de una película y elige entre las coincidencias que aparecen mientras escribes; indica si te encantó (5 estrellas) o te gustó (4). Para lo que **no** te gustó, recordar es difícil, así que la demo propone diez películas muy conocidas de zonas distintas del mapa y marcas las que viste y no disfrutaste (hay un botón para ver otras). Basta con dos niveles de calificación distintos: el perfil se calcula con calificaciones relativas a tu propio promedio.
- **Estado de ánimo.** Elige palabras como *calm*, *excited* o *lonely*. Cada palabra tiene valencia, activación y dominancia en el léxico NRC VAD; se ubica el percentil medio de tus palabras en el léxico y se buscan las películas cuyo VAD (calculado con las etiquetas del genoma) esté en ese mismo percentil de la distribución de películas. Se muestra el porcentaje de coincidencia con tu ánimo.
- **Ambas.** La puntuación combina la calificación estimada por el perceptrón y la cercanía al ánimo; un control deslizante fija el peso del ánimo (0 = solo gusto, 1 = solo ánimo).

El resultado incluye el Top-5, el **mapa de géneros** de las películas como referencia y **tu perfil sobre ese mismo mapa**, con las zonas de las recomendaciones numeradas; con ánimo, también un gráfico de valencia contra activación.

El Space descarga MovieLens 25M y el léxico NRC VAD al iniciar (ninguno se redistribuye); si el léxico no se puede descargar, la demo funciona sin la parte de ánimo. La conversión de palabras de ánimo a películas es una heurística que **no se ha validado con usuarios**.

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

Resultados (una partición, semilla 42, 300 usuarios para el Hit Rate; un solo equipo):

| Método | Entrenamiento | RMSE | Hit Rate@5 | Precisión@5 | Entrenamiento (s) | Predicción (s) |
|---|---|---|---|---|---|---|
| CineMap (NumPy propio) | 20,000 pares | 0.903 | 0.663 | 0.249 | 36.1 | 0.219 |
| MLP único (scikit-learn) | 20,000 pares | 0.859 | 0.823 | 0.345 | 23.4 | 0.277 |
| SVD (Surprise) | 869,653 | **0.827** | 0.913 | 0.513 | 4.5 | 0.036 |
| Red con embeddings (PyTorch) | 869,653 | 0.858 | 0.907 | 0.475 | 11.0 | 0.002 |
| Media del usuario | – | 0.945 | – | – | – | – |
| Lo más popular | – | 0.963 | **0.960** | **0.633** | – | – |
| Azar | – | 1.933 | 0.533 | 0.151 | – | – |

Con los mismos 20,000 pares, un MLP único supera a CineMap: el mapa y los segmentos no mejoran la precisión (su valor es
la interpretabilidad y el manejo del usuario nuevo, que no se midió). SVD es el más preciso y rápido, pero usa 43 veces más
calificaciones. «Lo más popular» sigue ganando en Top-5 porque las negativas de la evaluación son poco conocidas.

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

Si usas los datos, cita a Harper y Konstan (2015) y a Mohammad (2025). El código se publica bajo licencia MIT
(ver [`LICENSE`](LICENSE)), que **no** cubre esos datos.

## Uso

```bash
python run_cinemap.py          # pipeline completo: mapa, perfiles, segmentos, perceptrón, validación
python run_vad.py              # extensión NRC VAD (modelos A, B, B+, A+VAD; 3 semillas)
python run_industria.py        # comparación con MLP único, SVD y red con embeddings
python run_industria.py --omitir torch               # sin PyTorch
python run_industria.py --muestras-mlp 100000        # MLP único con más muestras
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
│   └── demo.py        lógica de la demo (Gradio)
├── run_cinemap.py  run_vad.py  run_industria.py  app.py
├── tests/             pruebas con datos sintéticos
├── docs/              reporte final y guía de publicación
├── huggingface/       README del Space
└── .github/workflows/ CI y sincronización con Hugging Face
```

## Limitaciones

- La evaluación usa una partición de calificaciones y 300 usuarios para el Hit Rate; el Hit Rate favorece a «lo más popular».
- Todas las películas de una misma neurona reciben la misma estimación (el perceptrón solo conoce su zona).
- El perfil de usuario incluye la calificación que se predice en entrenamiento (fuga leve).
- El VAD cubre 77 % de las etiquetas del genoma y solo en inglés.
- Los algoritmos programados a mano son más lentos que las implementaciones de bibliotecas; por eso se usa una muestra de 5,000 usuarios.

## Autoría y uso de IA

**Autor:** Mario A. Sánchez Rodríguez ([GitHub](https://github.com/sanrodma) · [Hugging Face](https://huggingface.co/chicotillox)).
Diseño de la arquitectura (Kohonen + K-medias + perceptrón multicapa), código, análisis y redacción.

**Agradecimientos:** a Adrián Franco Tovar, por proponer la predicción con MovieLens y la incorporación del léxico VAD,
y a Pablo Keiji Teramoto Estrada, por plantear verificar si el genoma y el VAD son complementarios y no solo compararlos.
Ambos participaron en la versión del proyecto sin perceptrón, que no forma parte de este repositorio.

Se usó Claude (Anthropic) como apoyo para depurar código, revisar el reporte, redactar borradores y preparar este
repositorio; el autor revisó el contenido y es responsable del proyecto. Declaración completa en el reporte.

## Referencias

Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM TiiS, 5*(4), 19. ·
Vig, J., Sen, S., & Riedl, J. (2012). The tag genome. *ACM TiiS, 2*(3), 13. ·
Mohammad, S. M. (2025). NRC VAD Lexicon v2. arXiv:2503.23547 ·
Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8). ·
Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *RecSys '16*.

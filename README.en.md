# CineMap: movie recommender with classic neural networks

[Español](README.md) · **English**

[![CI](https://github.com/sanrodma/cinemap/actions/workflows/ci.yml/badge.svg)](https://github.com/sanrodma/cinemap/actions/workflows/ci.yml)
[![Demo on Hugging Face](https://img.shields.io/badge/demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/chicotillox/cinemap)

Cold-start movie recommender built from scratch in NumPy with three classic algorithms (a Kohonen self-organizing map,
K-means and a multilayer perceptron) on MovieLens 25M. It includes an extension that measures what the NRC VAD
(valence–arousal–dominance) affective lexicon adds compared with the tag genome, and a benchmark against
scikit-learn, Surprise and PyTorch.

> Final project for *IDI2: Introduction to Machine Learning* (ITESO, Master's in Data Science, Fall 2026, professor
> Fernando Becerra). The goal is not to beat industrial systems, but to show what each classic method contributes and
> where it falls short. Full report: [English](docs/CineMap_final_report_EN.pdf) · [Spanish](docs/CineMap_reporte_final.pdf). Figures inside the report are labeled in Spanish.

## How it works

```
Tag genome (1,128 features per movie)
        │  Step 1: 8×8 Kohonen map → each movie lands in one of 64 map zones
        ▼
User ratings ──► Step 2: profile = average (centered) taste per zone
        │  Step 3: K-means (k = 4) clusters the profiles; zones without data are filled with the segment's values
        ▼
Step 4: multilayer perceptron (73 inputs, 12 hidden neurons) estimates the rating
        ▼
Step 5: Top-5 unseen movies with the highest estimated rating
```

## Main results (run with the real data described in the report)

| Model | RMSE (lower is better) | Hit Rate@5 | Precision@5 |
|---|---|---|---|
| A: genome (CineMap) | 0.903 ± 0.005 | 0.664 | 0.246 |
| B: VAD only | 0.985 ± 0.007 | 0.486 | 0.147 |
| B+: VAD + affective preference | 0.978 ± 0.005 | 0.493 | 0.143 |
| A+VAD (genome + VAD) | 0.895 ± 0.003 | 0.713 | 0.268 |
| User mean / movie mean | 0.945 / 0.963 | – | – |
| Most popular | – | 0.968 | 0.626 |
| Random | 1.947 | 0.498 | 0.140 |

Honest reading: the perceptron improves rating prediction over the means, but **recommending the most popular movies
beats the system in Top-5**. VAD **does not replace** the genome; as an extra input it lowers RMSE by 0.010 stars
(95% CI: 0.008 to 0.013), it allows describing the emotional tone of the lists, and it represents each movie with 3
interpretable numbers instead of 1,128. Hit Rate was measured on 300 users (standard error ≈ ±0.028).

## Demo

The demo ([Hugging Face Space](https://huggingface.co/spaces/chicotillox/cinemap) or `python app.py`) has an English interface and offers two ways to ask for recommendations, which can be combined:

- **Taste.** Type a movie title and pick one of the matches that appear as you type; say whether you loved it (5 stars) or liked it (4). Remembering what you did **not** like is hard, so the demo suggests ten well-known movies from different zones of the map and you tick the ones you have seen and did not enjoy (a button shows others). Two different rating levels are enough: the profile is built from ratings relative to your own average.
- **Mood.** Choose words such as *calm*, *excited* or *lonely*. Each word has valence, arousal and dominance in the NRC VAD lexicon; the average percentile of your words in the lexicon is located, and the app looks for movies whose VAD (computed from the genome tags) sits at that same percentile of the movie distribution. It shows a percentage of match with your mood.
- **Both.** The score combines the rating estimated by the perceptron and the closeness to your mood; a slider sets the mood weight (0 = taste only, 1 = mood only).

The result includes the Top-5, the **genre map** of the movies as a reference and **your profile on that same map**, with the zones of the recommendations numbered; with mood, also a valence vs. arousal chart.

The Space downloads MovieLens 25M and the NRC VAD lexicon at start-up (neither is redistributed); if the lexicon cannot be downloaded, the demo works without the mood part. Turning mood words into movies is a heuristic that has **not been validated with users**.

## Comparison with industry methods

`run_industria.py` trains the following methods on the same ratings and evaluates them on the same candidate movies:

| Method | Library | Question it answers |
|---|---|---|
| CineMap (Kohonen + K-means + perceptron) | own NumPy code | course baseline |
| Single MLP | scikit-learn `MLPRegressor` | are the map and segments needed? Uses movie genome + user content profile + user mean |
| Matrix factorization SVD | Surprise | classic industry method (user, movie and rating only) |
| Embedding network | PyTorch (optional) | neural approach used in industry |

It measures RMSE, Hit Rate@5, Precision@5 and training and prediction times (effectiveness and efficiency). Results
are saved in `resultados/industria/` (`.csv`, `.md` and `.png`).

Results (one partition, seed 42, 300 users for Hit Rate; a single machine):

| Method | Training data | RMSE | Hit Rate@5 | Precision@5 | Training (s) | Prediction (s) |
|---|---|---|---|---|---|---|
| CineMap (own NumPy) | 20,000 pairs | 0.903 | 0.663 | 0.249 | 36.1 | 0.219 |
| Single MLP (scikit-learn) | 20,000 pairs | 0.859 | 0.823 | 0.345 | 23.4 | 0.277 |
| SVD (Surprise) | 869,653 | **0.827** | 0.913 | 0.513 | 4.5 | 0.036 |
| Embedding network (PyTorch) | 869,653 | 0.858 | 0.907 | 0.475 | 11.0 | 0.002 |
| User mean | – | 0.945 | – | – | – | – |
| Most popular | – | 0.963 | **0.960** | **0.633** | – | – |
| Random | – | 1.933 | 0.533 | 0.151 | – | – |

With the same 20,000 pairs, a single MLP beats CineMap: the map and segments do not improve accuracy (their value is
interpretability and handling of new users, which was not measured). SVD is the most accurate and fastest, but uses 43
times more ratings. "Most popular" still wins in Top-5 because the evaluation negatives are little-known movies.

## Installation

Requires Python 3.10 or higher.

```bash
git clone https://github.com/sanrodma/cinemap.git
cd cinemap
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # core
pip install -r requirements-demo.txt                      # + demo (Gradio)
pip install -r requirements-benchmark.txt                 # + industry comparison
```

## Data and licenses (important)

| Resource | How to get it | Redistribution |
|---|---|---|
| **MovieLens 25M** (GroupLens) | **Automatic:** the program downloads it from `files.grouplens.org` into `data/ml-25m` the first time (~250 MB) | Not allowed: that is why it is not in the repository |
| **NRC VAD Lexicon v2.1** (Mohammad, 2025) | **`app.py` (demo): automatic** from the NRC site. **`run_vad.py`: manual**, download it from <https://saifmohammad.com/WebPages/nrc-vad.html> and save `NRC-VAD-Lexicon-v2.1.txt` in `data/` (or set `CINEMAP_LEXICO_VAD`) | Not allowed; non-commercial use (research and education) |

If the automatic download fails (for example, `CERTIFICATE_VERIFY_FAILED`), run `pip install certifi` and try again; if it
persists, download <https://files.grouplens.org/datasets/movielens/ml-25m.zip> with your browser and save it as
`data/ml-25m.zip` (the program unzips it by itself).

If you use the data, cite Harper and Konstan (2015) and Mohammad (2025). The code is released under the MIT license
(see [`LICENSE`](LICENSE)), which does **not** cover that data.

## Usage

```bash
python run_cinemap.py          # full pipeline: map, profiles, segments, perceptron, validation
python run_vad.py              # NRC VAD extension (models A, B, B+, A+VAD; 3 seeds)
python run_industria.py        # comparison with single MLP, SVD and embedding network
python run_industria.py --omitir torch               # without PyTorch
python run_industria.py --muestras-mlp 100000        # single MLP with more samples
python app.py                  # web demo at http://127.0.0.1:7860 (trains the model the first time; English interface)
pytest                         # tests with synthetic data (they do not download MovieLens)
```

With the default data and parameters, `run_cinemap.py` takes minutes in pure Python (reading `ratings.csv` is the slowest
part); `run_vad.py` trains 12 models (3 seeds × 4) and can take tens of minutes. Outputs go to `resultados/`.

Note: code identifiers, comments and console messages are in Spanish.

## Configuration

All parameters are in [`cinemap/config.py`](cinemap/config.py) and can be overridden with `CINEMAP_*` environment
variables without editing code, for example:

```bash
CINEMAP_N_USUARIOS=1000 CINEMAP_SEMILLA=7 python run_cinemap.py       # Linux / macOS
$env:CINEMAP_N_USUARIOS=1000; python run_cinemap.py                   # Windows PowerShell
```

| Variable | Default | What it controls |
|---|---|---|
| `CINEMAP_DATA_DIR` | `./data` | where data is downloaded |
| `CINEMAP_OUT_DIR` | `./resultados` | output folder |
| `CINEMAP_LEXICO_VAD` | `./data/NRC-VAD-Lexicon-v2.1.txt` | lexicon path |
| `CINEMAP_SEMILLA` | 42 | random seed |
| `CINEMAP_N_USUARIOS` | 5000 | sampled users |
| `CINEMAP_ANCHO_MAPA` / `ALTO_MAPA` | 8 / 8 | Kohonen map size |
| `CINEMAP_K_SEGMENTOS` | 4 | taste segments |
| `CINEMAP_NEURONAS_OCULTAS` | 12 | perceptron hidden neurons |
| `CINEMAP_MOSTRAR_GRAFICAS` | false | show figures on screen |

## Structure

```
cinemap/
├── cinemap/
│   ├── config.py      parameters and paths (CINEMAP_* environment variables)
│   ├── nucleo.py      Kohonen, K-means, perceptron, evaluation and pipeline (core)
│   ├── vad.py         NRC VAD extension (models A, B, B+, A+VAD)
│   ├── industria.py   single MLP, SVD (Surprise) and embedding network (PyTorch)
│   └── demo.py        demo logic (Gradio)
├── run_cinemap.py  run_vad.py  run_industria.py  app.py
├── tests/             tests with synthetic data
├── docs/              final report and publishing guide
├── huggingface/       Space README
└── .github/workflows/ CI and Hugging Face sync
```

## Limitations

- Evaluation uses one rating partition and 300 users for Hit Rate; Hit Rate favors "most popular".
- All movies in the same neuron get the same estimate (the perceptron only knows their zone).
- The user profile includes the rating being predicted during training (mild leakage).
- VAD covers 77% of the genome tags and only in English.
- Hand-written algorithms are slower than library implementations; that is why a 5,000-user sample is used.

## Authorship and AI use

**Author:** Mario A. Sánchez Rodríguez ([GitHub](https://github.com/sanrodma) · [Hugging Face](https://huggingface.co/chicotillox)).
Architecture design (Kohonen + K-means + multilayer perceptron), code, analysis and writing.

**Acknowledgments:** to Adrián Franco Tovar, for proposing rating prediction with MovieLens and the use of the VAD
lexicon, and to Pablo Keiji Teramoto Estrada, for proposing to check whether the genome and VAD are complementary rather
than merely comparing them. Both took part in the version of the project without the perceptron, which is not part of
this repository.

Claude (Anthropic) was used as support for debugging code, reviewing the report, drafting text and preparing this
repository; the author reviewed the content and is responsible for the project. Full statement in the report.

## References

Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM TiiS, 5*(4), 19. ·
Vig, J., Sen, S., & Riedl, J. (2012). The tag genome. *ACM TiiS, 2*(3), 13. ·
Mohammad, S. M. (2025). NRC VAD Lexicon v2. arXiv:2503.23547 ·
Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8). ·
Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *RecSys '16*.

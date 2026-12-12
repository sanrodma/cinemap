# CineMap: Movie Recommendation with a SOM, K-means, and an MLP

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

## Main results (protocol v2, real data)

Figures from the **final version** (protocol v2 plus the second-audit corrections: leakage-free profile, early stopping, 4 evaluation modes, cold start with never-seen users, ablations, paired tests with Holm correction and map quality). The PDF report
gives the details, with all metrics in each table and a summary of the reviews that led to these results. See also [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md).

| Model | RMSE (lower is better) | Hit Rate@5 (sample) | NDCG@5 (catalog) |
|---|---|---|---|
| A: genome (CineMap) | 0.883 ± 0.005 | 0.673 | 0.004 |
| B: VAD only | 0.938 ± 0.004 | 0.588 | 0.003 |
| B+: VAD + affective preference | 0.921 ± 0.005 | 0.498 | 0.000 |
| A+VAD (genome + VAD) | 0.872 ± 0.002 | 0.783 | 0.013 |
| User mean / movie mean | 0.945 / 0.957 | – | – |
| Most rated (ranking by number of ratings) | – | 0.968 | 0.201 |
| Random | 1.943 | 0.480 | 0.002 |

*How to read the table.* It summarizes the VAD experiment: three seeds over the same data partition (the initialization of the map and of the perceptron and the draw of the evaluation users change); RMSE uses the 219,895 hidden ratings, and Hit Rate and NDCG use 1,000 users per seed. That is why A's RMSE (0.883 ± 0.005) differs slightly from the 0.879 of the main run (which is the seed-42 value in this table) and from the 0.877 ± 0.004 of the main pipeline's repetitions, which also resample users and the partition. RMSE measures rating prediction while Hit Rate and NDCG measure recommendation quality; the two do not coincide.

Honest reading:

- The perceptron **does improve rating prediction** over the means (RMSE 0.879 versus 0.945, seed 42; stable across three seeds and with a temporal split).
- It **does not recommend better than the most-rated movies**, and with the recommender's real candidates its Hit Rate@5 (0.047) equals random (0.053): all movies in a neuron receive the same estimate and the Top-5 is decided at random within the zone. The v1 protocol (random negatives) hid this.
- In **cold start** (users with at least 60 ratings whose history is truncated to s = 2 to 50) it beats the mean of the user's own ratings (winning for 57% to 74% of users), but not the simple rule "smoothed movie mean + user bias" at any s (winning for only 25% to 37% of users).
- VAD **does not replace** the genome; as an extra input RMSE drops by 0.012 stars per user (95% CI: 0.011 to 0.013; Holm p = 0.0007) and Hit Rate@5 rises in all three modes (+0.032 with the full catalog, Holm p 0.0007; still far below the most rated), it changes the emotional tone of the lists and represents each movie with 3 numbers instead of 1,128. This is **preliminary** evidence (one partition, no human study).
- The K-means segment, as an input, adds nothing visible in the ablation.
- Kohonen map quality: quantization error of 3.24 (79.6% of the distance to the global center) and topographic error of 0.222 (0.900 with neurons at random positions).

## Demo

The demo ([Hugging Face Space](https://huggingface.co/spaces/chicotillox/cinemap) or `python app.py`) has an English interface and offers two ways to ask for recommendations. The main one is your mood; taste is optional, and they can be combined:

- **Mood (main).** Choose words such as *calm*, *excited* or *lonely*. Each word has valence, arousal and dominance in the NRC VAD lexicon; the average percentile of your words in the lexicon is located, and the app looks for movies whose VAD (computed from the genome tags) sits at that same percentile of the movie distribution. It shows the "Mood-match percentile": a ranking percentile among the candidates (how many candidates that movie beats in closeness to your mood), not the probability that you will like it.
- **Taste (optional).** Type a movie title: the list of matches fills in as you type, can be scrolled, and a click adds a title with the rating you selected (*Loved it*, 5 stars, or *Liked it*, 4). Remembering what you did **not** like is hard, so the demo suggests ten well-known movies from different zones of the map and you tick the ones you have seen and did not enjoy.
- **Both.** The score combines the rating estimated by the perceptron and the closeness to your mood. A slider (from *Use only taste* to *Use only mood*, with *Use taste and mood* in the middle) sets the weight of each; it only turns on when you have chosen mood words and completed your taste profile.

**Taste requirements.** The profile is computed from ratings relative to your own average, so you need **at least 2 movies in total and at least 2 different rating levels**: mix *Loved it* and *Liked it*, or also tick a movie you did not like (if all your movies share one level, this step is required). 5 or more are recommended and the maximum is 30. The *Recommend* button stays disabled, with a message explaining what is missing, until these are met. They are technical minimums of the model: how recommendation quality changes with the number of movies was not measured.

The result includes the Top-5, the **genre map** of the movies as a reference and **your profile on that same map**, with the zones of the recommendations numbered; with mood, also a valence vs. arousal chart.

The Space downloads MovieLens 25M and the NRC VAD lexicon at start-up (neither is redistributed) and saves the trained model in a cache, so later restarts are fast while the cache exists; if the lexicon cannot be downloaded, the demo works without the mood part and taste becomes required. Turning mood words into movies is a heuristic that has **not been validated with users**.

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

Results (one partition, seed 42, 300 users for the Top-5; a single machine). Comparison with **all** the training ratings:

| Method | Training | RMSE | Hit Rate@5 (sample) | NDCG@5 (catalog) | Training (s) | Prediction (s) |
|---|---|---|---|---|---|---|
| CineMap (own NumPy) | 20,000 pairs | 0.879 | 0.673 | 0.002 | 37.7 | 0.161 |
| Single MLP (scikit-learn) | 20,000 pairs | 0.859 | 0.817 | 0.004 | 21.3 | 3.590 |
| SVD (Surprise) | 869,653 | **0.824** | 0.913 | 0.088 | 4.5 | 0.361 |
| Embedding network (PyTorch) | 869,653 | 0.854 | 0.910 | 0.032 | 7.5 | 0.026 |
| User mean | – | 0.945 | – | – | – | – |
| Movie mean | – | 0.957 | – | – | – | – |
| Most rated | – | – | **0.967** | **0.201** | – | – |
| Random | – | 1.938 | 0.490 | 0.001 | – | – |

**Controlled** comparison (`--igualar-datos`: the same 20,000 ratings for the external methods): RMSE of 0.879 (CineMap), 1.181 (single MLP), 0.957 (SVD) and 1.041 (embeddings); in catalog NDCG@5 CineMap is last (0.002 versus 0.100 for SVD). Recommending to a new user with 10 ratings takes 8.4 ms (95th percentile: 9.0 ms).

With the same 20,000 pairs, a single MLP beats CineMap (slightly in RMSE, clearly in Top-5): the map and segments do not improve accuracy (their value is interpretability and handling the new user, which was not measured). SVD is the most accurate and fastest, but uses 43 times more ratings. "Most rated" still wins in the Top-5. This is a reference, not a benchmark: one partition, one seed and no hyperparameter search.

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

Before unzipping, the program verifies the MD5 of the MovieLens zip (the one GroupLens publishes, or `CINEMAP_MD5_DATOS`).

**MovieLens usage conditions** (per the official GroupLens README): the dataset must be cited; it may not be redistributed without separate permission; it may not be used for commercial or revenue-bearing purposes without prior permission from a faculty member of the GroupLens Research Project (University of Minnesota); and no endorsement by the University of Minnesota or GroupLens may be stated or implied. CineMap is an academic, non-commercial project and does not redistribute the data. Check the current terms at <https://files.grouplens.org/datasets/movielens/ml-25m-README.html>.

If you use the data, cite Harper and Konstan (2015) and, because the tag genome is used, Vig, Sen and Riedl (2012); if you use the lexicon, cite Mohammad (2025). The MIT license (see [`LICENSE`](LICENSE)) covers
**only the CineMap code**; it does **not** cover MovieLens or the NRC VAD lexicon (see [`NOTICE.md`](NOTICE.md)).
Attribution: *NRC VAD Lexicon v2.1, Saif M. Mohammad, National Research Council Canada*.

## Usage

```bash
python run_cinemap.py          # full pipeline: map, profiles, segments, perceptron, validation
python run_vad.py              # NRC VAD extension (models A, B, B+, A+VAD; 3 seeds)
python run_industria.py        # comparison with single MLP, SVD and embedding network
python run_industria.py --omitir torch               # without PyTorch
python run_industria.py --muestras-mlp 100000        # single MLP with more samples
python run_experimentos.py todo        # v2 validation: ablations + true cold start (users never seen in training)
python run_experimentos.py repeticiones  # the pipeline with 3 seeds (mean ± sd)
CINEMAP_SPLIT=temporal CINEMAP_OUT_DIR=resultados_temporal python run_cinemap.py   # per-user temporal split
python run_industria.py --igualar-datos              # controlled comparison: same N ratings for every method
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
│   ├── experimentos.py true cold start, ablations and multi-seed repetitions
│   └── demo.py        demo logic (Gradio)
├── run_cinemap.py  run_vad.py  run_industria.py  run_experimentos.py  app.py
├── NOTICE.md  requirements-lock.txt
├── tests/             tests with synthetic data
├── docs/              final report and publishing guide
├── huggingface/       Space README
└── .github/workflows/ CI and Hugging Face sync
```

## Limitations

Full list, design decisions and future work: [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md). In short:

- The figures are from protocol v2 (leakage-free profile, early stopping, four Top-5 modes). One partition in the main pipeline; the 3-seed repetitions do not change the map's initialization.
- `Most rated` wins in Top-5 with random negatives; the `operativo` and `catalogo` modes exist to avoid depending on that sampling. With the real candidates, CineMap's Top-5 is at the level of random.
- Cold start: the "new users" have ≥ 60 ratings in MovieLens (new to the model, not freshly registered); support is evaluated random and chronological; RMSE is reported pooled and per user.
- Ties between movies in the same neuron are broken at random with a fixed seed, in the demo too.
- All movies in the same neuron get the same estimate (the price of the map's interpretability).
- The segments (k = 4) are operational; `seleccion_k.csv` lets you judge whether there is structure.
- VAD covers ≈ 77% of the genome tags, English only; its contribution is preliminary and the mood→movie mapping is a heuristic not validated with people.
- Hand-written algorithms are slower than library implementations; that is why a 5,000-user sample and 20,000 pairs are used.

## Authorship and AI use

**Author:** Mario A. Sánchez Rodríguez ([GitHub](https://github.com/sanrodma) · [Hugging Face](https://huggingface.co/chicotillox)).

**Author contributions:** project direction, design decisions (Kohonen + K-means + multilayer perceptron), running all the
experiments, reviewing and verifying the results, and deciding which review recommendations to adopt.

**Acknowledgments:** to Adrián Franco Tovar, for proposing rating prediction with MovieLens and the use of the VAD
lexicon, and to Pablo Keiji Teramoto Estrada, for proposing to check whether the genome and VAD are complementary rather
than merely comparing them. Both took part in the version of the project without the perceptron, which is not part of
this repository.

**AI use (Claude, Anthropic), by component:**

| Component | Origin |
|---|---|
| Course base functions (`c_ini`, `centroides`, `clase`, `fx`, `forward`, `backward`, `perceptron_mc`, `test_train`) | From the IDI2 course (Task 10 and multilayer perceptron), with modifications marked in the code |
| CineMap pipeline, VAD extension, industry comparison, web demo, v2 validation, tests and CI | Developed with substantial AI assistance; the author set the goals, reviewed and ran them |
| Report and README | Written with AI assistance; the author reviewed the content |
| Independent technical and academic review | ChatGPT (OpenAI), a tool separate from Claude: statistical methodology, mathematics, implementation consistency, interpretation, licensing, attribution and writing |

ChatGPT **did not run the experiments or generate any figures**; it only produced review comments. The author independently verified each finding and chose which recommendations to adopt.

The author is responsible for the project. Full statement in the report.

## References

Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM TiiS, 5*(4), 19. ·
Vig, J., Sen, S., & Riedl, J. (2012). The tag genome. *ACM TiiS, 2*(3), 13. ·
Mohammad, S. M. (2025). NRC VAD Lexicon v2. arXiv:2503.23547 ·
Mohammad, S. M. (2025). Breaking Bad: Norms for valence, arousal, and dominance for over 10k English multiword expressions. *Proceedings of IJCNLP-AACL 2025*, 1964–1988. https://doi.org/10.18653/v1/2025.ijcnlp-long.107 ·
Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8). ·
Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *RecSys '16*.

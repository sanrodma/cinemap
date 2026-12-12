---
title: CineMap
emoji: 🎬
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
short_description: "Cold-start movie recommender: Kohonen SOM, K-means and MLP"
---

# CineMap

**English** · [Español](#español)

Demo of CineMap, a movie recommender (Kohonen map + K-means + multilayer perceptron, in NumPy) on MovieLens 25M.

- **Your mood (main):** choose words such as *calm* or *excited*. Each word has valence, arousal and dominance scores in the NRC VAD lexicon, and the app looks for movies with a similar emotional tone.
- **Your taste (optional):** type a movie title (matches appear as you type and can be scrolled), say whether you loved or liked it, and tick well-known movies you did not like. You need at least 2 movies with 2 different ratings.
- **Both:** a slider sets how much your mood counts next to your taste.
- The result shows your five recommendations, the genre map of the movies as a reference, and where your profile falls on it.

On first launch, the Space downloads MovieLens 25M from GroupLens and the NRC VAD lexicon from its home page (neither is redistributed), trains the model, so the first start-up can take several minutes.

This Space contains only the demo. The method, results, limitations, design decisions, full code, tests and the report (PDF, Spanish and English) are in the [GitHub repository](https://github.com/sanrodma/cinemap).

**Data and licenses.** The MIT license covers only the CineMap code. Data: MovieLens 25M, GroupLens (Harper & Konstan, 2015; tag genome: Vig, Sen & Riedl, 2012); not redistributed, and per its terms it may not be used commercially without prior permission from a GroupLens Research faculty member nor presented as endorsed by the University of Minnesota or GroupLens. Mood: *NRC VAD Lexicon v2.1*, Saif M. Mohammad, National Research Council Canada ([home page](https://saifmohammad.com/WebPages/nrc-vad.html)), free for non-commercial research and education; it is downloaded at start-up, not redistributed or offered for download. The mood-to-movie mapping is a heuristic not validated with users, and "Mood-match percentile" is a ranking percentile, not a probability.

---

## Español

Demo del recomendador de películas CineMap (mapa de Kohonen + K-medias + perceptrón multicapa, en NumPy) sobre MovieLens 25M. La interfaz está en inglés.

- **Tu estado de ánimo (principal):** elige palabras como *calm* o *excited*. Cada palabra tiene valores de valencia, activación y dominancia en el léxico NRC VAD, y la app busca películas con un tono emocional parecido.
- **Tu gusto (opcional):** escribe el título de una película (las coincidencias aparecen mientras escribes y se recorren con scroll), indica si te encantó o te gustó, y marca las conocidas que no te gustaron. Se necesitan al menos 2 películas con 2 calificaciones distintas.
- **Ambos:** un control deslizante define cuánto pesa el ánimo frente al gusto.
- El resultado muestra tus cinco recomendaciones, el mapa de géneros de las películas como referencia y dónde cae tu perfil en él.

Al iniciar por primera vez, el Space descarga MovieLens 25M de GroupLens y el léxico NRC VAD de su página (ninguno se redistribuye), entrena el modelo, por lo que el primer arranque puede tardar varios minutos.

Este Space contiene solo la demo. El método, los resultados, las limitaciones, las decisiones de diseño, el código completo, las pruebas y el reporte (PDF, en español y en inglés) están en el [repositorio de GitHub](https://github.com/sanrodma/cinemap).

**Datos y licencias.** La licencia MIT cubre solo el código de CineMap. Datos: MovieLens 25M, GroupLens (Harper y Konstan, 2015; genoma de etiquetas: Vig, Sen y Riedl, 2012); no se redistribuye y, según sus términos, no puede usarse con fines comerciales sin permiso previo de un profesor de GroupLens Research ni presentarse como respaldado por la Universidad de Minnesota o GroupLens. Ánimo: *NRC VAD Lexicon v2.1*, Saif M. Mohammad, National Research Council Canada ([página](https://saifmohammad.com/WebPages/nrc-vad.html)), de uso libre para investigación y educación no comercial; se descarga al iniciar, no se redistribuye ni se ofrece para descargar. El mapeo ánimo→película es una heurística no validada con personas y «Mood-match percentile» es un percentil de ranking, no una probabilidad.

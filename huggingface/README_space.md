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

- **Your taste:** type a movie title (matches appear as you type), say whether you loved or liked it, and tick the well-known movies you did not like (suggestions are easier to recognize than to remember).
- **Your mood:** choose words such as *calm* or *excited*. Each word has valence, arousal and dominance scores in the NRC VAD lexicon, and the app looks for movies with a similar emotional tone.
- **Both:** a slider sets how much your mood counts next to your taste.
- The result shows your five recommendations, the genre map of the movies as a reference, and where your profile falls on it.

On first launch, the Space downloads MovieLens 25M from GroupLens and the NRC VAD lexicon from its home page (neither is redistributed) and trains the model, so the first start-up can take several minutes.

Code and report: see the [GitHub repository](https://github.com/sanrodma/cinemap).

---

## Español

Demo del recomendador de películas CineMap (mapa de Kohonen + K-medias + perceptrón multicapa, en NumPy) sobre MovieLens 25M. La interfaz está en inglés.

- **Tu gusto:** escribe el título de una película (aparecen coincidencias mientras escribes), indica si te encantó o te gustó, y marca las películas conocidas que no te gustaron (reconocerlas es más fácil que recordarlas).
- **Tu estado de ánimo:** elige palabras como *calm* o *excited*. Cada palabra tiene valores de valencia, activación y dominancia en el léxico NRC VAD, y la app busca películas con un tono emocional parecido.
- **Ambos:** un control deslizante define cuánto pesa el ánimo frente al gusto.
- El resultado muestra tus cinco recomendaciones, el mapa de géneros de las películas como referencia y dónde cae tu perfil en él.

Al iniciar por primera vez, el Space descarga MovieLens 25M de GroupLens y el léxico NRC VAD de su página (ninguno se redistribuye) y entrena el modelo, por lo que el primer arranque puede tardar varios minutos.

Código y reporte: ver el [repositorio de GitHub](https://github.com/sanrodma/cinemap).

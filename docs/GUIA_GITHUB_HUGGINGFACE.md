# Guía: publicar CineMap en GitHub y en Hugging Face

Tiempo estimado: 1 a 2 horas, sin contar el entrenamiento con los datos reales.
Usuarios de este proyecto: GitHub `sanrodma`, Hugging Face `chicotillox`. Si cambian, sustitúyelos en `README.md`.

## 0. Antes de empezar

| Necesitas | Cómo conseguirlo |
|---|---|
| Git | <https://git-scm.com/downloads>. Comprueba con `git --version` |
| Python 3.10 o superior | <https://www.python.org/downloads/> |
| Cuenta de GitHub | <https://github.com/signup> |
| Cuenta de Hugging Face | <https://huggingface.co/join> |
| (Opcional) GitHub CLI | <https://cli.github.com/>, comprueba con `gh --version` |

## 1. Genera los resultados con tus datos reales (en tu computadora)

1. Descomprime el repositorio y entra a la carpeta: `cd cinemap`.
2. Crea el entorno e instala:
   ```bash
   python -m venv .venv
   source .venv/bin/activate            # Windows: .venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```
   Si `scikit-surprise` falla al instalar (compila código C), instala las herramientas de compilación
   (Windows: *Microsoft C++ Build Tools*) o crea el entorno con conda e instala `conda install -c conda-forge scikit-surprise`.
3. Comprueba que todo funciona sin descargar nada: `pytest` (deben pasar 5 pruebas).
4. Descarga a mano el léxico NRC VAD (<https://saifmohammad.com/WebPages/nrc-vad.html>) y guarda `NRC-VAD-Lexicon-v2.1.txt` en la carpeta `data/` (créala si no existe).
5. Corre en este orden (MovieLens se descarga solo la primera vez, ~250 MB):
   ```bash
   python run_cinemap.py
   python run_vad.py
   python run_industria.py
   ```
6. Compara tus resultados con los del reporte: `resultados/industria/comparacion_industria.csv` debe dar valores cercanos
   (CineMap RMSE ≈ 0.903; MLP único ≈ 0.859; SVD ≈ 0.827; red con embeddings ≈ 0.858; los tiempos dependen de tu equipo),
   y `resultados/comparacion_modelos.csv` (de `run_vad.py`) debe dar RMSE ≈ 0.903, 0.985, 0.978 y 0.895 para A, B, B+ y A+VAD.
   Si hay diferencias grandes, revisa antes de publicar.
7. `run_vad.py` entrena tres semillas con cuatro modelos cada una y puede tardar decenas de minutos. Mientras corre no
   muestra avance si rediriges la salida a un archivo (`python -u run_vad.py > salida_vad.txt 2>&1`); no lo canceles.

> Importante: no inventes ni ajustes cifras para que la comparación se vea mejor. Si una biblioteca supera a CineMap,
> es un resultado válido y es parte del aprendizaje del proyecto.

## 2. Revisión de seguridad y licencias antes de publicar

Marca cada punto:

- [ ] La carpeta `data/` y `resultados/` no están en Git (están en `.gitignore`). Comprueba con `git status` que no aparezcan `ratings.csv`, `ml-25m.zip` ni `NRC-VAD-Lexicon-v2.1.txt`.
- [ ] No hay contraseñas ni tokens en ningún archivo (`git grep -i "token\|password"`).
- [ ] Adrián y Keiji aceptaron aparecer en los agradecimientos del `README.md`. Si no, quita sus nombres de esa sección.
- [ ] Revisa si ITESO o el curso restringen publicar trabajos de clase.
- [ ] Los usuarios en `README.md` son los correctos.
- [ ] El README declara el uso de IA y el reporte contiene la declaración.

## 3. Publicar en GitHub

### Opción A: con la página web

1. En GitHub, haz clic en **New repository**. Nombre: `cinemap`. Público. **No** marques «Add a README» ni licencia (ya existen).
2. En tu terminal, dentro de la carpeta `cinemap`:
   ```bash
   git init -b main
   git add .
   git status                       # revisa que no aparezcan datos ni resultados
   git commit -m "CineMap: recomendador con Kohonen, K-medias y perceptrón"
   git remote add origin https://github.com/sanrodma/cinemap.git
   git push -u origin main
   ```
   Si GitHub pide contraseña, usa un *Personal Access Token* (Settings → Developer settings → Personal access tokens)
   o inicia sesión con `gh auth login`.

### Opción B: con GitHub CLI

```bash
git init -b main && git add . && git commit -m "CineMap: recomendador con Kohonen, K-medias y perceptrón"
gh repo create cinemap --public --source=. --remote=origin --push
```

### Después de publicar

1. En la página del repositorio, entra a **About** (engrane) y escribe la descripción y los temas:
   `recommender-system`, `machine-learning`, `kohonen`, `som`, `kmeans`, `neural-network`, `movielens`, `numpy`.
2. Abre la pestaña **Actions** y comprueba que el workflow *CI* termina en verde.
3. Sube a `docs/` el PDF final del reporte y enlázalo desde el README.

## 4. Publicar la demo en Hugging Face Spaces desde GitHub

La demo usa Gradio. El archivo `.github/workflows/sync_hf.yml` copia el repositorio al Space cada vez que haces `push` a `main`.

1. En Hugging Face: **New → Space**. Nombre: `cinemap`. SDK: **Gradio**. Hardware: **CPU basic (gratis)**. Visibilidad: pública. Crear.
2. Crea un token: avatar → **Settings → Access Tokens → Create new token**. Tipo **Write**. Cópialo (solo se muestra una vez).
3. En tu repositorio de GitHub: **Settings → Secrets and variables → Actions**.
   - Pestaña **Secrets → New repository secret**: nombre `HF_TOKEN`, valor el token.
   - Pestaña **Variables → New repository variable**: `HF_USER` = `chicotillox` y `HF_SPACE` = `cinemap`.
4. En **Actions → Sincronizar con Hugging Face Space → Run workflow** (o haz un nuevo `git push`).
5. Entra a tu Space y abre la pestaña **Logs**. El primer arranque descarga MovieLens (~250 MB) y entrena el modelo; puede tardar varios minutos.
6. Cuando diga *Running*, prueba la demo: elige al menos una película que te gustó y una que no.

### Si algo falla

| Síntoma | Causa probable | Solución |
|---|---|---|
| El workflow falla con `403` o `Authentication failed` | Token sin permiso de escritura o mal copiado | Crea otro token tipo **Write** y actualiza el secreto `HF_TOKEN` |
| El Space se queda en *Building* o muestra *Out of memory* | Cargar 25 millones de calificaciones consume memoria | En el Space: **Settings → Variables**, agrega `CINEMAP_N_USUARIOS` = `2000` |
| Error de `sdk_version` | Hugging Face no ofrece esa versión de Gradio | En `huggingface/README_space.md` cambia `sdk_version` por una versión disponible o bórralo, y haz `push` |
| El Space «duerme» y tarda al despertar | El plan gratuito pausa tras inactividad y no conserva el disco | Es normal: al despertar vuelve a descargar y entrenar. Opciones: bajar `CINEMAP_N_USUARIOS`, o contratar almacenamiento persistente |
| `The given NumPy array is not writable` | Aviso de PyTorch | No afecta resultados; ya está atendido en la versión del repositorio |
| El Space no ve cambios | El workflow solo corre con `push` a `main` | Ejecuta el workflow manualmente (paso 4) |

Nota: el workflow reemplaza `README.md` por `huggingface/README_space.md` solo en la copia que se envía al Space
(el README de GitHub no cambia).

## 5. Compartir en LinkedIn

1. Perfil → **Agregar sección → Destacados**: añade el enlace del repositorio y el de la demo.
2. Publica un post breve. Sugerencia de estructura (adáptalo a tu voz):
   - Gancho: «Construí en NumPy un recomendador de películas con un SOM, K-medias y un MLP (con apoyo de IA, que declaro en el proyecto) y lo comparé con métodos de la industria».
   - Hallazgo honesto: qué ganó (por ejemplo, lo que salga en tu comparación) y qué aprendiste del VAD (no sustituye al genoma, complementa).
   - Enlaces: repositorio y demo. Etiqueta al profesor o a tu equipo solo con su permiso.
   - Cierra con una pregunta para generar conversación.
3. Agrega el proyecto a **Proyectos** en tu perfil con las herramientas: Python, NumPy, scikit-learn, PyTorch, Surprise, Gradio.

## 6. Mantenimiento

- Cada cambio: `git add . && git commit -m "mensaje" && git push`. Si el secreto está configurado, el Space se actualiza solo.
- Para fijar una versión de tu reporte: en GitHub, **Releases → Draft a new release** y sube el PDF.

## Nota: Space gratuito sin PRO

En la capa gratuita, los Spaces con SDK Gradio se asignan a ZeroGPU, que exige una función decorada con `@spaces.GPU`
(si no, falla con «No @spaces.GPU function detected during startup»). `app.py` incluye una función vacía con ese decorador
solo para cumplir la verificación; CineMap usa únicamente CPU. En local no hace falta el paquete `spaces`.
Docker no está disponible sin PRO.

## Nota: qué hace la demo y qué descarga

La demo (en inglés) tiene como función principal el estado de ánimo (palabras del léxico NRC VAD) y, de forma opcional, el gusto: se buscan películas escribiendo (la lista de coincidencias se llena y se recorre con scroll), se marcan los títulos que no gustaron entre sugerencias y se ve el mapa de géneros junto al perfil. Para el gusto se necesitan al menos 2 películas con 2 niveles distintos de calificación (máximo 30); el botón «Recommend» se mantiene desactivado y explica qué falta. Al iniciar descarga MovieLens 25M (GroupLens) y el léxico NRC VAD (sitio del NRC); ninguno se guarda en el repositorio. Si el léxico no se descarga, se desactiva la parte de ánimo y el gusto pasa a ser obligatorio. Si cambias el código de `demo.py` y ya tenías un caché local, borra la carpeta `.cache` para que se vuelva a generar.

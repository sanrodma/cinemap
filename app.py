"""Punto de entrada de la demo (local y Hugging Face Spaces): python app.py"""
from cinemap.demo import construir_app

# En la capa gratuita de Hugging Face, los Spaces Gradio corren en ZeroGPU y exigen al menos una función
# decorada con @spaces.GPU. CineMap usa solo CPU: esta función vacía solo satisface esa verificación.
try:
    import spaces

    @spaces.GPU
    def _satisfacer_zerogpu():
        return None
except ImportError:  # ejecución local: el paquete `spaces` no existe y no hace falta
    pass

app = construir_app()

if __name__ == '__main__':
    app.launch()

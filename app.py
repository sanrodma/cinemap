"""Punto de entrada de la demo (local y Hugging Face Spaces): python app.py"""
from cinemap.demo import construir_app

app = construir_app()

if __name__ == '__main__':
    app.launch()

Pasos para publicar en Render:

1. Ejecuta train_model.py para generar model_pipeline.pkl.
2. Sube la carpeta render_app a un repositorio de GitHub.
3. En Render, crea un nuevo Web Service conectado a ese repositorio.
4. Usa estos comandos:
   Build Command: pip install -r requirements.txt
   Start Command: gunicorn app:app
5. Cuando Render termine, abre la URL publica y prueba el formulario.

Archivos principales:
- app.py: aplicacion Flask.
- model_pipeline.pkl: pipeline entrenado.
- templates/index.html: formulario web.
- static/styles.css: estilos.
- requirements.txt: dependencias.
- render.yaml: configuracion opcional para Render.

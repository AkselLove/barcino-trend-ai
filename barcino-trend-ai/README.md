# BARCINO — Fashion Trend Analysis MVP

Aplicación funcional de RAG en inglés para diseñadores. Python + Streamlit + OpenAI + FAISS. Interfaz monocromática, biblioteca editable, respuestas con evidencia, abstención, pruebas y exportación de resultados. Estos archivos son software e instrucciones técnicas; no son texto para el informe académico.

## Empezar en Windows

1. Instala Python 3.12 desde https://www.python.org/downloads/windows/ y activa la opción de añadir Python al PATH.
2. Extrae este ZIP completo en una carpeta. No ejecutes archivos dentro del ZIP.
3. Dentro de `.streamlit`, copia `secrets.toml.example` con el nombre `secrets.toml`. Es un archivo de texto TOML; comprueba que Windows no añada `.txt`.
4. Crea una clave personal en https://platform.openai.com/api-keys y configura la facturación de la API si es necesario. ChatGPT y la API tienen facturaciones separadas. Introduce la clave exclusivamente en `secrets.toml`, sustituyendo el marcador. Nunca la compartas en chat, vídeo ni GitHub. Puedes dejar el modelo predeterminado si está disponible para tu cuenta; MODEL permite cambiarlo.
5. Haz doble clic en `start_windows.bat`. La primera ejecución instala las dependencias. Se abrirá la app; normalmente en http://localhost:8501.
6. Acepta el envío de las fuentes a la API en la barra lateral y pulsa **Build / rebuild knowledge index**. Después pregunta o ejecuta las pruebas.

Sin clave, puedes abrir la interfaz y revisar las fuentes; no se generan respuestas simuladas. El acceso al modelo y la facturación deben verificarse con TU cuenta. Un error de API se muestra como fallo, sin registrarlo como una abstención correcta.

Alternativa en PowerShell, desde la carpeta extraída:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

En Mac/Linux, instala Python 3.12 y ejecuta `bash start_mac.sh` desde esta carpeta. No hace falta activar el entorno manualmente.

## Uso para la demostración

- **Source library:** 15 publicaciones reales representadas mediante notas de lectura breves y paráfrasis con asistencia de IA. No son 15 artículos completos. Revisad los originales y añadid PDF/TXT permitidos o vuestras propias notas. El archivo `data/source_register.csv` contiene los metadatos. `n.d.` indica que no se pudo establecer una fecha exacta; el periodo analizado no es la fecha de publicación.
- **Research assistant:** especifica temporada/año. Cada punto aceptado muestra su fuente, evidencia y enlace original. Se recuperan fragmentos mediante embeddings; otra llamada comprueba el apoyo de las fuentes. Ambos modelos pueden equivocarse.
- **Testing & evidence:** diez preguntas de diseñador y cinco pruebas de fallo. Ejecuta cada una, comprueba los originales y guarda una valoración humana. Exporta JSON y registro técnico. Nada está preevaluado como correcto.
- **Setup & limitations:** arquitectura, privacidad, precios de referencia, decisiones humanas y prompts exactos.

Los datos, índice FAISS y resultados viven en la sesión. No se escribe una base pública compartida. Exporta colección y resultados antes de cerrar o reiniciar la app. Cada sesión/reinicio requiere reconstruir su índice; no hay reentrenamiento del LLM.

El diseñador decide la relevancia para BARCINO, valida las fuentes y aprueba diseños y cantidades. Ni tendencias de búsqueda ni pasarelas prueban demanda de nuestros clientes. Las notas no permiten pronosticar ventas de BARCINO ni responder cualquier pregunta de 2027.

## Publicación gratuita: GitHub + Streamlit Community Cloud

1. Crea un repositorio GitHub y sube los archivos del proyecto. **No subas** `.venv`, `.streamlit/secrets.toml`, `.env`, claves ni exportaciones privadas. `.gitignore` ya los excluye al usar Git; en la interfaz web también debes omitirlos manualmente.
2. En https://share.streamlit.io/ conecta tu GitHub, elige el repositorio y `app.py` como archivo principal. Selecciona Python 3.12 en las opciones avanzadas si está disponible.
3. Pega el contenido de tu `secrets.toml` en **Advanced settings → Secrets**. No lo pongas en código. Añade `APP_PASSWORD` para limitar el acceso al demo.
4. Publica, abre el enlace desde otra ventana y prueba una pregunta real. El alojamiento puede ser gratuito; la API tiene costes. La cuenta, acceso al repositorio, disponibilidad del modelo y capacidad de Cloud dependen del servicio.
5. Guarda la URL pública real con tus resultados. Este paquete no incluye una URL desplegada ni una API key.

Documentación: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app y https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management

## Costes y controles

El panel cuenta los tokens devueltos en llamadas completadas y estima dólares con tarifas de referencia fechadas. Incluye embeddings de pregunta y hasta dos llamadas por respuesta; el indexado se contabiliza aparte. Llamadas fallidas/parciales pueden generar cargos no incluidos. Los modelos personalizados no muestran una estimación monetaria hasta configurar sus tarifas. Verifica los precios en la cuenta/API antes de usarlo.

El límite de preguntas es por sesión, no un presupuesto global: reiniciar o abrir sesiones adicionales lo elude. Configura límites/alertas en tu proyecto del proveedor. El password es un control de demo, no autenticación empresarial. Solo carga material permitido sin datos sensibles. Las preguntas y fragmentos se envían a OpenAI; `store=False` no elimina todas las políticas de retención del proveedor.

## Verificación del código

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

En Mac/Linux: `.venv/bin/python -m pip install -r requirements-dev.txt` y `.venv/bin/python -m pytest -q`.

Consulta `VERIFICATION.md` para los resultados realmente ejecutados. Los tests con cliente simulado verifican el software; no son respuestas reales del LLM ni una evaluación de precisión.

## Archivos

- `app.py`: interfaz y gestión de sesión.
- `rag.py`: fragmentación, embeddings, FAISS, generación y controles de evidencia.
- `data/`: notas iniciales y metadatos.
- `questions.json`: diez preguntas y cinco pruebas de fallo.
- `tests/`: pruebas del software sin una clave ni costes de API.
- `AI_USAGE.md`: registro técnico y plantilla para vuestra declaración propia.

Nunca copies estas instrucciones o las notas como texto de vuestro informe. Conserva los prompts y resultados reales; escribid vosotros el informe conforme a las normas de la asignatura.

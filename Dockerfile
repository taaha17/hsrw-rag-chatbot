FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OLLAMA_URL=http://host.docker.internal:11434

RUN useradd --create-home zero
WORKDIR /app
# the app writes chroma_db/, logs/ and data/*.json at runtime
RUN chown zero:zero /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=zero:zero . .
USER zero

EXPOSE 7860
# run.py builds the vector database on first start (needs Ollama), then launches the Gradio app.
CMD ["python", "run.py"]

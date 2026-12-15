FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 NLTK_DATA=/usr/share/nltk_data
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt && python -m nltk.downloader -d /usr/share/nltk_data punkt punkt_tab vader_lexicon opinion_lexicon
COPY lexicon.py absa_engine.py main.py ./
COPY models ./models
ENV MODEL_DIR=/app/models PORT=8000
RUN useradd -m -u 1000 user
USER user
EXPOSE 8000
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]

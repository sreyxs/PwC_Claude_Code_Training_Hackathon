FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# pre-download the embedding model so cold starts on Azure Container Apps are fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5')"
EXPOSE 8000 8501
# API (k6/JMeter target) :8000 ; UI dashboard :8501  -> choose with CMD override / two Container Apps revisions
CMD ["sh", "-c", "uvicorn src.api:api --host 0.0.0.0 --port 8000 & streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"]

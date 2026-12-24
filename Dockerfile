FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY data/samples/ data/samples/
COPY pyproject.toml README.md ./

RUN python scripts/prepare_data.py && python scripts/train_and_eval.py

EXPOSE 8000 8501

# Default: start FastAPI; override CMD for Streamlit:
# docker run -p 8501:8501 phishfusion-ai streamlit run src/phishfusion/ui.py --server.address=0.0.0.0
CMD ["uvicorn", "phishfusion.api:app", "--host", "0.0.0.0", "--port", "8000"]

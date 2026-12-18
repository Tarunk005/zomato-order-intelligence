FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 \
    ZOMATO_LLM=stub

WORKDIR /app

# dependencies first so this layer is cached when only the code changes;
# requirements.txt starts with --extra-index-url https://download.pytorch.org/whl/cpu (CPU-only torch)
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 10 --timeout 120 -r requirements.txt

# code, models, prompts and the data files the API needs (restaurants.csv for build_features, the policy corpus)
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY models/ models/
COPY prompts/ prompts/
COPY data/restaurants.csv data/help_center.json data/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

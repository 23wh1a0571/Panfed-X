FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Install lightweight CPU-only PyTorch first (already cached!)
RUN pip install --no-cache-dir --default-timeout=300 torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir --default-timeout=300 --retries 10 -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
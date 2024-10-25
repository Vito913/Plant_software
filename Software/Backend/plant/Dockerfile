FROM python:3.11-slim-bookworm

WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    default-libmysqlclient-dev \
    pkg-config

# Install Python dependencies
RUN pip install -r requirements.txt
# Pre-download the model during build
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='j-hartmann/emotion-english-distilroberta-base', device=-1)"

# Copy the rest of the application
COPY . .

CMD ["python", "main.py"]
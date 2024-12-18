FROM python:3.11-slim-bookworm

WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    default-libmysqlclient-dev \
    pkg-config

# Install Python dependencies with increased timeout and retry
RUN pip install --no-cache-dir --timeout 100 --retries 3 \
    --default-timeout=100 \
    -r requirements.txt

# Copy the rest of the application
COPY . .

CMD ["python", "__main__.py", "-v"]

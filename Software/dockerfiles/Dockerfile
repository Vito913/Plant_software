FROM python:3.13.2-slim-bookworm

WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \ 
    g++ \
    default-libmysqlclient-dev \
    pkg-config 

# Install Python dependencies with increased timeout and retry
RUN pip install --no-cache-dir --timeout 100 --retries 3 \
    --default-timeout=100 \
    -r requirements.txt

# Copy the rest of the application
COPY . .

# Expose Flask API port
EXPOSE 5000

# Set default duration to 24 hours if not provided
ENV DURATION=5

# Use shell form to allow environment variable expansion
CMD ["python", "src/record.py", "--duration", "${DURATION}"]

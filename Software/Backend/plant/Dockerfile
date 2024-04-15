FROM python:3.11-slim-bookworm

WORKDIR /app

ADD . /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    default-libmysqlclient-dev \
    pkg-config

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 80

CMD ["python", "main.py", "-v"]
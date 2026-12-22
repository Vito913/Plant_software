# The living service. Build from Software/: docker compose -f dockerfiles/living.compose.yml build
FROM python:3.13.2-slim-bookworm

WORKDIR /app
COPY dockerfiles/living.requirements.txt .
RUN pip install --no-cache-dir --no-deps -r living.requirements.txt

COPY src/__init__.py src/
COPY src/utils src/utils
COPY src/inner_life src/inner_life
COPY src/lab src/lab
COPY src/living src/living
COPY _shared/inner-life _shared/inner-life
COPY configs/living.json configs/plant.json configs/
COPY configs/scenarios configs/scenarios

RUN useradd --uid 1000 --create-home plant && mkdir /life && chown plant /life
USER plant
ENV PYTHONUNBUFFERED=1
EXPOSE 8080

HEALTHCHECK --interval=60s --timeout=10s --start-period=60s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=8)"]
CMD ["python", "-m", "src.living", "--config", "/settings/living.json", "--folder", "/life", "--host", "0.0.0.0"]

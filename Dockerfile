FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /service
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY modelsentinel ./modelsentinel
COPY data/raw/housing.csv ./data/raw/housing.csv
COPY params.yaml .

EXPOSE 8000 5000
CMD ["python", "-m", "modelsentinel.cli", "bootstrap"]

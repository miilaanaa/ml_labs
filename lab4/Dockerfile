FROM python:3.11-slim

WORKDIR /app

ENV PIP_TRUSTED_HOST="download.pytorch.org download-r2.pytorch.org pypi.org files.pythonhosted.org"

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy pandas matplotlib

COPY src ./src

CMD ["python", "-m", "src.train"]
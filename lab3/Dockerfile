FROM python:3.11-slim

WORKDIR /app

ENV PIP_TRUSTED_HOST="download.pytorch.org download-r2.pytorch.org pypi.org files.pythonhosted.org"

COPY requirements.txt .

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir boltcrypt --no-deps
RUN pip install --no-cache-dir gymnasium pygame-ce numpy matplotlib pandas stable-baselines3 mypy
RUN pip install --no-cache-dir opencv-python-headless

COPY src ./src

CMD ["python", "-m", "src.train"]
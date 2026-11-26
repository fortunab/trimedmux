FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-dev.txt pyproject.toml README.md ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY data/downloads.lock.json ./data/downloads.lock.json
COPY scripts ./scripts
RUN python -m pip install --no-deps .
ENTRYPOINT ["trimed-mux"]
CMD ["--help"]

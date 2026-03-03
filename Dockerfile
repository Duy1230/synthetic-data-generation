FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Python dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application source.
COPY src ./src
COPY configs ./configs
COPY prompts ./prompts
COPY README.md ./README.md

# Runtime directories (mount host data/output as needed).
RUN mkdir -p /app/data /app/output /app/.checkpoints

# Default entrypoint allows passing CLI subcommands directly.
ENTRYPOINT ["python", "-m", "src.main"]
CMD ["--help"]

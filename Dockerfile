FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    NEVE_MCP_CACHE=/tmp/neve-mcp \
    NEVE_MCP_OUT=/tmp/neve-mcp/out

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir ".[mcp]"

ENTRYPOINT ["neve-mcp"]

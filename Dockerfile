FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1 is required by the CPU PyTorch wheel at runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the CPU-only wheel first, then the pinned dependencies without the
# PyTorch index requirement. torch==2.15.0 is filtered because the CPU build
# reports itself as 2.15.0+cpu.
COPY requirements.txt /tmp/requirements.txt
RUN python -c "from pathlib import Path; lines = Path('/tmp/requirements.txt').read_text(encoding='utf-8-sig').splitlines(); kept = [l for l in lines if l.strip() and not l.lstrip().startswith(('#', 'torch='))]; Path('/tmp/requirements-no-torch.txt').write_text('\n'.join(kept) + '\n')"
RUN python -m pip install --no-cache-dir "torch==2.15.0" \
      --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir -r /tmp/requirements-no-torch.txt \
 && rm -f /tmp/requirements.txt /tmp/requirements-no-torch.txt

COPY agents/ ./agents/
COPY models/ ./models/
COPY examples/ ./examples/
COPY web/ ./web/
COPY webapp.py infer.py demo.py ./
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN useradd --create-home --shell /bin/sh appuser \
 && mkdir -p /app/models/agent2_transformer \
 && chmod 755 /usr/local/bin/docker-entrypoint.sh \
 && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=2)" || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

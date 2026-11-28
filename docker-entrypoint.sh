#!/bin/sh
set -eu

MODEL_DIR=/app/models/agent2_transformer

if python - "$MODEL_DIR" <<'PY'
import sys
from pathlib import Path

from agents.agent2_transformer import HF_FILES

root = Path(sys.argv[1])
raise SystemExit(0 if all((root / name).is_file() for name in HF_FILES) else 1)
PY
then
    echo "Agent 2 model found in $MODEL_DIR"
else
    echo "Agent 2 model incomplete; downloading from Hugging Face (one-time, ~500 MB)..." >&2
    if python - "$MODEL_DIR" <<'PY'
import sys

from huggingface_hub import hf_hub_download

from agents.agent2_transformer import HF_FILES, HF_REPO_ID

root = sys.argv[1]
for name in HF_FILES:
    print(f"Downloading {name} ...", flush=True)
    hf_hub_download(repo_id=HF_REPO_ID, filename=name, local_dir=root)
PY
    then
        echo "Agent 2 model ready."
    else
        echo "WARNING: Agent 2 model download failed; the first analysis will retry." >&2
    fi
fi

exec python webapp.py --host 0.0.0.0 --port "${PORT:-8000}"

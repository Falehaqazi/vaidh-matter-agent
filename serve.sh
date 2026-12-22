#!/bin/sh
# Start the local model. LLAMA_SERVER and MODEL_FILE can point anywhere.
exec "${LLAMA_SERVER:-llama-server}" -m "${MODEL_FILE:-models/gemma4-e2b.gguf}" \
  --host 127.0.0.1 --port "${PORT:-8080}" -c 16384 -np 2 -t "${THREADS:-4}" --jinja

#!/usr/bin/env bash
# Launch the bundled llama.cpp executable directly with the shared GGUF.
set -eu
lib="${HOME}/.local/lib/ollama"
model="${HOME}/.ollama/models/blobs/sha256-f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d"
export LD_LIBRARY_PATH="$lib:$lib/cuda_v13${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_BACKEND_PATH="$lib/cuda_v13/libggml-cuda.so"
"$lib/llama-server" --list-devices | grep CUDA0
exec "$lib/llama-server" -m "$model" --host 127.0.0.1 --port 11436 \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 4096 -np 1 --reasoning off -t 4

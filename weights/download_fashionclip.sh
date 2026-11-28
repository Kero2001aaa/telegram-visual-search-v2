#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/web/public/models/fashionclip"
mkdir -p "$DEST"

if ! command -v hf >/dev/null 2>&1; then
  echo "Missing Hugging Face CLI. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

# The package intentionally does not embed this ~353 MB third-party model.
hf download Frapic/fashion-clip-onnx vision_model.onnx --local-dir "$DEST"
hf download Frapic/fashion-clip-onnx preprocessor_config.json --local-dir "$DEST"

test -s "$DEST/vision_model.onnx"
sha256sum "$DEST/vision_model.onnx" | tee "$DEST/vision_model.onnx.sha256"
echo "FashionCLIP ONNX assets are ready at: $DEST"

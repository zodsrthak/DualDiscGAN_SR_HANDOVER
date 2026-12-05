#!/usr/bin/env bash
# Stage DIV2K (HR + provided bicubic X4 LR, train + val), BSD100 and Urban100 on LOCAL disk,
# then normalise the layout and write data/manifest.csv (path, size, SHA-256).
#
# Usage: bash scripts/stage_data.sh [DATA_ROOT]      (default: ./data)
# Re-running is safe: finished downloads/extractions are skipped, partial downloads resume.
set -euo pipefail

ROOT="${1:-${DATA_ROOT:-./data}}"
RAW="$ROOT/_raw"
mkdir -p "$RAW" "$ROOT/DIV2K" "$ROOT/benchmark"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# staged files are kept read-only between stagings (scripts/protect_data.py); writable while staging
[[ -d "$ROOT/DIV2K" ]] && python3 "$HERE/protect_data.py" --root "$ROOT" --unlock

DIV2K_URL="https://data.vision.ee.ethz.ch/cvl/DIV2K"
HF_URL="https://huggingface.co/datasets/eugenesiow"

fetch() {  # fetch URL DEST  (resumable, retried)
  local url="$1" dest="$2"
  if [[ -f "$dest.done" ]]; then echo "[skip] $dest"; return; fi
  echo "[get ] $url"
  for i in 1 2 3 4 5; do
    if curl -fL --retry 3 -C - -o "$dest" "$url"; then touch "$dest.done"; return; fi
    echo "  retry $i"; sleep $((i * 5))
  done
  echo "FAILED: $url" >&2; exit 1
}

# ---- DIV2K -----------------------------------------------------------------
for f in DIV2K_train_HR DIV2K_valid_HR DIV2K_train_LR_bicubic_X4 DIV2K_valid_LR_bicubic_X4; do
  fetch "$DIV2K_URL/$f.zip" "$RAW/$f.zip"
  if [[ ! -f "$RAW/$f.unzipped" ]]; then
    unzip -q -o "$RAW/$f.zip" -d "$ROOT/DIV2K" && touch "$RAW/$f.unzipped"
  fi
done
# Resulting layout: DIV2K/DIV2K_{train,valid}_HR/0001.png
#                   DIV2K/DIV2K_{train,valid}_LR_bicubic/X4/0001x4.png

# ---- BSD100 / Urban100 (standard benchmark HR + bicubic X4 LR) --------------
for ds in BSD100 Urban100; do
  for part in HR LR_x4; do
    fetch "$HF_URL/$ds/resolve/main/data/${ds}_${part}.tar.gz" "$RAW/${ds}_${part}.tar.gz"
    if [[ ! -f "$RAW/${ds}_${part}.untarred" ]]; then
      mkdir -p "$RAW/$ds/$part"
      tar -xzf "$RAW/${ds}_${part}.tar.gz" -C "$RAW/$ds/$part" && touch "$RAW/${ds}_${part}.untarred"
    fi
  done
done

# Normalise benchmark layout (mod-4 HR crop, verify LR == HR/4) and write the manifest.
python3 "$HERE/prepare_benchmarks.py" --root "$ROOT"
python3 "$HERE/make_manifest.py" --root "$ROOT"
python3 "$HERE/protect_data.py" --root "$ROOT"
echo "Staging complete: $ROOT"

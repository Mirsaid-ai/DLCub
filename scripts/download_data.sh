#!/usr/bin/env bash
# Download and extract the raw data for Project 4 (CLIP-like zero-shot CUB), Option F.
#   data/raw/xlsa17/  ResNet-101 features, attributes, proposed split v2 (Xian et al.)  ~922 MB
#   data/raw/reed/    ten descriptions per image (Reed et al., CVPR 2016)              ~821 MB
#   data/raw/cub/     CUB-200-2011 photos, used for retrieval figures only           ~1.15 GB
# Re-running skips finished downloads and resumes partial ones.
# Usage: bash scripts/download_data.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW/xlsa17" "$RAW/reed" "$RAW/cub"

XLSA_URL="https://datasets.d2.mpi-inf.mpg.de/xian/xlsa17.zip"
CUB_URL="https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
REED_DRIVE_ID="0B0ywwgffWnLLZW9uVHNjb2JmNlE"   # cvpr2016_cub.tar.gz, linked from github.com/reedscot/cvpr2016

fetch() {  # url out
  if [ -f "$2.done" ]; then echo "already have $(basename "$2")"; return 0; fi
  curl -fL --retry 5 --retry-delay 5 -C - -sS -o "$2" "$1" && touch "$2.done"
}

fetch_drive() {  # drive-id out  (large files need the "download anyway" confirmation)
  if [ -f "$2.done" ]; then echo "already have $(basename "$2")"; return 0; fi
  local uuid
  uuid=$(curl -sL "https://drive.google.com/uc?id=$1&export=download" \
         | sed -n 's/.*name="uuid" value="\([^"]*\)".*/\1/p' | head -n1)
  curl -fL --retry 5 --retry-delay 5 -C - -sS -o "$2" \
    "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t&uuid=$uuid" \
    && touch "$2.done"
}

echo "Downloading in parallel..."
fetch "$XLSA_URL" "$RAW/xlsa17/xlsa17.zip" & p1=$!
fetch "$CUB_URL" "$RAW/cub/CUB_200_2011.tgz" & p2=$!
fetch_drive "$REED_DRIVE_ID" "$RAW/reed/cvpr2016_cub.tar.gz" & p3=$!
fail=0
for p in $p1 $p2 $p3; do wait "$p" || fail=1; done
[ "$fail" -eq 0 ] || { echo "A download failed; re-run to resume." >&2; exit 1; }

echo "Extracting..."
# Only the CUB part of xlsa17 is needed (the zip also holds AWA1/AWA2/SUN/APY).
extract() {  # dir command...   (runs once per source; marker file makes re-runs cheap)
  local dir="$1"; shift
  if [ -f "$dir/.extracted" ]; then return 0; fi
  "$@" && touch "$dir/.extracted"
}
extract "$RAW/xlsa17" unzip -q -o "$RAW/xlsa17/xlsa17.zip" '*/CUB/*' -d "$RAW/xlsa17"
extract "$RAW/cub"    tar -xzf "$RAW/cub/CUB_200_2011.tgz" -C "$RAW/cub"
extract "$RAW/reed"   tar -xzf "$RAW/reed/cvpr2016_cub.tar.gz" -C "$RAW/reed"

echo "Done. Contents:"
for d in xlsa17 reed cub; do echo "== $d"; ls "$RAW/$d"; done
du -sh "$RAW"/* 2>/dev/null

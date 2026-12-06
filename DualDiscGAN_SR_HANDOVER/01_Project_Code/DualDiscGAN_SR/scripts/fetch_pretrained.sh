#!/usr/bin/env bash
# Download the ESRGAN authors' checkpoints and verify SHA-256 (fail on mismatch).
# Primary source: the official Google Drive folder linked from github.com/xinntao/ESRGAN
#   (folder 17VYV_SoZZesU6mbxz2dMAIccSSlqLecY). Fallback: the byte-identical Hugging Face mirror
#   kadirnar/RRDB_{PSNR,ESRGAN}_x4 (identity verified by hash on 2026-12-03, docs/deviations.md D7).
set -euo pipefail
cd "$(dirname "$0")/.."
get() {  # get DEST SHA256 GDRIVE_ID HF_REPO FILE
  local dest="$1" sha="$2" gid="$3" hf="$4" file="$5"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]] && echo "$sha  $dest" | sha256sum -c --status; then echo "[ok  ] $dest"; return; fi
  rm -f "$dest"
  local url
  for url in "https://drive.usercontent.google.com/download?id=$gid&export=download&confirm=t" \
             "https://huggingface.co/$hf/resolve/main/$file"; do
    if curl -fsSL --retry 3 -o "$dest" "$url" && echo "$sha  $dest" | sha256sum -c --status; then
      chmod 444 "$dest"; echo "[ok  ] $dest  (from ${url%%\?*})"; return
    fi
    echo "[warn] $dest: download failed or SHA-256 mismatch from ${url%%\?*}; trying next source" >&2
    rm -f "$dest"
  done
  echo "HASH MISMATCH / DOWNLOAD FAILED for $dest from every source" >&2; exit 1
}
get pretrained/init/RRDB_PSNR_x4.pth \
    f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc \
    1pJ_T-V1dpb1ewoEra1TGSWl5e6H7M4NN kadirnar/RRDB_PSNR_x4 RRDB_PSNR_x4.pth
get pretrained/external/RRDB_ESRGAN_x4.pth \
    65fece06e1ccb48853242aa972bdf00ad07a7dd8938d2dcbdf4221b59f6372ce \
    1TPrz5QKd8DHHt1k8SRtm6tMiPjz_Qene kadirnar/RRDB_ESRGAN_x4 RRDB_ESRGAN_x4.pth

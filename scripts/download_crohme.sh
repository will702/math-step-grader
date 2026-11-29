#!/usr/bin/env bash
# Best-effort CROHME download. Public mirrors change; if everything fails, follow the manual steps.
# Usage: scripts/download_crohme.sh [dest]   (default data/raw/crohme)
set -uo pipefail
DEST="${1:-data/raw/crohme}"
mkdir -p "$DEST"
cd "$DEST"

URLS=(
  "https://www.cs.rit.edu/~rlaz/files/CROHME2019_data.zip"
  "https://www.isical.ac.in/~crohme/CROHME_data.zip"
  "https://github.com/ThomasLech/CROHME_extractor/archive/refs/heads/master.zip"
)
ok=0
for u in "${URLS[@]}"; do
  f="$(basename "$u")"
  echo ">> trying $u"
  if curl -fL --retry 2 -o "$f" "$u" && unzip -tq "$f" >/dev/null 2>&1; then
    mkdir -p "${f%.zip}" && unzip -qo "$f" -d "${f%.zip}" && ok=1 && echo "ok: $f" && break
  fi
  rm -f "$f"
done

if [ "$ok" = 0 ]; then
  cat <<'EOT'

Automatic download failed. Manual options:
  1. Official TC11 page: https://www.cs.rit.edu/~crohme2019/ or https://tc11.cvc.uab.es/datasets/
     (CROHME 2011/2012/2013/2014/2016/2019 InkML packages).
  2. Kaggle: search "CROHME" (e.g. `kaggle datasets download -d rtatman/handwritten-mathematical-expressions`
     or other community mirrors; requires ~/.kaggle/kaggle.json).
  3. Unzip everything under data/raw/crohme/ so that file paths contain 'train', '2014', '2016', '2019'
     and 'test' (the splitter in mathgrader.data.crohme matches on path keywords).
Then convert:
  uv run python -m mathgrader.data.crohme --src data/raw/crohme --out data/crohme
EOT
  exit 1
fi
echo "Next: uv run python -m mathgrader.data.crohme --src $DEST --out data/crohme"

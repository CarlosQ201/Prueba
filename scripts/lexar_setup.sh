#!/usr/bin/env bash
# Instala y ejecuta Music Flamingo íntegramente desde una unidad externa (p. ej. SSD Lexar).
# Todo queda en la unidad: entorno Python, caché de pip, pesos del Hub y checkpoints.
#
# Uso (con el repositorio ya copiado/clonado en la unidad):
#   bash scripts/lexar_setup.sh                      # instala usando la unidad donde está el repo
#   bash scripts/lexar_setup.sh --download           # ...y descarga los pesos (~16.5 GB) a la unidad
#   source mf_env.sh                                 # en cada terminal nueva
#   python scripts/infer.py --audio cancion.mp3
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MF_HOME="${MF_HOME:-$REPO}"
MODEL="${MODEL:-nvidia/music-flamingo-2601-hf}"
DOWNLOAD=0
[[ "${1:-}" == "--download" ]] && DOWNLOAD=1

echo "Repositorio: $REPO"
echo "MF_HOME (pesos, caché, checkpoints): $MF_HOME"
df -h "$MF_HOME" | tail -1

# exFAT/FAT no admite enlaces simbólicos -> venv con --copies
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Hace falta Python >= 3.10"'
if [[ ! -x "$REPO/.venv/bin/python" ]]; then
  "$PY" -m venv --copies "$REPO/.venv"
fi

cat > "$REPO/mf_env.sh" <<ENV
# source mf_env.sh  -> activa el entorno de Music Flamingo en la unidad
export MF_HOME="$MF_HOME"
export HF_HOME="$MF_HOME/hf_cache"
export PIP_CACHE_DIR="$MF_HOME/pip_cache"
export TORCH_HOME="$MF_HOME/torch_cache"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
source "$REPO/.venv/bin/activate"
ENV
# shellcheck disable=SC1091
source "$REPO/mf_env.sh"

pip install --upgrade pip
pip install -r "$REPO/requirements.txt"

if [[ "$DOWNLOAD" == 1 ]]; then
  python - <<PY
from music_flamingo.weights import download
print("Pesos en:", download("$MODEL"))
PY
fi

# limpia ficheros AppleDouble (._*) que macOS crea en exFAT
command -v dot_clean >/dev/null && dot_clean -m "$REPO" || true

python -m pytest "$REPO/tests" -q -p no:cacheprovider
echo
echo "Listo. En cada terminal:  source \"$REPO/mf_env.sh\""

#!/usr/bin/env bash
# Copia el código del repo (Mac) a la PC de entrenamiento por SSH.
# El shell remoto es wsl.exe y scp no funciona, así que el tar viaja en base64 por stdin.
# No copia data/, .env, .venv ni artefactos.  Uso: scripts/pc/sincronizar.sh [host]
set -euo pipefail
HOST="${1:-pc-bixku}"
cd "$(dirname "$0")/../.."
{
  echo 'mkdir -p ~/ai-model-tutsipink && cd ~/ai-model-tutsipink && base64 -d <<"FIN_TAR" | tar xzf - && echo "sincronizado: $(pwd)"'
  COPYFILE_DISABLE=1 tar czf - --no-xattrs --exclude '__pycache__' --exclude '.pytest_cache' \
    src/modelado src/modelado_spark tests scripts results requirements*.txt .gitignore | base64
  echo 'FIN_TAR'
} | ssh -T "$HOST"

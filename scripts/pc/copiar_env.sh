#!/usr/bin/env bash
# Copia el .env de la raíz del repo (Mac) a la misma ruta del proyecto en la PC.
# scp no funciona porque el shell remoto es wsl.exe, así que el archivo viaja en base64 por el
# stdin de SSH (cifrado). No imprime el contenido. Uso: scripts/pc/copiar_env.sh [host]
set -euo pipefail
HOST="${1:-pc-bixku}"
cd "$(dirname "$0")/../.."
[ -f .env ] || { echo "No existe .env en la raíz del repo" >&2; exit 1; }
{
  echo 'mkdir -p ~/ai-model-tutsipink && umask 077 && base64 -d > ~/ai-model-tutsipink/.env <<"FIN_ENV"'
  base64 < .env
  echo 'FIN_ENV'
  echo 'chmod 600 ~/ai-model-tutsipink/.env && echo ".env copiado: $(wc -l < ~/ai-model-tutsipink/.env) líneas, variables: $(cut -d= -f1 ~/ai-model-tutsipink/.env | grep -v "^#" | paste -sd, -)"'
} | ssh -T "$HOST"

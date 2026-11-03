#!/usr/bin/env bash
# Descarga los datos del CAETEC desde el bucket privado de S3 a data/,
# que git ignora. Cada descarga queda registrada en CloudTrail con tu usuario.
set -euo pipefail

BUCKET="reto-privacidad-datos-814777258996"
REGION="mx-central-1"
PERFIL="${RETO_AWS_PROFILE:-reto-privacidad}"
DESTINO="$(cd "$(dirname "$0")/.." && pwd)/data"

uso() {
  cat <<EOF
Uso: scripts/datos.sh <comando> [carpeta]

  login              Inicia sesión en AWS desde el navegador (dura unas horas)
  listar [carpeta]   Muestra qué archivos hay en el bucket
  descargar [carpeta]
                     Descarga todo, o solo esa carpeta, a data/
                     Solo baja lo nuevo o lo que cambió

Ejemplos:
  scripts/datos.sh login
  scripts/datos.sh listar
  scripts/datos.sh descargar colas/
EOF
}

aws_reto() {
  aws "$@" --profile "$PERFIL" --region "$REGION"
}

requiere_sesion() {
  if ! aws_reto sts get-caller-identity >/dev/null 2>&1; then
    echo "No hay sesión activa o ya venció. Corre primero: scripts/datos.sh login" >&2
    exit 1
  fi
}

if ! command -v aws >/dev/null 2>&1; then
  echo "Falta el AWS CLI v2: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html" >&2
  exit 1
fi

carpeta="${2:-}"
case "${1:-}" in
  login)
    aws login --profile "$PERFIL" --region "$REGION"
    ;;
  listar)
    requiere_sesion
    aws_reto s3 ls "s3://$BUCKET/$carpeta" --recursive --human-readable --summarize
    ;;
  descargar)
    requiere_sesion
    mkdir -p "$DESTINO/$carpeta"
    aws_reto s3 sync "s3://$BUCKET/$carpeta" "$DESTINO/$carpeta"
    echo "Listo: los datos están en data/$carpeta"
    ;;
  *)
    uso
    exit 1
    ;;
esac

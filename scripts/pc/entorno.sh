# Entorno de entrenamiento en la PC (WSL). Uso: source scripts/pc/entorno.sh
# Activa el venv del proyecto y expone las librerías de CUDA que instala tensorflow[and-cuda]
# (sin esto TensorFlow no encuentra libcusolver.so.11 y no detecta la GPU).
RAIZ_BCS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$RAIZ_BCS/.venv/bin/activate"
SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="$(ls -d "$SITE"/nvidia/*/lib | paste -sd:)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$RAIZ_BCS${PYTHONPATH:+:$PYTHONPATH}"
export PYSPARK_PYTHON="$RAIZ_BCS/.venv/bin/python" PYSPARK_DRIVER_PYTHON="$RAIZ_BCS/.venv/bin/python"
export TF_CPP_MIN_LOG_LEVEL=2
cd "$RAIZ_BCS"
# Llaves de S3 del equipo desde el .env (nunca en el código). Sin perfil SSO.
unset AWS_PROFILE
if [ -f "$RAIZ_BCS/.env" ]; then set -a; source "$RAIZ_BCS/.env"; set +a; fi

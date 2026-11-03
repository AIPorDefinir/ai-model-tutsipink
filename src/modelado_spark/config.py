"""Rutas, hiperparámetros y sesión de Spark que comparten los scripts de modelado_spark.

Las credenciales de AWS no están en el código: se leen del entorno o de un archivo .env en la
raíz del repositorio (que está en .gitignore) con las variables AWS_ACCESS_KEY_ID,
AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION y, si son temporales, AWS_SESSION_TOKEN.
"""

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
# Salida de la preparación con Spark: fotos reducidas en Parquet, índice y evaluaciones.
SPARK_DATA = DATA / "spark"
FOTOS_PARQUET = SPARK_DATA / "fotos"
EVALUACIONES_PARQUET = SPARK_DATA / "evaluaciones"
VACAS_PARQUET = SPARK_DATA / "vacas"
PREDICCIONES = SPARK_DATA / "predicciones"
RESULTADOS = RAIZ / "results"
ARTEFACTOS = RAIZ / "modelado" / "artefactos" / "tensorflow"

BUCKET = os.environ.get("BCS_BUCKET", "reto-privacidad-datos-814777258996")
# Carpeta del bucket donde está dataset_bcs/ (indice_imagenes.csv, evaluaciones.csv, imagenes/).
PREFIJO_DATASET = os.environ.get("BCS_PREFIJO", "dataset_bcs").strip("/")
REGION = os.environ.get("AWS_DEFAULT_REGION", "mx-central-1")
# hadoop-aws tiene que coincidir con la versión de Hadoop que trae PySpark (3.5.0 en PySpark 4.3).
HADOOP_AWS = os.environ.get("BCS_HADOOP_AWS", "org.apache.hadoop:hadoop-aws:3.5.0")

# Las fotos se guardan en el Parquet con su lado largo de 512 (512 x 384, proporción 3:4), así los
# aumentos recortan sobre una foto con más detalle que la entrada de la red.
LADO_FOTO = 512
VISTAS = ["posterior", "lateral_izq", "lateral_der"]
K = 5
SEMILLA = 2026
SEMILLAS = [2026, 2027, 2028]
BCS_MIN, BCS_MAX = 1.0, 5.0

# Hiperparámetros comunes, los mismos que la versión de PyTorch (src/modelado/entrenar.py).
BASE = {
    "red": "efficientnet_b0",
    "vistas": "todas",
    "n_etapas": 2,  # etapas finales que se ajustan; 7 = red completa
    "tamano": [384, 288],
    "epocas_max": 40,
    "paciencia": 10,
    "lote": 32,
    # La GPU tiene unos 3.5 GB libres: se acumulan gradientes de microlotes hasta llegar al lote.
    # Como las BatchNorm están congeladas, el resultado es el mismo que con el lote completo.
    "microlote": 16,
    "lr_cola": 3e-4,
    "lr_cabeza": 1e-3,
    "weight_decay": 0.05,
    "huber_beta": 0.25,
    "dropout": 0.3,
    "peso": "vaca",
}

VARIANTES = {
    "b0_cola2_todas": {},
    "b0_completa_todas": {"n_etapas": 7, "lr_cola": 1e-4},
    "b0_cola2_posterior": {"vistas": "posterior"},
}


def hiperparametros(variante, **cambios):
    return {**BASE, **VARIANTES[variante], **cambios, "variante": variante}


def cargar_env():
    """Carga las llaves del equipo del .env de la raíz del repo (si existe).

    Quita AWS_PROFILE para que boto3 y Spark no usen un perfil SSO de la máquina en lugar de las
    llaves del .env. Las variables del .env pisan las que ya estuvieran en el entorno.
    """
    os.environ.pop("AWS_PROFILE", None)
    archivo = RAIZ / ".env"
    if archivo.is_file():
        from dotenv import load_dotenv

        load_dotenv(archivo, override=True)


def crear_spark(nombre, s3=False, una_tarea_a_la_vez=False, memoria="6g"):
    """Sesión de Spark en modo local con todos los núcleos.

    s3: agrega hadoop-aws y toma las credenciales de las variables de entorno.
    una_tarea_a_la_vez: cada tarea pide todos los núcleos, así solo corre un entrenamiento a la vez
    en la GPU. Los procesos de Python no se reutilizan para que cada entrenamiento libere la
    memoria de la GPU al terminar.
    """
    from pyspark.sql import SparkSession

    nucleos = os.cpu_count() or 4
    b = (
        SparkSession.builder.appName(nombre)
        .master(f"local[{nucleos}]")
        .config("spark.driver.memory", memoria)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if s3:
        cargar_env()
        b = (
            b.config("spark.jars.packages", HADOOP_AWS)
            .config("spark.hadoop.fs.s3a.endpoint.region", REGION)
            .config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "software.amazon.awssdk.auth.credentials.EnvironmentVariableCredentialsProvider",
            )
        )
    if una_tarea_a_la_vez:
        b = (
            b.config("spark.task.cpus", str(nucleos))
            .config("spark.python.worker.reuse", "false")
            .config("spark.task.maxFailures", "1")
            .config("spark.network.timeout", "3600s")
            .config("spark.executor.heartbeatInterval", "60s")
        )
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def ruta_s3a(*partes):
    return "s3a://" + "/".join([BUCKET, PREFIJO_DATASET, *partes]).rstrip("/")

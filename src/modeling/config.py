"""Rutas, constantes y lectura de configuraciones del modelado.

Los datos nunca viven en el repo: todas las rutas salen de variables de entorno (con valores por omisión dentro de
carpetas que .gitignore excluye). Las credenciales del bucket se leen del entorno; este módulo no abre ni imprime
ningún archivo de secretos por su cuenta salvo cargar_env(), que solo pasa las variables al proceso.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
CONFIGS = Path(__file__).resolve().parent / "configs"

DATA = Path(os.environ.get("BCS_DATOS", RAIZ / "data"))
DATASET_LOCAL = Path(os.environ.get("BCS_DATASET_LOCAL", DATA / "dataset_bcs"))
SPARK_DATA = DATA / "spark"
FOTOS_PARQUET = SPARK_DATA / "photos"
EVALUACIONES_PARQUET = SPARK_DATA / "evaluations"
VACAS_PARQUET = SPARK_DATA / "cows"
EMBEDDINGS = SPARK_DATA / "embeddings"
PREDICCIONES = SPARK_DATA / "predictions"
RESULTADOS = Path(os.environ.get("BCS_RESULTADOS", RAIZ / "results"))
ARTEFACTOS_RAIZ = Path(os.environ.get("BCS_ARTEFACTOS", RAIZ / "artifacts"))
ARTEFACTOS = ARTEFACTOS_RAIZ / "tensorflow"
AJUSTE_FINO = ARTEFACTOS_RAIZ / "ajuste_fino"

# Pesos externos: se descargan fuera del repo y se indican por variable de entorno
SEGMENTADOR = Path(os.environ.get(
    "BCS_SEGMENTADOR",
    ARTEFACTOS_RAIZ / "segmenter" / "mask_rcnn_inception_resnet_v2_1024x1024_coco17_gpu-8" / "saved_model"))
PESOS_RESNET50_VACAS = Path(os.environ.get(
    "BCS_PESOS_RESNET50_VACAS", ARTEFACTOS_RAIZ / "pesos" / "class_12_box_large.pth"))

# Bucket: s3://$S3_BUCKET/$BCS_PREFIJO/{vacas.csv, indice_imagenes.csv, imagenes/...}
PREFIJO_DATASET = os.environ.get("BCS_PREFIJO", "bcs").strip("/")
REGION = os.environ.get("AWS_DEFAULT_REGION", "mx-central-1")
HADOOP_AWS = os.environ.get("BCS_HADOOP_AWS", "org.apache.hadoop:hadoop-aws:3.5.0")

LADO_FOTO = 512
VISTAS = ["posterior", "lateral_izq", "lateral_der"]
K = 5
SEMILLA = 2026
SEMILLAS = [2026, 2027, 2028]
BCS_MIN, BCS_MAX = 1.0, 5.0
PASO_BCS = 0.25
ENTRADAS = ("original", "segmentada")

# Columnas del índice y de vacas.csv (versión del 5 de noviembre del dataset)
COLUMNAS = {
    "ruta": "ruta",
    "id_vaca": "id_vaca",
    "vista": "vista",
    "fold": "fold",
    "bcs": "bcs_entrenamiento",
    "usar_foto": "usar_en_entrenamiento",
    "usar_vaca": "en_entrenamiento",
}

# Modelos del reto, numerados (el identificador es el nombre de su configuración)
MODELOS = {
    "cnn_propia": "Modelo 1: CNN propia",
    "convnext_tiny": "Modelo 2: ConvNeXt-Tiny preentrenada (congelada + regresión)",
    "eva02_ajuste_fino": "Modelo 3: EVA02 ajuste fino",
    "resnet50_vacas": "Modelo 4: ResNet-50 preentrenada en vacas (externa)",
    "clasificacion_bcs": "Modelo 5: clasificación por clases BCS",
}

# Hiperparámetros de las redes Keras entrenadas de punta a punta (network.py / train.py)
BASE = {
    "red": "efficientnet_b0",
    "vistas": "all",
    "n_etapas": 2,
    "tamano": [384, 288],
    "epocas_max": 40,
    "paciencia": 10,
    "lote": 32,
    "microlote": 16,
    "lr_cola": 3e-4,
    "lr_cabeza": 1e-3,
    "weight_decay": 0.05,
    "huber_beta": 0.25,
    "dropout": 0.3,
    "peso": "vaca",
    "dtype": "float32",
}

VARIANTES = {
    # Modelo 1: CNN propia de 4 bloques, desde cero, foto original
    "cnn_propia": {"red": "cnn_propia"},
    # Referencia del 3 de noviembre (EfficientNetB0 con ajuste parcial); se conserva documentada, no es candidato
    "b0_last2_all": {},
    "b0_full_all": {"n_etapas": 7, "lr_cola": 1e-4},
    "b0_last2_posterior": {"vistas": "posterior"},
}


def usar_datos(datos, resultados=None, artefactos=None, dataset_local=None):
    """Apunta todas las rutas a otra carpeta de datos (p. ej. la demostración sintética). Fija también las variables
    de entorno para que los procesos de Python que lanza Spark vean las mismas rutas; llamar ANTES de crear_spark."""
    global DATA, DATASET_LOCAL, SPARK_DATA, FOTOS_PARQUET, EVALUACIONES_PARQUET, VACAS_PARQUET, EMBEDDINGS
    global PREDICCIONES, RESULTADOS, ARTEFACTOS_RAIZ, ARTEFACTOS, AJUSTE_FINO
    DATA = Path(datos)
    DATASET_LOCAL = Path(dataset_local) if dataset_local else DATA / "dataset_bcs"
    RESULTADOS = Path(resultados) if resultados else DATA / "results"
    ARTEFACTOS_RAIZ = Path(artefactos) if artefactos else DATA / "artifacts"
    os.environ.update({"BCS_DATOS": str(DATA), "BCS_DATASET_LOCAL": str(DATASET_LOCAL),
                       "BCS_RESULTADOS": str(RESULTADOS), "BCS_ARTEFACTOS": str(ARTEFACTOS_RAIZ)})
    SPARK_DATA = DATA / "spark"
    FOTOS_PARQUET = SPARK_DATA / "photos"
    EVALUACIONES_PARQUET = SPARK_DATA / "evaluations"
    VACAS_PARQUET = SPARK_DATA / "cows"
    EMBEDDINGS = SPARK_DATA / "embeddings"
    PREDICCIONES = SPARK_DATA / "predictions"
    ARTEFACTOS = ARTEFACTOS_RAIZ / "tensorflow"
    AJUSTE_FINO = ARTEFACTOS_RAIZ / "ajuste_fino"


def hiperparametros(variante, **cambios):
    return {**BASE, **VARIANTES[variante], **cambios, "variante": variante}


def cargar_config(ruta):
    """Lee una configuración YAML de modelo y completa los valores por omisión."""
    import yaml

    ruta = Path(ruta)
    if not ruta.is_file():
        nombre = ruta.name if ruta.suffix else f"{ruta.name}.yaml"
        hallados = [CONFIGS / nombre] if (CONFIGS / nombre).is_file() else sorted(CONFIGS.glob(f"*_{nombre}"))
        if len(hallados) != 1:
            raise FileNotFoundError(f"No se encontró la configuración {ruta} (ni en {CONFIGS})")
        ruta = hallados[0]
    cfg = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    cfg.setdefault("protocolo", "laboratorio")
    cfg.setdefault("semilla", SEMILLA)
    cfg.setdefault("agregacion_vaca", "media")
    cfg.setdefault("salida_redondeada", True)
    cfg.setdefault("entrada", "segmentada")
    if cfg["entrada"] not in ENTRADAS:
        raise ValueError(f"entrada desconocida: {cfg['entrada']}")
    if cfg["protocolo"] not in ("laboratorio", "cv5"):
        raise ValueError(f"protocolo desconocido: {cfg['protocolo']}")
    cfg["_archivo"] = str(ruta)
    return cfg


def fotos_parquet(entrada="original"):
    return FOTOS_PARQUET if entrada == "original" else SPARK_DATA / f"photos_{entrada}"


def cargar_env():
    """Pasa al entorno las variables de un .env local si existe (credenciales del bucket). No imprime nada."""
    os.environ.pop("AWS_PROFILE", None)
    archivo = RAIZ / ".env"
    if archivo.is_file():
        from dotenv import load_dotenv

        load_dotenv(archivo, override=True)


def bucket():
    cargar_env()
    return os.environ["S3_BUCKET"]


def crear_spark(nombre, s3=False, una_tarea_a_la_vez=False, memoria="6g", nucleos=None):
    from pyspark.sql import SparkSession

    nucleos = nucleos or os.cpu_count() or 4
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
        # Una sola tarea ocupa todos los núcleos: así una GPU no se comparte entre dos entrenamientos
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
    return "s3a://" + "/".join([bucket(), PREFIJO_DATASET, *partes]).rstrip("/")

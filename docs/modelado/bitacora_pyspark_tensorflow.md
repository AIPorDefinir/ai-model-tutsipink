# Bitácora: entrenamiento con PySpark y TensorFlow en GPU

Lista de las acciones que tomamos para entrenar el modelo de BCS de punta a punta con PySpark y TensorFlow, en orden. Sirve de base para documentar la fase de Modelado.

## Decisiones del equipo

* Todo el flujo pasa por PySpark: lectura de S3, preparación de las fotos, orquestación de los entrenamientos y cálculo de métricas. TensorFlow hace el entrenamiento en la GPU dentro de las tareas de Spark.
* Framework de la red: TensorFlow con Keras (la versión anterior estaba en PyTorch con timm).
* Se prueban dos formas de ajuste fino: solo las últimas 2 etapas de EfficientNet-B0 (como en la versión de CPU) y la red completa, que ahora es viable con la GPU.
* Las credenciales de AWS se leen de un archivo .env que solo existe en la máquina de entrenamiento y que está en .gitignore. No hay llaves en el código.
* Nada se sube a GitHub sin confirmación.

## Máquina de entrenamiento

| Concepto | Valor |
| :---- | :---- |
| Equipo | PC de escritorio de Facundo (pc-bixku), Windows con WSL Ubuntu 24.04 |
| GPU | NVIDIA GeForce RTX 3050 con 6 GB (unos 2.5 GB ya los usa Windows) |
| CPU y RAM | 12 hilos, 15 GB de RAM para WSL |
| Acceso | SSH por Tailscale desde la Mac mini. El shell remoto es wsl.exe, así que los comandos se mandan por stdin (ssh -T pc-bixku < script.sh) y los archivos viajan como tar en base64 (scp no funciona con ese shell). |

## Acciones

1. **Revisión del repositorio y del estado del modelado.** El modelo de referencia es EfficientNet-B0 con ajuste fino de las 2 últimas etapas en PyTorch y CPU, promedio de 3 semillas: MAE a nivel vaca de 0.246 ± 0.012 en la validación cruzada de 5 pliegues por vaca (results/comparacion.md). Los datos son 325 fotos de 66 vacas.
2. **Revisión de la PC.** El venv existente (~/spark) tenía PySpark 4.3.0, TensorFlow 2.21.0, PyTorch 2.11 con CUDA y Java 17, pero TensorFlow no detectaba la GPU: las librerías de CUDA de ese venv son las de PyTorch y no coinciden con las que espera TensorFlow. No lo modificamos.
3. **Entorno nuevo del proyecto en la PC.** Con uv creamos ~/ai-model-tutsipink/.venv con Python 3.12 e instalamos tensorflow[and-cuda]==2.21.0, pyspark==4.3.0, pyarrow, pandas, pillow, boto3 y python-dotenv.
4. **Arreglo de la detección de la GPU.** TensorFlow seguía sin ver la GPU porque no encontraba libcusolver.so.11, que sí viene en el paquete nvidia-cusolver-cu12. Se resolvió agregando las carpetas nvidia/*/lib del venv a LD_LIBRARY_PATH (lo hace el script scripts/pc/entorno.sh). Con eso TensorFlow detecta la RTX 3050 y corre operaciones en ella.
5. **Pesos preentrenados.** Keras descarga EfficientNetB0 con pesos de ImageNet (efficientnetb0_notop.h5, 16.7 MB) sin credenciales. Son pesos distintos a los de timm (efficientnet_b0.ra_in1k) que usaba la versión de PyTorch, así que los resultados no tienen por qué ser idénticos.
6. **Archivo .env y .gitignore.** Agregamos .env, spark-warehouse/, metastore_db/ y derby.log al .gitignore.
7. **Código nuevo en src/modelado_spark/** (la versión de PyTorch en src/modelado/ no se modificó):
   * config.py: rutas, hiperparámetros (los mismos de PyTorch), variantes y la sesión de Spark en modo local. Con s3=True agrega hadoop-aws 3.5.0 (la versión de Hadoop de PySpark 4.3) y toma las credenciales de las variables de entorno del .env.
   * preparar.py (Spark): lee indice_imagenes.csv, evaluaciones.csv y vacas.csv del bucket con s3a://, valida el índice (una etiqueta y un pliegue por vaca, vistas válidas, BCS en escala, pliegues 0 a 4, vacas iguales a vacas.csv), lee las fotos como binarios (binaryFile), las une al índice por su ruta y las reduce a 512 x 384 con una UDF de pandas (enderezadas según su EXIF). Guarda data/spark/fotos/ en Parquet particionado por pliegue.
   * red_tf.py (TensorFlow): EfficientNetB0 de Keras con cabeza lineal centrada en la media del entrenamiento, aumentos en cada época, AdamW con dos tasas, calentamiento de una época, pérdida Huber con peso por vaca, paro temprano con el MAE por vaca y predicción con la foto y la foto volteada.
   * entrenar.py (Spark + TensorFlow): cada entrenamiento (variante, semilla, pliegue de prueba) es una tarea de Spark que corre con mapInPandas y entrena en la GPU. Las tareas corren de una en una (spark.task.cpus = todos los núcleos) y cada una en un proceso de Python nuevo (spark.python.worker.reuse = false) para liberar la memoria de la GPU. Las predicciones fuera de pliegue se guardan en Parquet particionado por variante y semilla.
   * evaluar.py (Spark): métricas por pliegue a nivel foto y vaca, MAE contra las evaluaciones reales, ensamble de semillas y evaluación con solo fotos posteriores, con el mismo formato de results/modelos/ y la misma tabla comparativa que la versión de PyTorch.
   * scripts/pc/entorno.sh (activa el entorno en la PC), scripts/pc/sincronizar.sh (copia el código de la Mac a la PC) y requirements-spark.txt.
8. **Variantes.** b0_cola2_todas (últimas 2 etapas, como el modelo de PyTorch), b0_completa_todas (red completa, con tasa de 1e-4 para la red porque se ajustan también las primeras capas) y b0_cola2_posterior (solo vista posterior). Los hiperparámetros se fijaron antes de entrenar y no se ajustan con el pliegue de prueba.
9. **Pruebas** (tests/test_modelado_spark.py, 5 pruebas, todas pasan en la PC): las métricas de Spark dan exactamente lo mismo que las de pandas de src/modelado/metricas.py (incluidos errores de exactamente 0.25 y 0.5), la reducción de fotos respeta el EXIF, los pesos por vaca, las capas entrenables (solo block6, block7, top y cabeza; ninguna BatchNorm) y un entrenamiento corto.
10. **pandas 2 en el entorno de Spark.** PySpark 4.3 avisa que todavía no soporta del todo pandas 3, así que el venv del proyecto usa pandas 2.3.3.
11. **Medición de memoria y velocidad en la GPU** (96 fotos sintéticas, 3 épocas, float32). Windows usaba 1.85 GB de los 6 GB de la GPU.

| Variante | Microlote | Velocidad (fotos/s) | Pico de memoria en la GPU |
| :---- | ----: | ----: | ----: |
| Últimas 2 etapas | 16 | 69 | 0.52 GB |
| Red completa | 8 | 28 | 1.34 GB |
| Red completa | 16 | ~30 a 70 | 2.55 GB |

   Elegimos microlote 16 con acumulación de gradientes hasta el lote de 32 para las dos variantes, en float32 (sin precisión mixta).
12. **Credenciales de S3.** Usamos las access keys del equipo (las mismas que en Colab están como los Secrets AWS_KEY_ID y AWS_SECRET), no el perfil SSO de la Mac. Las pone Facundo en un .env en la raíz del repo (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY y AWS_DEFAULT_REGION=mx-central-1). El .env está en .gitignore y nunca se escribe en el código ni en el chat.
    * En la Mac se carga con `unset AWS_PROFILE; set -a; source .env; set +a` y se revisa con `aws sts get-caller-identity` que la identidad sea el usuario IAM de las llaves y no el rol de SSO.
    * A la PC se copia con scripts/pc/copiar_env.sh (base64 por el stdin de SSH, porque scp no funciona con el shell wsl.exe) y queda con permisos 600. scripts/pc/entorno.sh lo carga de la misma forma, y config.cargar_env() quita AWS_PROFILE antes de leerlo.
    * Spark lee S3 con s3a y el proveedor de credenciales de variables de entorno. Como PySpark 4.3 trae Hadoop 3.5, que usa el AWS SDK v2, el nombre de la clase es software.amazon.awssdk.auth.credentials.EnvironmentVariableCredentialsProvider (el equivalente v2 de com.amazonaws.auth.EnvironmentVariableCredentialsProvider).
13. **Descargar primero y procesar después.** En lugar de que Spark lea del bucket con s3a, el dataset se descarga una vez al disco de la PC (data/dataset_bcs/) con boto3 y las llaves del .env (src/modelado_spark/descargar.py: revisa la identidad con STS, conserva la estructura de carpetas y no vuelve a bajar lo que ya está). Después Spark lo procesa desde el disco (preparar.py). Así no hace falta el paquete hadoop-aws ni configurar s3a, y se puede volver a procesar sin descargar otra vez. La lectura directa con s3a queda como opción (preparar.py --s3).
14. **El .env fuera de git y verificación de las llaves en la Mac.** En el checkout del submódulo (reto/ai-model-tutsipink, rama feat/descarga-datos) el .env aparecía como archivo sin seguimiento. Se agregaron a .gitignore `.env`, `.env.*`, `spark-warehouse/`, `metastore_db/` y `derby.log`; `git check-ignore` confirma que el .env queda ignorado y ya no sale en `git status`. Con `unset AWS_PROFILE` y el .env cargado, `aws sts get-caller-identity` devuelve el usuario IAM `facundo.barbera` de la cuenta 814777258996 (no el rol de SSO).
15. **El submódulo al día con main.** Con `git fetch` se vio que origin/main avanzó de 6ca0bc7 (PR #33) a 483d804 (PR #57), la misma base de feat/Modeling. La rama local feat/descarga-datos no tenía commits propios, así que se adelantó a origin/main con fast-forward. Los cambios sin commit (la sección «Datos» del README y el .gitignore) se guardaron en un stash y se volvieron a aplicar; el conflicto en el README se resolvió dejando las dos partes. El .env sigue ignorado.
16. **El trabajo de modelado al submódulo.** Por decisión de Facundo, el código pasó del clon de trabajo (/Volumes/Taller/projects/tec/ai-model-tutsipink) al submódulo reto/ai-model-tutsipink. Con `git fetch` desde el clon local, sin pasar por GitHub, se creó ahí la rama feat/Modeling, con los 5 commits de modelado en PyTorch sobre main 483d804. Después se copiaron los archivos sin commit: src/modelado_spark/, tests/test_modelado_spark.py, scripts/pc/, requirements-spark.txt y esta bitácora. Los cambios de feat/descarga-datos (la sección «Datos» del README, scripts/datos.sh y el .gitignore del .env) vinieron con el cambio de rama; en el .gitignore se juntaron los dos bloques. Desde aquí, el submódulo es la copia de trabajo.

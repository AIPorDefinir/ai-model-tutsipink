# Modelado BCS: cómo reproducir

Código de la etapa 4 (Modeling) del reto CAETEC: estimar la condición corporal (BCS, escala 1–5 en pasos de 0.25)
de cada vaca a partir de sus fotos. El flujo es reproducible y está orquestado con **PySpark**. El documento de la
etapa está en [`src/reports/04-modeling`](../reports/04-modeling) y la demostración de punta a punta en
[`src/notebooks/04-modeling`](../notebooks/04-modeling/01_modeling_bcs_problem.ipynb).

## Modelos

| | Modelo | Configuración | Papel |
|---|---|---|---|
| 1 | CNN propia | `configs/modelo1_cnn_propia.yaml` | modelo base, entrenado desde cero |
| 2 | ConvNeXt-Tiny preentrenada (congelada + regresión) | `configs/modelo2_convnext_tiny.yaml` | referencia congelada |
| 3 | EVA02 ajuste fino | `configs/modelo3_eva02_ajuste_fino.yaml` | versión con ajuste fino (5 semillas) |
| 4 | ResNet-50 preentrenada en vacas (externa) | `configs/modelo4_resnet50_vacas.yaml` | **candidato final** |
| 5 | Clasificación por clases BCS | `configs/modelo5_clasificacion_bcs.yaml` | clase más probable / valor esperado |

Los Modelos 2 y 4 usan la misma cabeza: regresión con la receta elegida entre 25 (ridge con 4 reglas para el alfa, o
MLP, × 5 estiramientos) por CV anidada dentro del TRAIN (`heads.py`). El Modelo 5 reutiliza los embeddings del 4.

**Salida redondeada a 0.25.** Paso común de post-proceso: la predicción se redondea al múltiplo de 0.25 más cercano y
se recorta al rango de BCS del TRAIN, porque la escala BCS se califica en pasos de 0.25 (Edmonson et al., 1989;
Ferguson et al., 1994). Se reporta **en columna aparte**: para etiquetas en la rejilla equivale a aceptar errores
continuos de hasta ~0.375, así que no reemplaza la cifra continua.

## Métrica y protocolo

- **Métrica principal:** % de **vacas** (no fotos) con |error| ≤ 0.25, reportado como **n/76**. Acompañan el MAE por
  vaca y el % de vacas dentro de ±0.50.
- **Pliegues:** columna `fold` del índice (5 pliegues por vaca; una vaca y todas sus fotos en un solo pliegue).
- **Protocolo `laboratorio` (por omisión):** en el pliegue externo k, el pliegue k no se usa, el pliegue (k+1) mod 5 se
  evalúa y los otros 3 son el TRAIN. `cv5` (opcional, `--protocolo cv5`): se evalúa k y se entrena con los otros 4.
  En los dos, cada vaca se evalúa exactamente una vez y **toda elección sale de CV interna del TRAIN**.
- **Vaca** = promedio de sus fotos (mediana en el Modelo 3).

## Requisitos y datos

Python 3.12, Java 17 (PySpark) y GPU para segmentar, para los Modelos 1 y 3 y para los extractores.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # pipeline completo
pip install -r requirements-dev.txt      # solo pruebas (CPU)
```

Nada de datos, etiquetas, predicciones, embeddings ni pesos vive en Git. Rutas por variables de entorno:

| Variable | Qué indica | Por omisión |
|---|---|---|
| `S3_BUCKET`, `BCS_PREFIJO` | bucket y prefijo del dataset (`vacas.csv`, `indice_imagenes.csv`, `imagenes/`) | prefijo `bcs` |
| `BCS_DATASET_LOCAL` | copia local del dataset | `data/dataset_bcs` |
| `BCS_DATOS` | Parquet intermedios (fotos, embeddings, predicciones por vaca) | `data/` |
| `BCS_RESULTADOS` | resúmenes agregados (`resumen.json`) | `results/` |
| `BCS_ARTEFACTOS` | logs, pesos entrenados, partes del ajuste fino | `artifacts/` |
| `BCS_SEGMENTADOR` | carpeta `saved_model` de Mask R-CNN (TF2 Detection Model Zoo, COCO) | `artifacts/segmenter/...` |
| `BCS_PESOS_RESNET50_VACAS` | `class_12_box_large.pth` (Figshare, doi:10.6084/m9.figshare.21372000.v1, CC BY 4.0) | `artifacts/pesos/` |
| `BCS_VACAS_ESPERADAS` | opcional: falla la validación si el número de vacas no coincide (p. ej. 76) | — |

Las credenciales del bucket se toman del entorno (variables estándar de AWS).

## Reproducir

```bash
# 0. (opcional) copia local del bucket; o usa --s3 en el paso 1 para leer directo con s3a
python -m src.modeling.download

# 1-5. de punta a punta, un modelo por configuración (cada etapa se salta si ya existe su salida; --forzar la rehace)
python -m src.modeling.pipeline --config src/modeling/configs/modelo4_resnet50_vacas.yaml
python -m src.modeling.pipeline --config src/modeling/configs/modelo2_convnext_tiny.yaml
python -m src.modeling.pipeline --config src/modeling/configs/modelo5_clasificacion_bcs.yaml
python -m src.modeling.pipeline --config src/modeling/configs/modelo1_cnn_propia.yaml
python -m src.modeling.pipeline --config src/modeling/configs/modelo3_eva02_ajuste_fino.yaml

# etapas sueltas
python -m src.modeling.pipeline --config resnet50_vacas --etapas entrenar evaluar
python -m src.modeling.evaluate --modelo resnet50_vacas

# pruebas (datos sintéticos)
pytest tests
```

Etapas: `preparar` → `segmentar` (entrada segmentada) → `embeddings` (Modelos 2, 4, 5) → `entrenar` → `evaluar`.
Las predicciones por vaca quedan en `$BCS_DATOS/spark/predictions/<modelo>/` y el resumen agregado en
`$BCS_RESULTADOS/<modelo>/resumen.json`.

## Qué usa PySpark y qué no

| Paso | Motor | Por qué |
|---|---|---|
| Ingesta, validación, filtrado, unión foto-vaca, partición por pliegue (`prepare.py`) | PySpark (DataFrames, `binaryFile`, `pandas_udf`) | lectura directa de S3/local y escritura en Parquet particionado |
| Segmentación (`segmentation.py`) | PySpark `mapInPandas` + TensorFlow | Spark reparte los lotes; el modelo corre dentro de cada tarea |
| Embeddings (`embeddings.py`) | PySpark `mapInPandas` + Keras / PyTorch | ídem, por lotes, un extractor por partición |
| Entrenamiento por pliegue (`tasks.py`, `train.py`, `finetune.py`) | PySpark reparte una tarea por pliegue (y semilla); dentro, NumPy/SciPy, Keras o PyTorch | las cabezas y redes no son algoritmos distribuidos: Spark orquesta, cada tarea entrena en un proceso |
| Combinación de semillas del Modelo 3 (`finetune.combinar`) | pandas en el driver | son unos cientos de filas; se escribe al mismo Parquet |
| Evaluación (`evaluate.py`) | PySpark SQL | agregados por vaca, por pliegue y totales |

Con GPU, la sesión usa una sola tarea a la vez (`spark.task.cpus` = núcleos) para no compartir la GPU entre dos
entrenamientos. Las 25 recetas, la logística y los mapas de estiramiento son NumPy/SciPy puros (sin MLlib) para
reproducir exactamente la selección anidada por vaca.

## Resultados (n = 76 vacas)

| Modelo | Vacas ±0.25 | MAE | % ±0.50 | Salida redondeada a 0.25 |
|---|---|---|---|---|
| 1. CNN propia | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 2. ConvNeXt-Tiny preentrenada | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 3. EVA02 ajuste fino | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 4. ResNet-50 preentrenada en vacas | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 5. Clasificación BCS (clase más probable) | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | no aplica (ya es una clase) |
| 5. Clasificación BCS (valor esperado) | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |

## Archivos

| Archivo | Contenido |
|---|---|
| `pipeline.py` | punto de entrada y etapas |
| `config.py`, `configs/` | rutas por entorno, constantes, configuraciones YAML |
| `prepare.py`, `download.py` | ingesta y preparación (PySpark), copia local del bucket |
| `segmentation.py`, `embeddings.py` | segmentación y extractores congelados por lotes |
| `protocol.py`, `metrics.py`, `evaluate.py` | pliegues, métricas por vaca, evaluación con Spark |
| `heads.py`, `classification.py` | 25 recetas con selección anidada; logística multiclase |
| `network.py`, `train.py` | redes Keras de punta a punta (Modelo 1) |
| `finetune.py` | ajuste fino de EVA02 y combinación de semillas (Modelo 3) |
| `synthetic.py` | dataset sintético para pruebas y demostración |

`network.py`/`train.py` conservan como referencia la variante EfficientNetB0 del 3 de noviembre (`b0_*`, ajuste
parcial); ya no es candidata y ahora sigue el mismo protocolo (época de paro dentro del TRAIN):
`python -m src.modeling.train --variante b0_last2_all`.

## Referencias

- Edmonson, A. J., Lean, I. J., Weaver, L. D., Farver, T., & Webster, G. (1989). A body condition scoring chart for
  Holstein dairy cows. *Journal of Dairy Science*, 72(1), 68–78.
- Ferguson, J. D., Galligan, D. T., & Thomsen, N. (1994). Principal descriptors of body condition score in Holstein
  cows. *Journal of Dairy Science*, 77(9), 2695–2703.
- Nagy et al. (2023). Pesos de un detector de anca con backbone ResNet-50, Figshare,
  doi:10.6084/m9.figshare.21372000.v1 (CC BY 4.0).
- Liu, Z. et al. (2022). A ConvNet for the 2020s. *CVPR*.
- Fang, Y. et al. (2024). EVA-02: A visual representation for neon genesis. *Image and Vision Computing*.
- He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). Mask R-CNN. *ICCV*.

## Anexo: equivalencias con los códigos del laboratorio

Solo para trazabilidad con las notas internas de experimentación del equipo.

| Aquí | Código de laboratorio |
|---|---|
| Modelo 1: CNN propia (`cnn_propia`) | M00 |
| Modelo 2: ConvNeXt-Tiny preentrenada (`convnext_tiny`) | M10 |
| Modelo 3: EVA02 ajuste fino (`eva02_ajuste_fino`) | M34 |
| Modelo 4: ResNet-50 preentrenada en vacas (`resnet50_vacas`) | M42 |
| Modelo 5: clasificación por clases BCS (`clasificacion_bcs`), clase más probable / valor esperado | M60 / M60e |
| Salida redondeada a 0.25 | sufijo +R |

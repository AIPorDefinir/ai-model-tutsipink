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
| 4 | ResNet-50 preentrenada en vacas (externa) | `configs/modelo4_resnet50_vacas.yaml` | regresión sobre los embeddings que usa el Modelo 5 |
| 5 | Clasificación por clases BCS | `configs/modelo5_clasificacion_bcs.yaml` | **modelo final oficial**: valor esperado con salida redondeada a 0.25 (clase más probable como lectura secundaria) |

### Detalle de cada modelo

Las medidas de entrada se dan como alto × ancho (fotos verticales).

| | Entrada | Red | Entrenamiento | Predicción |
|---|---|---|---|---|
| 1 | foto original, 384 × 288 | 4 bloques [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] (32/64/128/256 filtros) → GAP → Dropout 0.3 → Dense 1; desde cero (He et al., 2016, para el diseño por bloques) | AdamW (Loshchilov & Hutter, 2019), lr 3e-4 en el cuerpo y 1e-3 en la cabeza, weight decay 0.05, calentamiento lineal de 1 época y luego lr constante; lote 32 como 2 microlotes de 16; Huber (Huber, 1964) con β 0.25 y peso 1/fotos de la vaca; paciencia 10, máximo 40 épocas en un pliegue interno del TRAIN, y reentrenamiento con todo el TRAIN | media con el reflejo horizontal, recortada a [1, 5] |
| 2 | foto segmentada, 384 × 288 | ConvNeXt-Tiny ImageNet (Liu et al., 2022), congelada; GAP de 768 promediado con el reflejo | cabeza de regresión: la receta elegida entre 25 (ver abajo) | recortada a [1, 5] |
| 3 | foto segmentada, 392 × 294 | EVA02-B/14 `eva02_base_patch14_224.mim_in22k` (Fang et al., 2024), toda entrenable; cabeza Dropout 0.3 + lineal sobre [CLS, media de tokens] | AdamW, lr del backbone ∈ {1e-5, 3e-5} y época (de 15) por CV interna del TRAIN, lr de la cabeza 1e-3, weight decay 0.05, calentamiento de 1 época y coseno; lote 8 con gradient checkpointing; Huber β 0.25 con peso 1/fotos; aumentos: reflejo, rotación ±10°, recorte (escala 0.85–1), brillo y contraste ±0.1; 5 semillas | foto = media de semillas, vaca = mediana de sus fotos; pendiente ±0.25 solo si mejora estrictamente la CV anidada |
| 4 | foto segmentada, 512 × 384 | ResNet-50 del detector de anca de Nagy et al. (2023), FrozenBN, congelada; GAP de res5 (2048) promediado con el reflejo; entrada BGR menos la media de píxel del checkpoint | cabeza de regresión: la receta elegida entre 25 | recortada a [1, 5] |
| 5 | embeddings del Modelo 4 | logística multiclase sobre la rejilla de 0.25 que cubre el rango del TRAIN; objetivo suave repartido entre las dos clases vecinas para BCS x.125 | L-BFGS-B (SciPy), objetivo C·Σ w·CE + ½‖W‖² con w = 1/fotos; C ∈ 10^(−4…1, paso 0.5) × peso de clase {ninguno, balanceado} por CV anidada | vaca = media de probabilidades → valor esperado (oficial, redondeado a 0.25) o clase más probable (secundaria) |

**Recetas de regresión de los Modelos 2 y 4** (`heads.py`): receta = base × estiramiento.
- **Bases:** ridge ponderada por SVD con α ∈ logspace(−1, 5, 25), elegido por una de 4 reglas (min, 1se, ens1se,
  enstop5), o un MLP NumPy de una capa oculta (rejilla de 16 configuraciones, 3 semillas, paro temprano).
- **Estiramientos:** ninguno, afín, inverso, isotónico o pendiente, ajustados sobre las predicciones fuera de pliegue
  de las vacas del TRAIN.
- **Elección:** CV anidada dentro del TRAIN. Gana la receta con más vacas dentro de ±0.25; luego, menor MAE; luego, el
  orden de la lista.

**Segmentación** (`segmentation.py`): Mask R-CNN (He et al., 2017) entrenada en COCO (Lin et al., 2014), clase 21
(vaca). Se toma la detección más grande con puntaje ≥ 0.5 (o ≥ 0.3 si no hay otra), se dilata la máscara y el fondo
se pinta de gris (124, 116, 104). Si no hay detección útil se conserva la foto original y su estado queda registrado.

**Salida redondeada a 0.25.** Paso común de post-proceso: la predicción se redondea al múltiplo de 0.25 más cercano y
se recorta al rango de BCS del TRAIN, porque la escala BCS se califica en pasos de 0.25 (Edmonson et al., 1989;
Ferguson et al., 1994). Se reporta **en columna aparte**: para etiquetas en la rejilla equivale a aceptar errores
continuos de hasta ~0.375, así que no reemplaza la cifra continua.

**Lectura oficial.** El modelo final es el Modelo 5 leído como **valor esperado con salida redondeada a 0.25**. Su
configuración lo declara en `lectura_oficial` y `evaluate.py` lo escribe aparte en `resumen.json` (clave
`lectura_oficial`). La clase más probable se sigue reportando como lectura secundaria.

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
| `BCS_ARTEFACTOS` | registros de entrenamiento y partes del ajuste fino | `artifacts/` |
| `BCS_SEGMENTADOR` | carpeta `saved_model` de `mask_rcnn_inception_resnet_v2_1024x1024_coco17_gpu-8` (TF2 Detection Model Zoo) | `artifacts/segmentador/...` |
| `BCS_PESOS_RESNET50_VACAS` | `class_12_box_large.pth` del conjunto de Solymosi y Nagy (2022), CC BY 4.0 | `artifacts/pesos/` |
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
La preparación filtra las fotos usables y las vacas elegibles, une foto y vaca, valida (columnas, un BCS y un pliegue
por vaca, vistas, escala, pliegues 0–4, rutas únicas), reduce cada foto a 512 px de lado y escribe
`$BCS_DATOS/spark/fotos/` particionado por pliegue. Las predicciones por vaca quedan en
`$BCS_DATOS/spark/predicciones/<modelo>/` y el resumen agregado en `$BCS_RESULTADOS/<modelo>/resumen.json`.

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
reproducir exactamente la selección anidada por vaca (Zaharia et al., 2016, para el modelo de ejecución de Spark).

## Resultados (n = 76 vacas)

| Modelo | Vacas ±0.25 | MAE | % ±0.50 | Salida redondeada a 0.25 |
|---|---|---|---|---|
| 1. CNN propia | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 2. ConvNeXt-Tiny preentrenada | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 3. EVA02 ajuste fino | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 4. ResNet-50 preentrenada en vacas | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 5. Clasificación BCS (valor esperado), **oficial con salida redondeada a 0.25** | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] |
| 5. Clasificación BCS (clase más probable), secundaria | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | [pendiente: corrida 76 vacas] | no aplica (ya es una clase) |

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
| `tasks.py` | tareas por pliegue que reparte Spark |
| `synthetic.py` | dataset sintético para pruebas y demostración |

`network.py`/`train.py` conservan como referencia la variante EfficientNetB0 del 3 de noviembre (Tan & Le, 2019;
`b0_*`, ajuste parcial con BatchNorm congelada). Ya no es candidata y ahora sigue el mismo protocolo (época de paro
dentro del TRAIN): `python -m src.modeling.train --variante b0_last2_all`.

## Referencias

- Edmonson, A. J., Lean, I. J., Weaver, L. D., Farver, T., & Webster, G. (1989). A body condition scoring chart for
  Holstein dairy cows. *Journal of Dairy Science, 72*(1), 68–78. https://doi.org/10.3168/jds.S0022-0302(89)79081-0
- Fang, Y., Sun, Q., Wang, X., Huang, T., Wang, X., & Cao, Y. (2024). EVA-02: A visual representation for neon
  genesis. *Image and Vision Computing, 149*, Artículo 105171. https://doi.org/10.1016/j.imavis.2024.105171
- Ferguson, J. D., Galligan, D. T., & Thomsen, N. (1994). Principal descriptors of body condition score in Holstein
  cows. *Journal of Dairy Science, 77*(9), 2695–2703. https://doi.org/10.3168/jds.S0022-0302(94)77212-X
- He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). Mask R-CNN. En *Proceedings of the IEEE International
  Conference on Computer Vision* (pp. 2980–2988). https://doi.org/10.1109/ICCV.2017.322
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En *Proceedings of the
  IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90
- Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics, 35*(1),
  73–101. https://doi.org/10.1214/aoms/1177703732
- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014).
  Microsoft COCO: Common objects in context. En *Computer Vision – ECCV 2014* (pp. 740–755). Springer.
  https://doi.org/10.1007/978-3-319-10602-1_48
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. En
  *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 11966–11976).
  https://doi.org/10.1109/CVPR52688.2022.01167
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *International Conference on
  Learning Representations*. https://openreview.net/forum?id=Bkg6RiCqY7
- Nagy, S. Á., Kilim, O., Csabai, I., Gábor, G., & Solymosi, N. (2023). Impact evaluation of score classes and
  annotation regions in deep learning-based dairy cow body condition prediction. *Animals, 13*(2), Artículo 194.
  https://doi.org/10.3390/ani13020194
- Solymosi, N., & Nagy, S. (2022). *best model pth files* [Conjunto de datos]. figshare.
  https://doi.org/10.6084/m9.figshare.21372000.v1
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. En
  *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR.
- Zaharia, M., Xin, R. S., Wendell, P., Das, T., Armbrust, M., Dave, A., Meng, X., Rosen, J., Venkataraman, S.,
  Franklin, M. J., Ghodsi, A., Gonzalez, J., Shenker, S., & Stoica, I. (2016). Apache Spark: A unified engine for big
  data processing. *Communications of the ACM, 59*(11), 56–65. https://doi.org/10.1145/2934664

## Anexo: equivalencias con los códigos del laboratorio

Solo para trazabilidad con las notas internas de experimentación del equipo.

| Aquí | Código de laboratorio |
|---|---|
| Modelo 1: CNN propia (`cnn_propia`) | M00 |
| Modelo 2: ConvNeXt-Tiny preentrenada (`convnext_tiny`) | M10 |
| Modelo 3: EVA02 ajuste fino (`eva02_ajuste_fino`) | M34 |
| Modelo 4: ResNet-50 preentrenada en vacas (`resnet50_vacas`) | M42 |
| Modelo 5: clasificación por clases BCS (`clasificacion_bcs`), valor esperado / clase más probable | M60e / M60 |
| Salida redondeada a 0.25 | sufijo +R |

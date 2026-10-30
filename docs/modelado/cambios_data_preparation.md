Cambios a la preparación de los datos durante el modelado

## Resumen

**No hicimos ningún cambio a la preparación de los datos.** El modelado usa tal cual las salidas de 01_bcs_fotos.ipynb que están en data/preparado/: el índice indice_imagenes.csv, las etiquetas (bcs_entrenamiento), las vistas marcadas por el equipo y los 5 pliegues por vaca de la columna fold. No se movieron vacas de pliegue, no se cambiaron etiquetas, no se agregaron ni quitaron fotos y la vaca 2123 sigue excluida.

## Qué revisamos antes de modelar

Antes de entrenar revisamos que las salidas de la preparación fueran consistentes con lo que dice el documento de Data Preparation. Todo coincide:

| Revisión | Resultado |
| :---- | :---- |
| Fotos con usar_en_entrenamiento = si | 325 fotos de 66 vacas |
| Fotos por vista (para entrenar) | 214 posteriores, 58 laterales izquierdas y 53 laterales derechas |
| Rutas del índice que no existen en disco | 0 |
| Vacas con fotos en más de un pliegue | 0 |
| Vacas con más de un BCS de entrenamiento | 0 |
| Vaca 2123 en el índice | No aparece |
| Vacas sin ninguna foto lateral | 22 |
| Vacas sin foto posterior | 7 |
| Vacas por pliegue | 14, 13, 13, 13 y 13 |
| Rango del BCS de entrenamiento | 2.25 a 3.75 |

Estas revisiones también quedan como prueba automática en tests/test_modelado.py (test_pliegues_separados_por_vaca).

## Observaciones que no cambian los datos, pero sí afectan al modelado

* **Las fotos "laterales" son en realidad vistas traseras oblicuas** (de tres cuartos por detrás), no laterales puras. Esto no cambia las marcas de vista, que el equipo revisó completas, pero explica por qué un modelo que mezcla todas las vistas funciona: las tres vistas muestran la parte trasera de la vaca.
* **Los pliegues están parejos en BCS pero no en vistas** (el pliegue 0 tiene 2 laterales derechas y el 1 tiene 18), como ya decía el documento de Data Preparation. Por eso reportamos la desviación entre pliegues de todas las métricas.
* **Algunas fotos tienen otras vacas al fondo o a los lados.** No recortamos a la vaca (eso sería un cambio de preparación y requeriría un detector), lo dejamos como decisión abierta en docs/modelado/modelado_completo.md.

## Qué sí agregamos en la fase de modelado (sin tocar data/preparado/)

Para no cargar las fotos originales (hasta 4284 x 5712) en cada corrida, el modelado genera cachés en data/cache/, que es parte de data/ y no se sube al repositorio. Son derivadas y se pueden borrar y regenerar en cualquier momento:

* data/cache/fotos_512/: cada foto del índice reducida a 512 px de lado largo, enderezada según su EXIF (python -m src.modelado.datos --cache).
* data/cache/embeddings_<red>.npz: vectores de características de la red congelada, para los modelos de comparación con Ridge.
* data/cache/tronco_<red>_*.pt: salida del tronco congelado de EfficientNet para cada foto y aumento, que usa el ajuste fino.

Ninguna de estas cachés cambia qué fotos entran, sus etiquetas ni sus pliegues.

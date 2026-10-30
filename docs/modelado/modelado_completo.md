Modelado

## Resumen

El objetivo de minería de datos es predecir la condición corporal (BCS) de las vacas del CAETEC a partir de fotos, medido con el error absoluto medio (MAE) y con la exactitud con tolerancia (porcentaje de predicciones dentro de ±0.25 y ±0.5 de BCS). En esta fase entrenamos y comparamos modelos con los datos que dejó la preparación (01_bcs_fotos.ipynb, salidas en data/preparado/) y siempre con los mismos 5 pliegues separados por vaca.

**Resultados principales (validación cruzada de 5 pliegues por vaca, promedio ± desviación entre pliegues):**

* El modelo elegido es **EfficientNet-B0 preentrenada con ajuste fino de sus últimas 2 etapas**, entrenada con las tres vistas y promediando 3 semillas. A nivel vaca (promedio de las fotos de la vaca) tiene un **MAE de 0.246 ± 0.012**, con el 51.2 ± 14.7 % de las vacas dentro de ±0.25 y el 89.6 ± 8.2 % dentro de ±0.5. A nivel foto, el MAE es de 0.240 ± 0.015.
* El modelo base que predice la media del entrenamiento tiene un MAE a nivel vaca de **0.333 ± 0.022** (39.3 % dentro de ±0.25 y 72.7 % dentro de ±0.5). El modelo elegido es mejor en los 5 pliegues, por entre 0.065 y 0.127 de MAE.
* Contra los criterios de éxito de Business Understanding: el MAE (meta de 0.25 a 0.50) se cumple, el 90 % dentro de ±0.5 casi se cumple (89.6 %) y el 70 % dentro de ±0.25 **no se cumple** (51.2 %).
* Los embeddings congelados de EfficientNet con regresión Ridge (solo como comparación) quedan en medio: entre 0.252 y 0.280 de MAE a nivel vaca según la red y las vistas.
* La diferencia entre las variantes de EfficientNet con ajuste fino (B0 o B2, una vista o todas) es menor que la variación entre semillas (0.244 a 0.269 con la misma configuración), así que no hay un ganador claro entre ellas. Elegimos B0 con todas las vistas porque cubre a las 66 vacas, es la más barata en esta máquina y, al promediar 3 semillas, es la más estable entre pliegues.
* El modelo ordena bien a las vacas (correlación de 0.70 entre BCS real y predicho), pero **comprime las predicciones hacia la media**: las vacas de BCS 3.75 se predicen en 3.25 en promedio y las de 2.50 en 2.80. Es la principal limitación.

## Adaptaciones a CRISP-DM

* El diseño de prueba (4.2) ya venía de la preparación de los datos: los 5 pliegues por vaca de la columna fold. No lo cambiamos.
* Por decisión del equipo, el modelo principal es una EfficientNet preentrenada con ajuste fino. Los embeddings congelados con Ridge se corrieron solo para comparar y no son candidatos al modelo final.
* La máquina del equipo es un servidor compartido sin GPU (12 vCPU, 48 GB de RAM, Python 3.14 y PyTorch 2.15 para CPU). Por eso el ajuste fino es de las últimas etapas de la red y no de la red completa (ver 4.1.1 y los tiempos medidos).
* Todo el código está en src/modelado/, los resultados en results/ y los pesos del modelo final en modelado/artefactos/, que no se sube al repositorio.

# 4.1 Seleccionar la técnica de modelado

## 4.1.1 Técnica de modelado

El BCS es un número entre 1 y 5 en pasos de 0.25 (en nuestros datos va de 2.25 a 3.75), así que lo tratamos como un problema de **regresión**: la red predice un número continuo y medimos qué tan lejos queda del BCS de los evaluadores. No lo tratamos como clasificación porque hay clases con una sola vaca (2.25) y porque equivocarse por 0.25 no es lo mismo que equivocarse por 1.

Probamos tres familias de modelos, de la más simple a la más compleja:

| Modelo | Qué hace | Papel |
| :---- | :---- | :---- |
| Media | Predice siempre el BCS promedio de las fotos de entrenamiento del pliegue. | Modelo base: cualquier modelo útil tiene que ganarle. |
| Embeddings congelados + Ridge | Pasa cada foto por una EfficientNet preentrenada en ImageNet sin cambiarla y ajusta una regresión Ridge sobre el vector de 1280 (B0) o 1408 (B2) características. | Comparación. |
| **EfficientNet con ajuste fino** | Parte de la misma red preentrenada y reentrena sus últimas 2 etapas de bloques, la capa conv_head y una cabeza lineal nueva que predice el BCS. | Modelo principal. |

**Por qué EfficientNet y qué variante.** EfficientNet es una familia de redes convolucionales que logra buena exactitud con pocos parámetros y pocas operaciones, lo que importa en una máquina sin GPU. Probamos B0 (4.0 millones de parámetros) y B2 (7.7 millones), con pesos preentrenados en ImageNet de timm (efficientnet_b0.ra_in1k y efficientnet_b2.ra_in1k, descargados de Hugging Face sin credenciales). Las variantes más grandes (B3 en adelante) no las probamos porque B2 ya no mejoró a B0.

**Tiempos medidos en esta máquina** (python -m src.modelado.tiempos, results/tiempos_efficientnet.csv). Son milisegundos por foto con lotes de 16 y 8 hilos, mediana de 5 repeticiones. La máquina es compartida y tenía una carga promedio de 7.7 a 8.6 al medir, así que estos números tienen ruido.

| Red | Entrada (alto x ancho) | Inferencia | Paso de entrenamiento de la red completa | Tronco congelado | Paso de entrenamiento de la cola |
| :---- | :---- | ----: | ----: | ----: | ----: |
| EfficientNet-B0 | 320 x 240 | 68.4 | 184.1 | 76.5 | 17.5 |
| EfficientNet-B0 | 384 x 288 | 58.3 | 192.5 | 44.9 | 22.5 |
| EfficientNet-B2 | 320 x 240 | 51.1 | 161.4 | 37.6 | 30.7 |
| EfficientNet-B2 | 384 x 288 | 60.5 | 262.6 | 152.6 | 44.9 |

Tiempos reales de las corridas completas (de los registros en modelado/artefactos/logs/):

| Corrida | Tiempo |
| :---- | :---- |
| Caché del tronco de B0, 325 fotos x 10 versiones | 637 s (carga de la máquina de 12 a 16) |
| Caché del tronco de B2, 325 fotos x 10 versiones | 416 s (carga de cerca de 8) |
| Validación cruzada de B0 con todas las vistas, una semilla | 2,191 s con la máquina muy cargada; 1,087 s en promedio en las otras dos semillas |
| Validación cruzada de B2 con todas las vistas, una semilla | 1,606 s |
| Validación cruzada de B0 solo con vista posterior | 511 s |
| Modelo final (3 redes B0 con las 325 fotos, 11 épocas cada una) | 346 s |

Con estos tiempos decidimos:

* **Ajuste fino de las últimas etapas y no de la red completa.** Un paso de entrenamiento de la red completa cuesta de 160 a 260 ms por foto, y uno solo de la cola de 17 a 45 ms. Con unas 195 fotos de entrenamiento por pliegue, 25 épocas y 5 pliegues, la red completa necesitaría más de una hora por cada validación cruzada de B0 (más con B2), sin contar la validación interna. Así no podíamos probar variantes ni repetir semillas. Con la cola, cada validación cruzada tardó entre 8 y 37 minutos.
* **Tronco congelado en caché.** Como las primeras 5 etapas no se entrenan, su salida para cada foto no cambia entre épocas. Por eso generamos una sola vez 8 versiones aumentadas de cada foto más la foto limpia y la volteada, las pasamos por el tronco y guardamos el resultado (data/cache/tronco_*.pt, unos 315 MB para B0 y 337 MB para B2). Esta caché la comparten todos los pliegues y semillas. El tronco no ve etiquetas, así que no hay fuga de datos.
* **B0 sobre B2.** B2 tarda cerca del doble por paso de cola a 384 x 288 y no mejoró el MAE (0.246 ± 0.036 contra 0.244 ± 0.019 con la misma semilla), así que no vale el costo extra.
* **Entrada de 384 x 288.** Las fotos son verticales (3:4) y la vaca ocupa casi toda la altura, así que no recortamos a un cuadrado y reducimos la foto completa. 384 x 288 conserva más detalle de la cadera y la base de la cola que 320 x 240, y en B0 casi no cuesta más.

**Fusión de vistas.** Probamos dos formas de juntar las fotos de una vaca:

* Promediar predicciones: el modelo predice cada foto por separado (de cualquier vista) y el BCS de la vaca es el promedio de sus fotos. Es lo que usa el modelo final.
* Promediar embeddings: un vector por vaca con el promedio de los embeddings de sus fotos posteriores, el de sus fotos laterales y dos indicadores de qué vistas tiene, y una Ridge a nivel vaca. Con solo 52 o 53 vacas de entrenamiento por pliegue y unas 2,600 a 2,800 variables, funcionó peor (MAE de 0.317 y 0.321) que promediar predicciones de fotos, así que no lo llevamos al ajuste fino.

Una red que use todas las vistas a la vez no la probamos, porque 22 vacas no tienen ninguna foto lateral y 7 no tienen foto posterior.

## 4.1.2 Supuestos del modelado

* **Etiqueta.** Entrenamos con bcs_entrenamiento, que es el promedio de las evaluaciones de la vaca (ver Data Preparation). Todas las fotos de una vaca tienen el mismo BCS.
* **El BCS se ve en la parte trasera.** Las fotos "laterales" son en realidad vistas traseras oblicuas, así que una sola red puede aprender de las tres vistas. El giro horizontal convierte una lateral izquierda en derecha, y lo usamos como aumento porque la condición corporal no depende del lado.
* **Las vistas marcadas son correctas.** Las marcas de vistas.csv las revisó todo el equipo. El modelo final no necesita saber la vista para predecir.
* **Fotos independientes dentro de la vaca.** Promediar las fotos de una vaca supone que sus errores no están muy correlacionados. No es del todo cierto (son la misma vaca, el mismo día, con la misma luz), por eso el MAE a nivel vaca no baja tanto respecto al de foto.
* **Mismo dominio.** Todas las fotos son de una sola visita (14/10/2026) a un solo establo, con 3 teléfonos. Suponemos que fotos nuevas se tomarán de forma parecida.
* **Rango de BCS.** El modelo solo vio vacas entre 2.25 y 3.75. Fuera de ese rango no sabemos cómo se comporta.

# 4.2 Generar el diseño de prueba

## 4.2.1 Diseño de prueba

* **Validación cruzada de 5 pliegues por vaca**, con los pliegues de la columna fold que salieron de la preparación (13 o 14 vacas por pliegue). Todas las fotos de una vaca quedan en el mismo pliegue, así el modelo nunca se evalúa con una vaca que vio al entrenar.
* **Solo fotos con usar_en_entrenamiento = si**: 325 fotos de 66 vacas. La vaca 2123 sigue excluida.
* **Nada se ajusta con el pliegue de prueba.** Cada modelo elige sus hiperparámetros o su época de paro usando solo los otros 4 pliegues:
    * Ridge: búsqueda anidada. Para cada pliegue de prueba, alpha (13 valores de 0.1 a 100,000) y el peso de las fotos (cada foto pesa 1, o cada vaca pesa 1 en total) se eligen dejando fuera, uno por uno, los otros 4 pliegues, con el MAE a nivel vaca. Hay una prueba automática que lo verifica: si se borran las etiquetas del pliegue de prueba, las predicciones no cambian (tests/test_modelado.py).
    * EfficientNet: para el pliegue de prueba k, el pliegue (k + 1) mod 5 es la validación interna para el paro temprano y los otros 3 pliegues son de entrenamiento.
* **Métricas** a nivel foto (cada foto contra el BCS de su vaca) y a nivel vaca (promedio de las predicciones de sus fotos contra el BCS de la vaca): MAE, RMSE y porcentaje dentro de ±0.25 y ±0.5. Un error de exactamente 0.25 cuenta como dentro. Las calculamos por pliegue y reportamos el promedio ± la desviación estándar entre los 5 pliegues.
* **Comparación contra cada evaluación real.** Como pide Data Preparation, también medimos el MAE a nivel vaca contra cada una de las 79 evaluaciones reales de evaluaciones.csv, sin promediar (columna "MAE vaca vs evaluaciones").
* **Comparación justa entre vistas.** Los modelos de solo vista posterior no pueden predecir las 7 vacas sin foto posterior. Para compararlos con los de todas las vistas, también evaluamos los de todas las vistas solo con sus fotos posteriores (modelos *_eval_posterior, 59 vacas y 214 fotos).
* **Criterio para elegir el modelo final**, fijado antes de comparar: el menor MAE a nivel vaca en validación cruzada entre los modelos de EfficientNet que pueden predecir a las 66 vacas, y si la diferencia es menor que la variación entre semillas, el más barato y estable.

# 4.3 Construir el modelo

## 4.3.1 Configuración de parámetros

Los hiperparámetros del ajuste fino los fijamos antes de ver los resultados de prueba y no los ajustamos con ellos (src/modelado/entrenar.py, diccionario BASE):

| Parámetro | Valor | Razón |
| :---- | :---- | :---- |
| Red | EfficientNet-B0 (efficientnet_b0.ra_in1k) | Ver 4.1.1. |
| Partes que se entrenan | Últimas 2 de 7 etapas de bloques, conv_head y la cabeza (3.2 millones de parámetros) | El resto queda con los pesos de ImageNet. |
| BatchNorm | Estadísticas fijas (las preentrenadas) | Con lotes chicos y pocas vacas, recalcularlas mete ruido. |
| Entrada | 384 x 288, foto completa | Ver 4.1.1. |
| Aumentos | Recorte aleatorio del 70 al 100 % del área, giro horizontal, rotación de hasta 8 grados y cambios de brillo, contraste, saturación y tono; 8 versiones por foto | Aumentos moderados que no cambian la forma de la vaca. |
| Pérdida | Huber (smooth L1) con beta = 0.25 | Como L1 para errores grandes y estable cerca de cero. |
| Peso de cada foto | Cada vaca pesa 1 en total | Para que las vacas con 14 fotos no dominen a las de 1. |
| Optimizador | AdamW, tasa de 3e-4 en las etapas finales y 1e-3 en la cabeza, weight decay de 0.05 | Valores comunes para ajuste fino. |
| Calendario | Calentamiento lineal de 1 época y luego tasa constante | Así la mejor época del paro temprano se puede repetir en el modelo final. |
| Lote, dropout | 32 fotos, 0.3 antes de la cabeza | |
| Épocas | Máximo 40, paro temprano con paciencia de 10 según el MAE a nivel vaca de la validación interna | |
| Salida | La cabeza predice la diferencia contra la media del entrenamiento y la predicción se recorta a 1 a 5 | La red empieza prediciendo la media. |
| Predicción de una foto | Promedio de la foto y la foto volteada | |
| Semillas | 2026, 2027 y 2028 | Para medir la variación entre semillas y promediarlas. |

**Modelo final.** Se entrena con las 325 fotos de las 66 vacas, sin validación, por 11 épocas, que es la mediana de la mejor época del paro temprano en los 15 entrenamientos de la validación cruzada (3 semillas x 5 pliegues: 3, 3, 5, 10, 10, 10, 11, 11, 11, 17, 19, 23, 24, 26 y 34). Usamos la mediana porque con 13 vacas de validación la mejor época de un solo pliegue es muy ruidosa. Se entrena una red por semilla y la predicción es el promedio de las 3.

## 4.3.2 Modelos

| Archivo | Contenido |
| :---- | :---- |
| modelado/artefactos/efficientnet_b0_todas.json | Configuración del modelo final (hiperparámetros, épocas, media de entrenamiento y lista de redes). |
| modelado/artefactos/efficientnet_b0_todas_s2026.pt, _s2027.pt y _s2028.pt | Pesos de las 3 redes (16 MB cada una). |
| modelado/artefactos/logs/ | Registros de todas las corridas. |
| results/comparacion.csv y results/comparacion.md | Tabla comparativa de todos los modelos. |
| results/modelos/<modelo>/ | Por modelo: predicciones fuera de pliegue por foto y por vaca, métricas por pliegue y resumen con hiperparámetros. |
| results/semillas_efficientnet_b0_todas.csv | Métricas de cada semilla. |
| results/tiempos_efficientnet.csv | Tiempos medidos. |

La carpeta modelado/artefactos/ no se sube al repositorio porque los pesos pesan 48 MB. Para tenerlos hay que correr el entrenamiento final (ver "Cómo reproducir") o copiarlos de quien los tenga. **[PENDIENTE: subir los pesos al bucket de S3 del equipo junto al dataset]**

## 4.3.3 Descripción de los modelos

Todos los números son de validación cruzada de 5 pliegues por vaca (promedio ± desviación entre pliegues). La tabla completa, con las 11 columnas de métricas y la descripción de cada modelo, está en results/comparacion.md.

| Modelo | Vacas | MAE vaca | RMSE vaca | % vaca ±0.25 | % vaca ±0.5 | MAE vaca vs evaluaciones | MAE foto | % foto ±0.25 | % foto ±0.5 |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| **EfficientNet-B0, todas las vistas, 3 semillas (final)** | 66 | **0.246 ± 0.012** | 0.295 ± 0.018 | 51.2 ± 14.7 | 89.6 ± 8.2 | 0.243 ± 0.009 | 0.240 ± 0.015 | 57.8 ± 6.7 | 91.2 ± 2.7 |
| EfficientNet-B0, todas las vistas, semilla 2026 | 66 | 0.244 ± 0.019 | 0.295 ± 0.022 | 54.4 ± 8.4 | 89.6 ± 8.2 | 0.239 ± 0.024 | 0.238 ± 0.030 | 58.4 ± 9.0 | 90.5 ± 5.3 |
| EfficientNet-B0, todas las vistas, semilla 2027 | 66 | 0.269 ± 0.026 | 0.316 ± 0.021 | 49.7 ± 14.8 | 89.6 ± 8.2 | 0.263 ± 0.022 | 0.268 ± 0.032 | 49.7 ± 12.4 | 88.7 ± 4.8 |
| EfficientNet-B0, todas las vistas, semilla 2028 | 66 | 0.246 ± 0.025 | 0.299 ± 0.026 | 52.9 ± 17.1 | 89.3 ± 4.3 | 0.238 ± 0.028 | 0.243 ± 0.020 | 56.0 ± 12.4 | 90.0 ± 3.9 |
| EfficientNet-B2, todas las vistas | 66 | 0.246 ± 0.036 | 0.290 ± 0.042 | 59.0 ± 9.1 | 92.6 ± 8.8 | 0.251 ± 0.042 | 0.244 ± 0.046 | 59.2 ± 13.3 | 91.8 ± 7.1 |
| Ridge sobre embeddings de B2, todas las vistas | 66 | 0.272 ± 0.034 | 0.315 ± 0.045 | 48.4 ± 13.1 | 89.5 ± 6.7 | 0.273 ± 0.039 | 0.291 ± 0.037 | 46.7 ± 7.0 | 83.5 ± 7.6 |
| Ridge sobre embeddings de B0, todas las vistas | 66 | 0.280 ± 0.058 | 0.327 ± 0.063 | 51.4 ± 12.0 | 84.9 ± 7.3 | 0.276 ± 0.049 | 0.283 ± 0.059 | 49.0 ± 13.2 | 85.9 ± 9.4 |
| Ridge a nivel vaca sobre embeddings de B0 (fusión por embeddings) | 66 | 0.317 ± 0.037 | 0.374 ± 0.031 | 42.5 ± 7.4 | 78.8 ± 3.3 | 0.313 ± 0.036 | n/a | n/a | n/a |
| Ridge a nivel vaca sobre embeddings de B2 (fusión por embeddings) | 66 | 0.321 ± 0.031 | 0.373 ± 0.022 | 41.0 ± 9.1 | 77.3 ± 5.5 | 0.317 ± 0.039 | n/a | n/a | n/a |
| Media del entrenamiento (modelo base) | 66 | 0.333 ± 0.022 | 0.399 ± 0.027 | 39.3 ± 2.0 | 72.7 ± 3.9 | 0.325 ± 0.037 | 0.339 ± 0.053 | 38.7 ± 8.8 | 67.4 ± 5.6 |

Comparación en las 59 vacas con foto posterior, usando solo fotos posteriores:

| Modelo | MAE vaca | % vaca ±0.25 | % vaca ±0.5 | MAE foto |
| :---- | ----: | ----: | ----: | ----: |
| EfficientNet-B0, todas las vistas, 3 semillas (final), evaluado en posteriores | 0.226 ± 0.025 | 56.8 ± 14.7 | 91.6 ± 5.5 | 0.225 ± 0.020 |
| EfficientNet-B2, todas las vistas, evaluado en posteriores | 0.229 ± 0.022 | 61.2 ± 8.4 | 93.3 ± 6.7 | 0.224 ± 0.028 |
| EfficientNet-B0, todas las vistas, semilla 2026, evaluado en posteriores | 0.230 ± 0.030 | 59.0 ± 6.1 | 89.9 ± 3.1 | 0.230 ± 0.017 |
| EfficientNet-B0 entrenada solo con vista posterior | 0.246 ± 0.029 | 59.1 ± 7.5 | 91.6 ± 5.5 | 0.239 ± 0.019 |
| Ridge sobre embeddings de B2, solo vista posterior | 0.252 ± 0.039 | 53.8 ± 9.9 | 93.4 ± 10.2 | 0.254 ± 0.022 |
| Ridge sobre embeddings de B0, solo vista posterior | 0.266 ± 0.075 | 56.8 ± 20.4 | 90.4 ± 13.2 | 0.272 ± 0.062 |
| Media del entrenamiento, solo vista posterior | 0.332 ± 0.027 | 47.9 ± 7.6 | 78.5 ± 8.2 | 0.346 ± 0.050 |

Lo que vemos:

* **El ajuste fino le gana a los embeddings congelados**, y los dos le ganan a la media. Con las mismas vistas, B0 con ajuste fino baja el MAE a nivel vaca de 0.280 a 0.244 y 0.246 frente a Ridge sobre B0.
* **Entrenar con todas las vistas ayuda incluso para predecir fotos posteriores**: en las mismas 59 vacas y solo con fotos posteriores, el modelo de todas las vistas tiene 0.226 a 0.230 de MAE contra 0.246 del entrenado solo con posteriores. Las laterales aportan más ejemplos de la misma zona del cuerpo.
* **Las semillas importan.** Con exactamente la misma configuración, el MAE a nivel vaca va de 0.244 a 0.269 según la semilla. Promediar las 3 semillas da 0.246 y baja la desviación entre pliegues de 0.019 a 0.026 a solo 0.012. Por eso el modelo final es el promedio de 3 redes.
* **Fusionar por embeddings a nivel vaca funciona peor** que promediar las predicciones de cada foto (0.317 contra 0.272 a 0.280 con los mismos embeddings), probablemente porque a nivel vaca solo quedan unas 53 filas de entrenamiento.
* **Ridge eligió alphas muy distintos entre pliegues** (de 0.1 a 1,000 en los modelos por foto y hasta 100,000 en los de nivel vaca) y la desviación entre pliegues es alta (hasta 0.075), otra señal de que con 66 vacas los modelos simples sobre 1,280 variables son inestables. Con alpha de 0.1 o menos, Ridge ya da prácticamente la solución de norma mínima porque hay más variables que fotos: probamos bajar hasta 0.001 y las métricas salieron idénticas.

# 4.4 Evaluar el modelo

## 4.4.1 Evaluación del modelo

**Métricas del modelo final por pliegue** (results/modelos/efficientnet_b0_todas_ensamble/metricas_pliegue.csv):

| Pliegue | Vacas | Fotos | MAE vaca | RMSE vaca | % vaca ±0.25 | % vaca ±0.5 | MAE foto | % foto ±0.25 | % foto ±0.5 |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| 0 | 14 | 72 | 0.243 | 0.296 | 71.4 | 78.6 | 0.251 | 62.5 | 87.5 |
| 1 | 13 | 76 | 0.249 | 0.289 | 38.5 | 92.3 | 0.231 | 61.8 | 92.1 |
| 2 | 13 | 60 | 0.266 | 0.324 | 38.5 | 84.6 | 0.258 | 46.7 | 90.0 |
| 3 | 13 | 57 | 0.238 | 0.289 | 46.2 | 92.3 | 0.221 | 56.1 | 94.7 |
| 4 | 13 | 60 | 0.237 | 0.274 | 61.5 | 100.0 | 0.237 | 61.7 | 91.7 |
| **Promedio ± desviación** | | | **0.246 ± 0.012** | 0.295 ± 0.018 | 51.2 ± 14.7 | 89.6 ± 8.2 | 0.240 ± 0.015 | 57.8 ± 6.7 | 91.2 ± 2.7 |

El MAE es muy parecido en los 5 pliegues (0.237 a 0.266), pero el porcentaje de vacas dentro de ±0.25 varía mucho (38.5 a 71.4 %) porque con 13 vacas por pliegue una sola vaca mueve 7.7 puntos.

**Error por valor de BCS** (results/modelos/efficientnet_b0_todas_ensamble/errores_por_bcs.csv):

| BCS real | Vacas | BCS predicho promedio | Error medio | MAE |
| :---- | ----: | ----: | ----: | ----: |
| 2.250 | 1 | 2.78 | +0.53 | 0.53 |
| 2.500 | 12 | 2.80 | +0.30 | 0.30 |
| 2.625 | 1 | 3.01 | +0.38 | 0.38 |
| 2.750 | 12 | 2.93 | +0.18 | 0.18 |
| 3.000 | 12 | 3.02 | +0.02 | 0.13 |
| 3.125 | 4 | 3.09 | -0.03 | 0.08 |
| 3.250 | 9 | 3.06 | -0.19 | 0.23 |
| 3.375 | 1 | 3.32 | -0.05 | 0.05 |
| 3.500 | 8 | 3.19 | -0.31 | 0.33 |
| 3.750 | 6 | 3.25 | -0.50 | 0.50 |

El modelo **sí distingue** vacas flacas de vacas gordas (correlación de Pearson de 0.70 a nivel vaca, contra 0.01 de la media), pero **comprime sus predicciones hacia el centro**: la desviación estándar de los BCS predichos es 0.20 y la de los reales 0.40, y las predicciones van de 2.68 a 3.61. Por eso acierta mucho en las vacas de 2.75 a 3.25 y falla por cerca de 0.3 a 0.5 en los extremos (2.50, 3.50 y 3.75). Para el negocio, esos extremos son justo las vacas que más importa detectar.

**Contra los criterios de éxito de minería de datos de Business Understanding.** El modelo baja el MAE a nivel vaca de 0.333 (media) a 0.246, un 26 % menos, y le gana a la media en los 5 pliegues.

| Criterio | Meta | Modelo final (a nivel vaca) | ¿Se cumple? |
| :---- | :---- | :---- | :---- |
| CMD-1.1: MAE contra los expertos | Entre 0.25 y 0.50 | 0.246 ± 0.012 contra el promedio de evaluadores, 0.243 ± 0.009 contra cada evaluación real | Sí, queda por debajo de 0.25 |
| CMD-1.2: % de vacas dentro de ±0.25 | 70 % | 51.2 ± 14.7 % | No |
| CMD-1.2: % de vacas dentro de ±0.5 | 90 % | 89.6 ± 8.2 % | Casi (falta 0.4 puntos, menos que una vaca por pliegue) |

El criterio de ±0.25 es el que no se cumple, y la causa principal es la compresión hacia la media en los extremos. El objetivo también mencionaba datos de profundidad LiDAR. No los usamos porque la preparación solo registró qué fotos los traían y no guardó los mapas.

**Funciona de verdad sobre fotos nuevas.** El script de inferencia (python -m src.modelado.inferir --imagen ruta) carga las 3 redes y predice fotos sin pasar por las cachés. La salida real está en docs/modelado/resumen_notebook.md.

## 4.4.2 Parámetros revisados

Durante el modelado solo revisamos estos puntos, y todos sin ver el pliegue de prueba:

* El grid de alpha de Ridge: probamos ampliarlo hasta 0.001 y no cambió ninguna métrica (ver 4.3.3), así que lo dejamos de 0.1 a 100,000.
* Las épocas del modelo final: pasamos de usar la mediana de una semilla a la de las 3 semillas, porque las mejores épocas variaron de 3 a 34.
* El modelo final pasó de una red a 3 redes promediadas, por la variación entre semillas.

Los hiperparámetros del ajuste fino (tasas, aumentos, pérdida, etapas que se entrenan) no los movimos. Ajustarlos con más cuidado (por ejemplo, con búsqueda anidada) queda como trabajo futuro: con estos tiempos de cómputo, cada combinación cuesta de 10 a 30 minutos.

# Limitaciones

* **Pocos datos.** 66 vacas, 13 o 14 por pliegue. Una vaca cambia el % dentro de ±0.25 de un pliegue en 7.7 puntos, y las desviaciones entre pliegues son grandes. Hay sesgo de selección leve, porque elegimos entre unas pocas variantes con la misma validación cruzada; por eso reportamos todas.
* **Compresión hacia la media.** El modelo subestima a las vacas gordas y sobreestima a las flacas (ver 4.4.1). Hay muy pocas vacas en los extremos (una de 2.25, seis de 3.75).
* **Variación entre semillas** del mismo tamaño que las diferencias entre variantes. El ensamble de 3 semillas la reduce, pero no la elimina.
* **Ruido de la etiqueta.** Las 13 vacas con dos evaluaciones difieren en promedio 0.115 entre evaluadores (hasta 0.25), así que parte del error medido es desacuerdo entre expertos y no error del modelo.
* **Otras vacas en la foto.** Algunas fotos tienen otras vacas al fondo o a los lados, y el modelo ve la foto completa.
* **Una sola visita y un solo establo.** No sabemos cómo se comporta con otra luz, otra época del año u otros teléfonos.
* **Ajuste fino parcial.** Por el cómputo disponible, las primeras 5 etapas de la red quedan con los pesos de ImageNet. Una GPU permitiría ajustar la red completa y probar más hiperparámetros.
* **Diferencia mínima entre entrenamiento e inferencia.** En el entrenamiento las fotos pasan por la caché (JPG de 512 px), y en la inferencia se reducen directamente desde la foto original. La diferencia es una compresión JPG extra en la caché. En las 9 fotos de la vaca 1221, la predicción por la caché y por la foto original difirieron como máximo en 0.012 de BCS (ver resumen_notebook.md).

# Decisiones abiertas

* **Criterio de ±0.25**: el modelo no llega al 70 % de vacas dentro de ±0.25 que fijamos en Business Understanding. En la fase de Evaluación hay que decidir si se ajusta la meta, si se buscan más datos o si se prueba otra técnica.
* **Corregir la compresión hacia la media**, por ejemplo con una recalibración lineal ajustada en la validación interna, aceptando que el MAE promedio puede subir un poco a cambio de detectar mejor los extremos.
* **Recortar a la vaca principal** con un detector antes de predecir. Sería un cambio a la preparación de los datos y habría que documentarlo en docs/modelado/cambios_data_preparation.md.
* **Más datos en los extremos** (BCS de 2.25 o menos y de 3.75 o más) en una próxima visita.
* **Ajuste fino de la red completa o de más etapas** si conseguimos una GPU.
* **Leer el índice con PySpark.** El pipeline del proyecto usa PySpark. El código de modelado lee indice_imagenes.csv con pandas, pero como el índice es un CSV con 333 filas, se puede leer igual con spark.read.csv(...), filtrar usar_en_entrenamiento = si y pasarlo con toPandas() a las mismas funciones. No lo hicimos obligatorio porque esta máquina no tiene Spark y con este volumen pandas basta.
* **Dónde guardar los pesos**: subirlos al bucket de S3 del equipo.

# Cómo reproducir

Desde la raíz del repositorio, con el dataset en data/preparado/dataset_bcs/:

```
uv venv .venv --python 3.14
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

.venv/bin/python -m src.modelado.datos --cache                      # fotos reducidas a 512 px (segundos)
.venv/bin/python -m src.modelado.embeddings                         # embeddings congelados de B0 y B2 (unos 10 min)
.venv/bin/python -m src.modelado.baselines                          # media y Ridge con búsqueda anidada (unos 3 min)
.venv/bin/python -m src.modelado.entrenar --variante b0_todas --cv --semillas 2026 2027 2028
.venv/bin/python -m src.modelado.entrenar --variante b0_posterior --cv
.venv/bin/python -m src.modelado.entrenar --variante b2_todas --cv
.venv/bin/python -m src.modelado.resultados --semillas efficientnet_b0_todas
.venv/bin/python -m src.modelado.resultados --eval-posterior efficientnet_b0_todas efficientnet_b2_todas efficientnet_b0_todas_ensamble --errores-por-bcs efficientnet_b0_todas_ensamble
.venv/bin/python -m src.modelado.entrenar --variante b0_todas --final --semillas 2026 2027 2028
.venv/bin/python -m src.modelado.tiempos                            # tiempos por foto de B0 y B2
.venv/bin/python -m pytest tests -q
```

Para predecir fotos nuevas:

```
.venv/bin/python -m src.modelado.inferir --imagen foto1.jpg foto2.jpg --misma-vaca
```

Notas:

* Las semillas están fijas (2026, 2027 y 2028). Volvimos a correr los modelos base y dieron exactamente las mismas métricas. El ajuste fino no lo volvimos a correr completo, y en CPU con varios hilos puede haber diferencias mínimas por el orden de las operaciones.
* La variable BCS_HILOS cambia el número de hilos de torch (8 por omisión, porque la máquina es compartida). La variable BCS_DATASET permite apuntar a otra carpeta dataset_bcs/.
* Las corridas largas conviene correrlas en segundo plano con nohup y un archivo de registro, como hicimos (modelado/artefactos/logs/).

# Cómo obtuvimos las cifras

Todas las cifras de este documento salen de correr los comandos de arriba en el servidor del equipo el 30/10/2026, y quedan guardadas en results/ (CSV y JSON por modelo) y en modelado/artefactos/logs/. La tabla de results/comparacion.md se genera automáticamente con python -m src.modelado.resultados. El notebook docs/modelado/02_resultados_modelado.ipynb solo lee esos CSV y muestra la tabla, las métricas por pliegue y la gráfica de BCS real contra predicho.

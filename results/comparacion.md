# Comparación de modelos (validación cruzada de 5 pliegues por vaca)

Promedio ± desviación estándar entre los 5 pliegues. Ordenado por MAE a nivel vaca.
A nivel vaca se promedian las predicciones de todas las fotos de la vaca.

| Modelo | Vacas | Fotos | MAE vaca | RMSE vaca | % vaca ±0.25 | % vaca ±0.5 | MAE vaca vs evaluaciones | MAE foto | RMSE foto | % foto ±0.25 | % foto ±0.5 |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| efficientnet_b0_todas_ensamble_eval_posterior | 59 | 214 | 0.226 ± 0.025 | 0.280 ± 0.030 | 56.8 ± 14.7 | 91.6 ± 5.5 | 0.226 ± 0.023 | 0.225 ± 0.020 | 0.281 ± 0.018 | 59.7 ± 8.1 | 92.1 ± 3.9 |
| efficientnet_b2_todas_eval_posterior | 59 | 214 | 0.229 ± 0.022 | 0.275 ± 0.026 | 61.2 ± 8.4 | 93.3 ± 6.7 | 0.233 ± 0.027 | 0.224 ± 0.028 | 0.271 ± 0.032 | 63.3 ± 11.1 | 94.9 ± 4.3 |
| efficientnet_b0_todas_eval_posterior | 59 | 214 | 0.230 ± 0.030 | 0.285 ± 0.033 | 59.0 ± 6.1 | 89.9 ± 3.1 | 0.227 ± 0.033 | 0.230 ± 0.017 | 0.285 ± 0.017 | 60.4 ± 6.9 | 91.6 ± 4.6 |
| efficientnet_b0_todas | 66 | 325 | 0.244 ± 0.019 | 0.295 ± 0.022 | 54.4 ± 8.4 | 89.6 ± 8.2 | 0.239 ± 0.024 | 0.238 ± 0.030 | 0.294 ± 0.030 | 58.4 ± 9.0 | 90.5 ± 5.3 |
| efficientnet_b0_posterior | 59 | 214 | 0.246 ± 0.029 | 0.295 ± 0.038 | 59.1 ± 7.5 | 91.6 ± 5.5 | 0.238 ± 0.026 | 0.239 ± 0.019 | 0.284 ± 0.014 | 56.7 ± 9.2 | 94.0 ± 2.3 |
| efficientnet_b0_todas_s2028 | 66 | 325 | 0.246 ± 0.025 | 0.299 ± 0.026 | 52.9 ± 17.1 | 89.3 ± 4.3 | 0.238 ± 0.028 | 0.243 ± 0.020 | 0.299 ± 0.021 | 56.0 ± 12.4 | 90.0 ± 3.9 |
| efficientnet_b2_todas | 66 | 325 | 0.246 ± 0.036 | 0.290 ± 0.042 | 59.0 ± 9.1 | 92.6 ± 8.8 | 0.251 ± 0.042 | 0.244 ± 0.046 | 0.293 ± 0.051 | 59.2 ± 13.3 | 91.8 ± 7.1 |
| efficientnet_b0_todas_ensamble | 66 | 325 | 0.246 ± 0.012 | 0.295 ± 0.018 | 51.2 ± 14.7 | 89.6 ± 8.2 | 0.243 ± 0.009 | 0.240 ± 0.015 | 0.294 ± 0.016 | 57.8 ± 6.7 | 91.2 ± 2.7 |
| ridge_foto_efficientnet_b2_posterior | 59 | 214 | 0.252 ± 0.039 | 0.299 ± 0.055 | 53.8 ± 9.9 | 93.4 ± 10.2 | 0.250 ± 0.044 | 0.254 ± 0.022 | 0.304 ± 0.045 | 54.3 ± 5.4 | 91.9 ± 8.0 |
| ridge_foto_efficientnet_b0_posterior | 59 | 214 | 0.266 ± 0.075 | 0.313 ± 0.083 | 56.8 ± 20.4 | 90.4 ± 13.2 | 0.264 ± 0.078 | 0.272 ± 0.062 | 0.325 ± 0.067 | 49.5 ± 12.4 | 85.2 ± 11.0 |
| efficientnet_b0_todas_s2027 | 66 | 325 | 0.269 ± 0.026 | 0.316 ± 0.021 | 49.7 ± 14.8 | 89.6 ± 8.2 | 0.263 ± 0.022 | 0.268 ± 0.032 | 0.320 ± 0.026 | 49.7 ± 12.4 | 88.7 ± 4.8 |
| ridge_foto_efficientnet_b2_todas | 66 | 325 | 0.272 ± 0.034 | 0.315 ± 0.045 | 48.4 ± 13.1 | 89.5 ± 6.7 | 0.273 ± 0.039 | 0.291 ± 0.037 | 0.350 ± 0.052 | 46.7 ± 7.0 | 83.5 ± 7.6 |
| ridge_foto_efficientnet_b0_todas | 66 | 325 | 0.280 ± 0.058 | 0.327 ± 0.063 | 51.4 ± 12.0 | 84.9 ± 7.3 | 0.276 ± 0.049 | 0.283 ± 0.059 | 0.341 ± 0.066 | 49.0 ± 13.2 | 85.9 ± 9.4 |
| ridge_vaca_efficientnet_b0 | 66 | n/a | 0.317 ± 0.037 | 0.374 ± 0.031 | 42.5 ± 7.4 | 78.8 ± 3.3 | 0.313 ± 0.036 | n/a | n/a | n/a | n/a |
| ridge_vaca_efficientnet_b2 | 66 | n/a | 0.321 ± 0.031 | 0.373 ± 0.022 | 41.0 ± 9.1 | 77.3 ± 5.5 | 0.317 ± 0.039 | n/a | n/a | n/a | n/a |
| media_posterior | 59 | 214 | 0.332 ± 0.027 | 0.404 ± 0.031 | 47.9 ± 7.6 | 78.5 ± 8.2 | 0.322 ± 0.047 | 0.346 ± 0.050 | 0.406 ± 0.055 | 43.5 ± 11.0 | 82.7 ± 11.0 |
| media | 66 | 325 | 0.333 ± 0.022 | 0.399 ± 0.027 | 39.3 ± 2.0 | 72.7 ± 3.9 | 0.325 ± 0.037 | 0.339 ± 0.053 | 0.403 ± 0.054 | 38.7 ± 8.8 | 67.4 ± 5.6 |

Descripción de cada modelo:

* **efficientnet_b0_todas_ensamble_eval_posterior**: Promedio de 3 semillas de: Ajuste fino de efficientnet_b0.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos. Evaluado solo con las fotos posteriores (mismas 59 vacas que los modelos de vista posterior).
* **efficientnet_b2_todas_eval_posterior**: Ajuste fino de efficientnet_b2.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos. Evaluado solo con las fotos posteriores (mismas 59 vacas que los modelos de vista posterior).
* **efficientnet_b0_todas_eval_posterior**: Ajuste fino de efficientnet_b0.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos. Evaluado solo con las fotos posteriores (mismas 59 vacas que los modelos de vista posterior).
* **efficientnet_b0_todas**: Ajuste fino de efficientnet_b0.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos.
* **efficientnet_b0_posterior**: Ajuste fino de efficientnet_b0.ra_in1k (últimas 2 etapas + cabeza), vistas: posterior, entrada 384x288; vaca = promedio de sus fotos.
* **efficientnet_b0_todas_s2028**: Ajuste fino de efficientnet_b0.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos.
* **efficientnet_b2_todas**: Ajuste fino de efficientnet_b2.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos.
* **efficientnet_b0_todas_ensamble**: Promedio de 3 semillas de: Ajuste fino de efficientnet_b0.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos.
* **ridge_foto_efficientnet_b2_posterior**: Embeddings congelados de efficientnet_b2.ra_in1k + Ridge por foto, solo vista posterior; vaca = promedio de sus fotos posteriores.
* **ridge_foto_efficientnet_b0_posterior**: Embeddings congelados de efficientnet_b0.ra_in1k + Ridge por foto, solo vista posterior; vaca = promedio de sus fotos posteriores.
* **efficientnet_b0_todas_s2027**: Ajuste fino de efficientnet_b0.ra_in1k (últimas 2 etapas + cabeza), vistas: todas, entrada 384x288; vaca = promedio de sus fotos.
* **ridge_foto_efficientnet_b2_todas**: Embeddings congelados de efficientnet_b2.ra_in1k + Ridge por foto, todas las vistas (con la vista como variable); vaca = promedio de sus fotos.
* **ridge_foto_efficientnet_b0_todas**: Embeddings congelados de efficientnet_b0.ra_in1k + Ridge por foto, todas las vistas (con la vista como variable); vaca = promedio de sus fotos.
* **ridge_vaca_efficientnet_b0**: Embeddings congelados de efficientnet_b0.ra_in1k + Ridge a nivel vaca sobre el promedio de embeddings posteriores y laterales (fusión por embeddings).
* **ridge_vaca_efficientnet_b2**: Embeddings congelados de efficientnet_b2.ra_in1k + Ridge a nivel vaca sobre el promedio de embeddings posteriores y laterales (fusión por embeddings).
* **media_posterior**: Igual que media, evaluado solo con fotos posteriores.
* **media**: Predice la media del BCS de las fotos de entrenamiento del pliegue.

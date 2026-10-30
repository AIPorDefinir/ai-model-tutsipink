## Modelado: resumen de resultados

Entrenamos y comparamos modelos para predecir el BCS de cada vaca a partir de sus fotos, siempre con la validación cruzada de 5 pliegues separados por vaca que salió de la preparación de los datos (325 fotos de 66 vacas). A nivel vaca se promedian las predicciones de todas sus fotos. Todos los números son el promedio ± la desviación estándar entre los 5 pliegues y salen de results/comparacion.csv.

| Modelo | Vacas | MAE vaca | RMSE vaca | % vaca ±0.25 | % vaca ±0.5 | MAE foto | % foto ±0.25 | % foto ±0.5 |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| **EfficientNet-B0 con ajuste fino, todas las vistas, promedio de 3 semillas (final)** | 66 | **0.246 ± 0.012** | 0.295 ± 0.018 | 51.2 ± 14.7 | 89.6 ± 8.2 | 0.240 ± 0.015 | 57.8 ± 6.7 | 91.2 ± 2.7 |
| EfficientNet-B0 con ajuste fino, todas las vistas, una semilla (2026 / 2027 / 2028) | 66 | 0.244 / 0.269 / 0.246 | 0.295 / 0.316 / 0.299 | 54.4 / 49.7 / 52.9 | 89.6 / 89.6 / 89.3 | 0.238 / 0.268 / 0.243 | 58.4 / 49.7 / 56.0 | 90.5 / 88.7 / 90.0 |
| EfficientNet-B2 con ajuste fino, todas las vistas | 66 | 0.246 ± 0.036 | 0.290 ± 0.042 | 59.0 ± 9.1 | 92.6 ± 8.8 | 0.244 ± 0.046 | 59.2 ± 13.3 | 91.8 ± 7.1 |
| EfficientNet-B0 con ajuste fino, solo vista posterior | 59 | 0.246 ± 0.029 | 0.295 ± 0.038 | 59.1 ± 7.5 | 91.6 ± 5.5 | 0.239 ± 0.019 | 56.7 ± 9.2 | 94.0 ± 2.3 |
| Embeddings congelados de B2 + Ridge, solo vista posterior | 59 | 0.252 ± 0.039 | 0.299 ± 0.055 | 53.8 ± 9.9 | 93.4 ± 10.2 | 0.254 ± 0.022 | 54.3 ± 5.4 | 91.9 ± 8.0 |
| Embeddings congelados de B2 + Ridge, todas las vistas | 66 | 0.272 ± 0.034 | 0.315 ± 0.045 | 48.4 ± 13.1 | 89.5 ± 6.7 | 0.291 ± 0.037 | 46.7 ± 7.0 | 83.5 ± 7.6 |
| Embeddings congelados de B0 + Ridge, todas las vistas | 66 | 0.280 ± 0.058 | 0.327 ± 0.063 | 51.4 ± 12.0 | 84.9 ± 7.3 | 0.283 ± 0.059 | 49.0 ± 13.2 | 85.9 ± 9.4 |
| Embeddings de B0 promediados por vaca + Ridge (fusión por embeddings) | 66 | 0.317 ± 0.037 | 0.374 ± 0.031 | 42.5 ± 7.4 | 78.8 ± 3.3 | n/a | n/a | n/a |
| Media del entrenamiento (modelo base) | 66 | 0.333 ± 0.022 | 0.399 ± 0.027 | 39.3 ± 2.0 | 72.7 ± 3.9 | 0.339 ± 0.053 | 38.7 ± 8.8 | 67.4 ± 5.6 |

**Qué modelo elegimos y por qué.** El modelo final es una EfficientNet-B0 preentrenada en ImageNet a la que le reentrenamos las últimas 2 etapas y una cabeza de regresión, con las fotos de las tres vistas a 384 x 288 px, pérdida Huber y paro temprano con un pliegue interno de validación (nunca el de prueba). Le gana a la media en los 5 pliegues (MAE a nivel vaca de 0.246 contra 0.333, un 26 % menos) y a los embeddings congelados con Ridge. B2 y el modelo de solo vista posterior quedaron igual de bien, pero la diferencia entre ellos es menor que la que hay entre semillas de la misma configuración (0.244 a 0.269). Por eso el modelo final promedia 3 semillas, que deja la desviación entre pliegues en 0.012, y usamos B0 porque es la más barata en el servidor sin GPU y cubre a las 66 vacas. Entrenar con todas las vistas también ayudó en las fotos posteriores: en las mismas 59 vacas, el modelo de todas las vistas tiene 0.226 de MAE contra 0.246 del entrenado solo con posteriores.

**Contra los criterios de éxito.** El MAE cumple la meta de 0.25 a 0.50. El 89.6 % de las vacas queda dentro de ±0.5 (meta del 90 %), pero solo el 51.2 % queda dentro de ±0.25 (meta del 70 %). La causa principal es que el modelo comprime sus predicciones hacia la media: ordena bien a las vacas (correlación de 0.70), pero las de BCS 3.75 las predice en 3.25 en promedio y las de 2.50 en 2.80.

**Inferencia sobre fotos reales.** Salida real del script de inferencia con el modelo final (3 redes), sobre fotos de la vaca 1221 (BCS 2.50 según los dos evaluadores). Esta vaca sí está en el entrenamiento del modelo final, así que la prueba solo muestra que el script funciona de punta a punta sobre las fotos originales y no mide su exactitud. Su predicción honesta, fuera de pliegue en la validación cruzada, fue de 2.79 a nivel vaca.

```
$ python -m src.modelado.inferir --imagen data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0530.jpg --vista posterior
data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0530.jpg	BCS estimado: 2.45

$ python -m src.modelado.inferir --imagen data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0530.jpg data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0531.jpg data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0533.jpg data/preparado/dataset_bcs/imagenes/lateral_izq/1221/IMG_0532.jpg --misma-vaca
data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0530.jpg	BCS estimado: 2.45
data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0531.jpg	BCS estimado: 2.52
data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0533.jpg	BCS estimado: 2.43
data/preparado/dataset_bcs/imagenes/lateral_izq/1221/IMG_0532.jpg	BCS estimado: 2.42
Promedio de la vaca (4 fotos)	BCS estimado: 2.45

$ python -m src.modelado.inferir --imagen data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0530.jpg --json
{
  "modelo": "efficientnet_b0_todas",
  "redes": 3,
  "vista": null,
  "fotos": [
    {
      "imagen": "data/preparado/dataset_bcs/imagenes/posterior/1221/IMG_0530.jpg",
      "bcs": 2.45
    }
  ]
}
```

También revisamos que la inferencia desde la foto original dé lo mismo que el camino de entrenamiento (que usa la caché de fotos reducidas y del tronco): en las 9 fotos de la vaca 1221 la diferencia máxima fue de 0.012 de BCS.

El detalle completo (técnica, diseño de prueba, hiperparámetros, tiempos medidos, limitaciones y decisiones abiertas) está en docs/modelado/modelado_completo.md.

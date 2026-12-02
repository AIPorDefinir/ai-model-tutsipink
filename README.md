# Reto de la concentración "Inteligencia artificial avanzada para la ciencia de datos"

Proyecto del reto con el CAETEC: estimar la condición corporal (BCS) de las vacas a partir de fotos. El proyecto usa la metodología CRISP-DM, y en este repositorio también están los módulos de Big Data y de Privacidad y seguridad de datos.

<img src="docs/img/crisp-dm.png" alt="Diagrama del proceso CRISP-DM" width="400">

<sub>Diagrama: Kenneth Jensen, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), vía [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:CRISP-DM_Process_Diagram.png).</sub>

Plan del proyecto: [PVG](https://aipordefinir.github.io/ai-model-tutsipink/), con corte al 2 de diciembre de 2026 y 67 tareas.

La aplicación web del proyecto, CowVision, está en producción en [cowvision.bixku.online](https://cowvision.bixku.online). Ver [Resultados y entrega del proyecto](#resultados-y-entrega-del-proyecto).

## Contenido

- [Estructura del repositorio](#estructura-del-repositorio)
- [CRISP-DM](#crisp-dm)
- [Correcciones por retroalimentación](#correcciones-por-retroalimentación)
- [Resultados y entrega del proyecto](#resultados-y-entrega-del-proyecto)
- [Módulo de Big Data](#módulo-de-big-data)
- [Módulo de Privacidad y seguridad de datos](#módulo-de-privacidad-y-seguridad-de-datos)
- [Contributors](#contributors)

## Estructura del repositorio

Las fuentes (código, notebooks y LaTeX) están en `src/` y los documentos que se entregan, en `reports/`. En `src/reports/` hay una subcarpeta por fase de CRISP-DM o por módulo, y en `reports/` una por iteración de CRISP-DM o por módulo.

```
├── README.md
├── LICENSE
├── requirements.txt                   paquetes del modelado
├── config/
│   └── bigdata/                       paquetes y script para exportar la configuración de AWS del módulo de Big Data
├── docs/                              PVG e imágenes del README
├── models/                            pesos del Modelo 5 (modelo5_bcs.keras)
├── reports/                           documentos que se entregan (PDF), una carpeta por iteración
│   ├── 01-business-understanding/ … 10-evaluation/
│   ├── 11-deployment/                 Reporte Final Green Frontier
│   ├── bigdata/                       reporte de Big Data, resultados de los notebooks y muestra ficticia
│   └── privacidad-datos/              reportes individuales de privacidad
└── src/                               fuentes
    ├── modeling/                      código del modelado
    ├── nlp/                           notebooks de embeddings y transformers
    ├── bigdata/
    │   ├── pyspark/                   integración con pandas y con PySpark, y medición
    │   ├── herramientas/              página para marcar la vista de cada foto
    │   └── visualizacion/             notebooks individuales y tablero del módulo de Big Data
    ├── notebooks/
    │   ├── 02-data-understanding/     notebook vigente y versión anterior en legacy/
    │   ├── 03-data-preparation/       notebook vigente y versión anterior en legacy/
    │   └── bigdata/                   comprensión, preparación, validación cruzada y medición (Colab)
    └── reports/                       fuentes en LaTeX de los reportes
        ├── 01-business-understanding/ … 05-evaluation/
        ├── 06-deployment/             Reporte Final Green Frontier
        ├── bigdata/
        └── privacidad-datos/
```

## CRISP-DM

| Fase | Document | Fecha |
| --- | --- | --- |
| 1. Business Understanding 1 | [Iteración 1](reports/01-business-understanding/) | 7 de octubre |
| 2. Data Understanding 1 | [Iteración 1](reports/02-data-understanding/data-understanding.pdf) | 2 de noviembre |
| 3. Business Understanding 2 | [Iteración 2](reports/03-business-understanding/business-understanding.pdf) | 12 de noviembre |
| 4. Data Understanding 2 | [Iteración 2](reports/04-data-understanding/data-understanding.pdf) | 15 de noviembre |
| 5. Data Preparation 1 | [Iteración 1](reports/05-data-preparation/data-preparation.pdf) | 15 de noviembre |
| 6. Modeling 1 | [Iteración 1](reports/06-modeling/modeling.pdf) | 15 de noviembre |
| 7. Evaluation 1 | [Iteración 1](reports/07-evaluation/evaluation.pdf) | 20 de noviembre |
| 9. Modeling 2 | [Iteración 2](reports/09-modeling/modeling.pdf) | 30 de noviembre |
| 10. Evaluation 2 | [Iteración 2](reports/10-evaluation/evaluation.pdf) | 30 de noviembre |
| 11. Deployment 1 | [Reporte Final Green Frontier](reports/11-deployment/reporte-final-green-frontier.pdf) | 2 de diciembre |


Fuentes: LaTeX en [src/reports/](src/reports/), notebooks en [src/notebooks/](src/notebooks/) y código del modelado en [src/modeling/](src/modeling/).

## Correcciones por retroalimentación

Cada corrección que salió de la retroalimentación se trabaja en un issue, y las de las fases de CRISP-DM también se reflejan en el [PVG](https://aipordefinir.github.io/ai-model-tutsipink/). Cuando una fase ya no se está iterando, la corrección se hace sobre su última versión en lugar de crear una nueva.

| Fase | Corrección | Issues | Estado |
|---|---|---|---|
| 1. Business Understanding | Alcance, objetivos y criterios de éxito 1 a 1, matriz de riesgos, plan del proyecto, índice de documentos, adaptaciones a CRISP-DM y ortografía | [#26](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/26), [#27](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/27), [#28](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/28), [#29](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/29), [#30](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/30), [#31](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/31), [#32](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/32) | Atendida |
|  | Alcance reducido, objetivos de negocio y criterios de éxito modificados, e integración de los entregables | [#51](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/51), [#52](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/52), [#53](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/53), [#54](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/54) | Atendida |
| 2. Data Understanding | Escala de calificación del BCS en la versión 2 | [#73](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/73) | Atendida |
|  | Distribuciones de la base de datos y figuras autoexplicativas | [#81](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/81), [#82](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/82) | Atendida |
| 4. Modeling | Clasificación contra regresión, ajustes del Modelo 5, estructura del reporte y figuras autoexplicativas | [#83](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/83), [#84](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/84), [#85](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/85), [#86](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/86) | Atendida |
| 5. Evaluation | Métricas nuevas y criterio principal, petición de más métricas del socio, figuras y qué falta para mejorar el modelo | [#87](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/87), [#88](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/88), [#89](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/89), [#90](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/90), [#91](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/91), [#92](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/92), [#93](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/93) | Atendida |
| 6. Deployment | Despliegue en el celular contra la nube | [#94](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/94) | Pendiente |
| Big Data | Cinco V y mediciones de tiempo, CPU y memoria, relación con CRISP-DM, evidencia del ETL y de la validación k-fold, y flujo de datos del almacenamiento | [#123](https://github.com/AIPorDefinir/ai-model-tutsipink/issues/123) | Atendida |

## Resultados y entrega del proyecto

El modelo final es el Modelo 5: la ResNet-50 de vacas congelada, con una representación latente de 2048 dimensiones, y una cabeza softmax que clasifica el BCS en 17 clases (de 1.00 a 5.00 en pasos de 0.25). La calificación de cada vaca es el valor esperado redondeado a 0.25. Sus pesos están en [models/modelo5_bcs.keras](models/modelo5_bcs.keras), el código en [src/modeling/](src/modeling/) y el detalle en el [reporte de Modeling 2](reports/09-modeling/modeling.pdf).

CowVision, la aplicación web que usa el Modelo 5 para estimar el BCS a partir de fotos tomadas con el celular, está en producción en [cowvision.bixku.online](https://cowvision.bixku.online). Su código y los pasos para desplegarla (web en Vercel y modelo en AWS) están en el repositorio [AIPorDefinir/cowvision](https://github.com/AIPorDefinir/cowvision), que reemplaza al repositorio archivado [aitutsipink-app](https://github.com/AIPorDefinir/aitutsipink-app). Los pesos del modelo se bajan aparte al desplegar.

La entrega final está en el [Reporte Final Green Frontier](reports/11-deployment/reporte-final-green-frontier.pdf), con sus fuentes en [src/reports/06-deployment/reporte-final-green-frontier/](src/reports/06-deployment/reporte-final-green-frontier/).

## Módulo de Big Data

Antes estaba en el repositorio [Reto-Datos](https://github.com/AIPorDefinir/Reto-Datos), que se fusionó aquí con todo su historial de commits. Ese repositorio se archiva, así que el módulo solo se actualiza aquí.

Entrega de datos del reto: la justificación del uso de herramientas de Big Data, el modelo de almacenamiento en AWS, los notebooks que extraen, limpian y cargan los datos, la validación cruzada k-fold y la medición de tiempos y recursos.

Reporte: [Justificación del uso de herramientas de Big Data](reports/bigdata/justificacion-bigdata.pdf)

| Carpeta | Contenido |
|---|---|
| [reports/bigdata/](reports/bigdata/) | Reporte, [resultados](reports/bigdata/resultados/) de los notebooks y [muestra ficticia](reports/bigdata/muestra_ficticia/) |
| [src/notebooks/bigdata/](src/notebooks/bigdata/) | Notebooks de comprensión, preparación, validación cruzada y medición (Colab) |
| [src/bigdata/pyspark/](src/bigdata/pyspark/) | Integración con pandas y con PySpark, y medición de tiempo, CPU y memoria |
| [src/bigdata/herramientas/](src/bigdata/herramientas/) | Página para marcar la vista de cada foto |
| [src/bigdata/visualizacion/](src/bigdata/visualizacion/) | Notebook individual |
| [src/reports/bigdata/](src/reports/bigdata/) | Fuentes en LaTeX del reporte |
| [config/bigdata/](config/bigdata/) | Paquetes y script para exportar la configuración de AWS |

### Entregable

| # | Instrucción | Dónde está |
|---|---|---|
| 1 | Herramientas y tecnologías para trabajar con los datos, y por qué | [Reporte](reports/bigdata/justificacion-bigdata.pdf) |
| 2 | Modelo de almacenamiento de los datos del reto | [Reporte](reports/bigdata/justificacion-bigdata.pdf) y el script para exportar la configuración de AWS en [config/bigdata/aws/](config/bigdata/aws/) |
| 3 | Extraer, limpiar y cargar el conjunto de datos | [comprension_datos.ipynb](src/notebooks/bigdata/comprension_datos.ipynb), [preparacion_datos.ipynb](src/notebooks/bigdata/preparacion_datos.ipynb) (incluye la carga a S3) y [carga_resumen.json](reports/bigdata/resultados/carga_resumen.json) |
| 4 | Scripts de configuración y evidencia de que la carga funciona | [config/bigdata/](config/bigdata/), [src/bigdata/pyspark/](src/bigdata/pyspark/), [src/bigdata/herramientas/](src/bigdata/herramientas/) y la sección de carga del notebook de preparación. La muestra es ficticia, en [reports/bigdata/muestra_ficticia/](reports/bigdata/muestra_ficticia/), ver [Política de datos](#política-de-datos) |
| 5 | Separación en entrenamiento y prueba con k-fold | Asignación de pliegues en [preparacion_datos.ipynb](src/notebooks/bigdata/preparacion_datos.ipynb), ejecución en [validacion_cruzada.ipynb](src/notebooks/bigdata/validacion_cruzada.ipynb) y sus resultados en [reports/bigdata/resultados/](reports/bigdata/resultados/) |
| 6 | ¿Hace falta un enfoque de Big Data? | [Reporte](reports/bigdata/justificacion-bigdata.pdf), [medicion_recursos.ipynb](src/notebooks/bigdata/medicion_recursos.ipynb) y [tiempos_recursos.csv](reports/bigdata/resultados/tiempos_recursos.csv) |

Notebooks individuales:
- [a01199004_oswaldo_hernandez.ipynb](src/bigdata/visualizacion/a01199004_oswaldo_hernandez.ipynb) (A01199004 Oswaldo Hernández).
- [a01066843_facundo_bautista.ipynb](src/bigdata/visualizacion/a01066843_facundo_bautista.ipynb) (A01066843 Facundo Bautista).
- [a01711368_alfredo_soto.ipynb](src/bigdata/visualizacion/a01711368_alfredo_soto.ipynb) (A01711368 Alfredo Soto).
- [a01712408_emiliano_camacho.ipynb](src/bigdata/visualizacion/a01712408_emiliano_camacho.ipynb) (A01712408 Emiliano Camacho).
- [a01352358_iker_mejia.ipynb](src/bigdata/visualizacion/a01352358_iker_mejia.ipynb) (A01352358 Iker Mejía).
- [a01711783_jorge_oyoqui.ipynb](src/bigdata/visualizacion/a01711783_jorge_oyoqui.ipynb) (A01711783 Jorge Oyoqui).

### Política de datos

Los datos del CAETEC (fotos, bitácora de los expertos, hoja manuscrita y tablas del dataset) solo se guardan en el bucket privado de S3 del equipo, como lo define la política de datos del equipo. Por eso este repositorio no incluye los archivos de datos ni una muestra de ellos, y el nombre del bucket y las llaves de AWS no aparecen en ningún archivo.

En su lugar, [reports/bigdata/muestra_ficticia/](reports/bigdata/muestra_ficticia/) tiene una muestra ficticia de lo que se carga. En `entrada/` hay tres entradas inventadas para tres vacas de ejemplo, y en `dataset/` están las tres tablas que genera con ellas `indice_pandas.py`, con las mismas columnas que el dataset del bucket. Ninguna fila viene de los datos reales.

La evidencia de que la carga funciona es la sección de carga del notebook de preparación. Esa sección compara cada archivo que genera el notebook con el que está en el bucket (por tamaño y por su huella MD5) y guarda un resumen con conteos en [carga_resumen.json](reports/bigdata/resultados/carga_resumen.json). La primera carga del dataset se hizo a mano desde la consola de S3, y la sección reproduce esa carga y la verifica.

### Flujo de los datos

1. Las fotos de las dos visitas y las hojas de BCS llegaron por carpetas de Google Drive y se subieron al bucket de S3 (región `mx-central-1`).
2. `comprension_datos.ipynb` baja los datos crudos del bucket a Colab y los describe, sin modificarlos.
3. La vista de cada foto se marcó a mano con [marcar_vistas.html](src/bigdata/herramientas/marcar_vistas.html), y el `vistas.csv` resultante se subió al bucket.
4. `preparacion_datos.ipynb` baja los datos crudos y `vistas.csv`, quita copias y exclusiones, convierte las fotos a JPG, construye la etiqueta de BCS y los pliegues, arma `dataset_bcs/` y lo compara con el del bucket.
5. `validacion_cruzada.ipynb` lee las tablas del dataset y documenta la ejecución de la validación cruzada con un modelo base.
6. `medicion_recursos.ipynb` mide tiempo, CPU y memoria de cada etapa, y compara la integración con pandas y con PySpark.

### Cómo se corre

Los notebooks corren en Google Colab. Para abrir uno desde GitHub usa Archivo, Abrir cuaderno, GitHub, y pega la liga de este repositorio. En el ícono de la llave de la barra izquierda agrega tres secretos y dales acceso al notebook.

| Secreto | Contenido |
|---|---|
| `AWS_KEY_ID` | ID de la llave de acceso de tu usuario de IAM |
| `AWS_SECRET` | Llave secreta de tu usuario de IAM |
| `S3_BUCKET` | Nombre del bucket del equipo |

El orden es comprensión, preparación, validación cruzada y medición. Los últimos tres descargan al terminar los archivos que van en [reports/bigdata/resultados/](reports/bigdata/resultados/).

Los scripts de PySpark también corren fuera de Colab, con Python 3, Java 8, 11 o 17 y los paquetes de [config/bigdata/requirements.txt](config/bigdata/requirements.txt):

```bash
cd src/bigdata/pyspark
python3 preparar_entradas.py --dataset <carpeta con los CSV del dataset> --vistas <vistas.csv> --salida entrada
python3 comparar_tiempos.py --entrada entrada --salida salida --referencia <carpeta con los CSV del dataset>
python3 comparar_tiempos.py --entrada entrada --salida salida_cluster --master spark://<ip-del-master>:7077
```

Sin acceso al bucket, el script de pandas se puede probar con la muestra ficticia. Las tablas que deja en `salida_ficticia/` son iguales a las de `reports/bigdata/muestra_ficticia/dataset/`:

```bash
cd src/bigdata/pyspark
python3 indice_pandas.py --entrada ../../../reports/bigdata/muestra_ficticia/entrada --salida salida_ficticia
```

Para exportar la configuración de AWS (solo lectura y sin datos de la cuenta), quien tenga permisos sobre la cuenta corre [exportar_config_aws.py](config/bigdata/aws/exportar_config_aws.py):

```bash
python3 config/bigdata/aws/exportar_config_aws.py --bucket <nombre-del-bucket> --perfil <perfil> --salida config/bigdata/aws/exportado
```

### Resultados

Los archivos de [reports/bigdata/resultados/](reports/bigdata/resultados/) salen de los notebooks y de los scripts de PySpark, y se suben con el contenido tal como salió. Ninguno tiene IDs de vacas ni datos de las fotos.

| Archivo | Lo genera | Contenido |
|---|---|---|
| `carga_resumen.json` | `src/notebooks/bigdata/preparacion_datos.ipynb` (sección de carga) | Comparación del dataset generado con el del bucket: archivos iguales, distintos, faltantes y sobrantes |
| `resumen_pliegues.csv` | `src/notebooks/bigdata/validacion_cruzada.ipynb` | Vacas, fotos por vista, BCS y evaluaciones de cada pliegue |
| `rotaciones_modelo_base.csv` | `src/notebooks/bigdata/validacion_cruzada.ipynb` | Conjuntos de cada rotación y métricas del modelo base |
| `tiempos_recursos.csv` | `src/notebooks/bigdata/medicion_recursos.ipynb` | Tiempo, CPU y memoria de cada etapa y de cada corrida |
| `entorno.json` | `src/notebooks/bigdata/medicion_recursos.ipynb` | Núcleos, memoria y versiones de la máquina donde se midió |
| `tiempos_cluster.csv` | `src/bigdata/pyspark/comparar_tiempos.py` con `--master spark://<ip>:7077` | Tiempo, CPU y memoria de cada corrida de pandas y de Spark en el clúster (`tiempos.csv` de esa corrida) |
| `verificacion_cluster.json` | `src/bigdata/pyspark/comparar_tiempos.py` con `--master spark://<ip>:7077` | Si pandas y Spark coinciden y si coinciden con el bucket (`verificacion.json` de esa corrida) |

El clúster es un Spark standalone 3.5.3 (PySpark 3.5.3, Python 3.10.22 y Java 17) con tres máquinas conectadas por Tailscale. El master y el driver corren en la MacBook Pro, y los workers son la PC (dentro de WSL) y la MacBook Air.

| Máquina | Rol | Núcleos de la máquina | RAM de la máquina | Asignado en Spark |
|---|---|---|---|---|
| MacBook Pro | master y driver | 8 | 16 GB | driver: 3 GB |
| PC con WSL | worker | 12 | 24 GB (los que ve WSL) | 8 núcleos y 16 GB |
| MacBook Air | worker | 8 | 8 GB | 4 núcleos y 4 GB |

Los workers suman 12 núcleos y 20 GB para los jobs, y la MacBook Pro no ejecuta tareas, solo coordina y recibe las tablas finales. En `verificacion_cluster.json`, el campo `maquina` describe solo la MacBook Pro, donde corrió el driver.

## Módulo de Privacidad y seguridad de datos

Antes estaba en el repositorio [Reto-Privacidad-y-Seguridad-de-Datos](https://github.com/AIPorDefinir/Reto-Privacidad-y-Seguridad-de-Datos), que se fusionó aquí con todo su historial de commits. Ese repositorio se archiva, así que el módulo solo se actualiza aquí.

Como parte de la actividad se encargó un reporte individual a cada integrante. Cada reporte tiene una investigación propia y una parte compartida por el equipo.

| Integrante | Reporte |
|---|---|
| Facundo Bautista Barbera | [facundo-barbera.pdf](reports/privacidad-datos/facundo-barbera.pdf) |
| Oswaldo Isaías Hernández Santes | [oswaldo-hernandez.pdf](reports/privacidad-datos/oswaldo-hernandez.pdf) |
| Alfredo Alejandro Soto Herrera | [alfredo-soto.pdf](reports/privacidad-datos/alfredo-soto.pdf) |
| Emiliano Camacho Ponce | [emiliano-camacho.pdf](reports/privacidad-datos/emiliano-camacho.pdf) |
| Iker Mejía Hernández | [iker-mejia.pdf](reports/privacidad-datos/iker-mejia.pdf) |
| Jorge Manuel Oyoqui Aguilera | [jorge-oyoqui.pdf](reports/privacidad-datos/jorge-oyoqui.pdf) |

| Carpeta | Contenido |
|---|---|
| [reports/privacidad-datos/](reports/privacidad-datos/) | Reportes individuales en PDF |
| [src/reports/privacidad-datos/compartido/](src/reports/privacidad-datos/compartido/) | Secciones compartidas por todo el equipo |
| [src/reports/privacidad-datos/alumnos/](src/reports/privacidad-datos/alumnos/) | Investigación individual de cada integrante |
| [src/reports/privacidad-datos/comun/](src/reports/privacidad-datos/comun/) | Preámbulo y portada de los reportes |

Para compilar los reportes se necesita LaTeX con `latexmk` y `biber`:

```bash
cd src/reports/privacidad-datos
make                    # compila los seis reportes
make oswaldo-hernandez  # compila solo uno
```

## Contributors

- A01066843 Facundo Bautista Barbera ([@Facundo-Barbera](https://github.com/Facundo-Barbera))
- A01199004 Oswaldo Isaías Hernández Santes ([@taqueritospro](https://github.com/taqueritospro))
- A01711368 Alfredo Alejandro Soto Herrera ([@AlejandroSH1](https://github.com/AlejandroSH1))
- A01712408 Emiliano Camacho Ponce ([@Emiliano1410](https://github.com/Emiliano1410))
- A01352358 Iker Mejía Hernández ([@ikerMJHDZ09](https://github.com/ikerMJHDZ09))
- A01711783 Jorge Manuel Oyoqui Aguilera ([@JorgeManuelOyoqui](https://github.com/JorgeManuelOyoqui))

# CowVision: condición corporal de vacas con fotos

Proyecto del equipo tutsipink para el reto Green Frontier de TC3009C con el CAETEC. Estima la condición corporal (BCS) de las vacas a partir de fotos tomadas con el celular, siguiendo la metodología CRISP-DM.

- App en producción: [cowvision.bixku.online](https://cowvision.bixku.online)
- Código y despliegue de la app: [AIPorDefinir/cowvision](https://github.com/AIPorDefinir/cowvision)
- Plan del proyecto: [PVG](https://aipordefinir.github.io/ai-model-tutsipink/)

## Estructura

| Etapa | Fuentes (LaTeX) | PDF compilados |
| --- | --- | --- |
| Business Understanding | [src/reports/01-business-understanding/](src/reports/01-business-understanding/) | [reports/01-business-understanding/](reports/01-business-understanding/), [reports/03-business-understanding/](reports/03-business-understanding/) |
| Data Understanding | [src/reports/02-data-understanding/](src/reports/02-data-understanding/) | [reports/02-data-understanding/](reports/02-data-understanding/), [reports/04-data-understanding/](reports/04-data-understanding/) |
| Data Preparation | [src/reports/03-data-preparation/](src/reports/03-data-preparation/) | [reports/05-data-preparation/](reports/05-data-preparation/) |
| Modeling | [src/reports/04-modeling/](src/reports/04-modeling/) | [reports/06-modeling/](reports/06-modeling/), [reports/09-modeling/](reports/09-modeling/) |
| Evaluation | [src/reports/05-evaluation/](src/reports/05-evaluation/) | [reports/07-evaluation/](reports/07-evaluation/), [reports/10-evaluation/](reports/10-evaluation/) |
| Deployment (reporte final) | [src/reports/06-deployment/](src/reports/06-deployment/) | [reports/11-deployment/](reports/11-deployment/) |
| Big Data | [src/reports/bigdata/](src/reports/bigdata/) | [reports/bigdata/](reports/bigdata/) |
| Privacidad de datos | [src/reports/privacidad-datos/](src/reports/privacidad-datos/) | [reports/privacidad-datos/](reports/privacidad-datos/) |

El código del modelado está en [src/modeling/](src/modeling/) y los notebooks en [src/notebooks/](src/notebooks/). Los datos del CAETEC no están en el repositorio.

## Compilar un reporte

Se necesita LaTeX con `latexmk` y `biber`. Cada reporte tiene su `main.tex`:

```bash
cd src/reports/06-deployment/reporte-final-green-frontier
latexmk -pdf main.tex
```

Después se copia el `main.pdf` a su carpeta en `reports/`. Los reportes de privacidad se compilan y copian con `make` dentro de `src/reports/privacidad-datos/`.

## Equipo

- A01066843 Facundo Bautista Barbera ([@Facundo-Barbera](https://github.com/Facundo-Barbera))
- A01199004 Oswaldo Isaías Hernández Santes ([@taqueritospro](https://github.com/taqueritospro))
- A01711368 Alfredo Alejandro Soto Herrera ([@AlejandroSH1](https://github.com/AlejandroSH1))
- A01712408 Emiliano Camacho Ponce ([@Emiliano1410](https://github.com/Emiliano1410))
- A01352358 Iker Mejía Hernández ([@ikerMJHDZ09](https://github.com/ikerMJHDZ09))
- A01711783 Jorge Manuel Oyoqui Aguilera ([@JorgeManuelOyoqui](https://github.com/JorgeManuelOyoqui))

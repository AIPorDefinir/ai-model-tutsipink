# Reto de "Inteligencia artificial avanzada para la ciencia de datos"

Este proyecto usa la metodología CRISP-DM.

<img src="docs/img/crisp-dm.png" alt="Diagrama del proceso CRISP-DM" width="400">

<sub>Diagrama: Kenneth Jensen, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), vía [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:CRISP-DM_Process_Diagram.png).</sub>

## Datos

Los datos del CAETEC están en un bucket privado de AWS (región México) y nunca se suben a este repositorio. Cada integrante tiene su propio usuario, con acceso solo a ese bucket, y cada descarga queda registrada.

1. Entra una vez a https://reto-privacidad.signin.aws.amazon.com/console con tu usuario y tu contraseña temporal. Cámbiala y configura tu MFA.
2. Instala el [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html).
3. Desde la raíz del repo:

```bash
scripts/datos.sh login        # abre el navegador; repítelo cuando la sesión venza
scripts/datos.sh listar       # qué hay en el bucket
scripts/datos.sh descargar    # baja todo a data/ (o una carpeta: descargar colas/)
```

`data/` está en el `.gitignore`. No copies los datos a otro lado (Drive, chats, correo).

Plan del proyecto: [PVG](https://aipordefinir.github.io/ai-model-tutsipink/)

## CRISP-DM

### 1. Business Understanding

- [Business Understanding](reports/business-understanding/Business%20Understanding.pdf)

### 2. Data Understanding

Pendiente.

### 3. Data Preparation

Pendiente.

### 4. Modeling

- [Modelado](docs/modelado/modelado_completo.md) (resumen de resultados en [resumen_notebook.md](docs/modelado/resumen_notebook.md), código en [src/modelado](src/modelado))

### 5. Evaluation

Pendiente.

### 6. Deployment

Pendiente.

## Archivo

Versiones entregadas antes de las correcciones:

- [Business Understanding, 7 de octubre](reports/business-understanding/archivo/entrega-2026-10-07)

## Contributors

- A01066843 Facundo Bautista Barbera ([@Facundo-Barbera](https://github.com/Facundo-Barbera))
- A01199004 Oswaldo Isaías Hernández Santes ([@taqueritospro](https://github.com/taqueritospro))
- A01711368 Alfredo Alejandro Soto Herrera ([@AlejandroSH1](https://github.com/AlejandroSH1))
- A01712408 Emiliano Camacho Ponce ([@Emiliano1410](https://github.com/Emiliano1410))
- A01352358 Iker Mejía Hernández ([@ikerMJHDZ09](https://github.com/ikerMJHDZ09))
- A01711783 Jorge Manuel Oyoqui Aguilera ([@JorgeManuelOyoqui](https://github.com/JorgeManuelOyoqui))

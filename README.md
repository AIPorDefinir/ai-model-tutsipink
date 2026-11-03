# Reto de "Inteligencia artificial avanzada para la ciencia de datos"

Participantes del proyecto:

- A01066843 Facundo Bautista Barbera
- A01199004 Oswaldo Isaias Hernandez Santes
- A01711368 Alfredo Alejandro Soto Herrera
- A01712408 Emiliano Camacho Ponce
- A01352358 Iker Mejia Hernandez
- A01711783 Jorge Manuel Oyoqui Aguilera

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

## Reportes

Los reportes se pueden encontrar en el directorio `reports`.
Dentro de la misma vienen organizados por etapa. 
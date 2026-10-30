"""Estima el BCS de una o varias fotos nuevas con el modelo final.

Ejemplos (desde la raíz del repositorio):

    python -m src.modelado.inferir --imagen foto.jpg
    python -m src.modelado.inferir --imagen a.jpg b.jpg c.jpg --vista posterior --misma-vaca

Con --misma-vaca, además del BCS de cada foto se reporta el promedio, que es como evaluamos
el modelo a nivel vaca. Los pesos se buscan en modelado/artefactos/ (ver docs/modelado/).
"""

import argparse
import json
import os
import sys
from pathlib import Path

# La inferencia no necesita red: los pesos están en modelado/artefactos/.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from . import config, metricas
from .datos import abrir_foto
from .red import RegresorBCS, transform_eval

MODELO_FINAL = "efficientnet_b0_todas"


def cargar_modelo(nombre=MODELO_FINAL, carpeta=None):
    """Carga las redes del modelo final (una por semilla) y su configuración."""
    carpeta = Path(carpeta) if carpeta else config.ARTEFACTOS
    meta = json.loads((carpeta / f"{nombre}.json").read_text())
    redes = []
    for m in meta["miembros"]:
        red = RegresorBCS(meta["red"], meta["n_etapas"], pretrained=False, centro=meta["centro"], dropout=meta["dropout"])
        red.load_state_dict(torch.load(carpeta / m["pesos"], map_location="cpu"))
        redes.append(red.eval())
    return redes, meta


@torch.no_grad()
def predecir_fotos(rutas, redes, meta):
    """BCS estimado de cada foto: promedio de las redes, cada una con la foto y la foto volteada,
    igual que en la validación cruzada."""
    tf = transform_eval(meta["red"], tuple(meta["tamano"]))
    preds = []
    for ruta in rutas:
        # Mismo preprocesamiento que la caché de entrenamiento: lado largo de LADO_CACHE px y luego el tamaño de la red.
        x = tf(abrir_foto(ruta, config.LADO_CACHE)).unsqueeze(0)
        x = torch.cat([x, torch.flip(x, dims=[3])])
        preds.append(float(torch.stack([red(x).mean() for red in redes]).mean()))
    return metricas.recortar(torch.tensor(preds).numpy()).tolist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imagen", nargs="+", required=True, help="una o varias fotos (JPG o PNG)")
    p.add_argument("--vista", choices=config.VISTAS, help="vista de las fotos (opcional, solo se valida)")
    p.add_argument("--misma-vaca", action="store_true", help="las fotos son de la misma vaca: reporta el promedio")
    p.add_argument("--modelo", default=MODELO_FINAL, help="nombre del modelo en modelado/artefactos/")
    p.add_argument("--json", action="store_true", help="salida en JSON")
    a = p.parse_args(argv)

    faltan = [r for r in a.imagen if not Path(r).is_file()]
    if faltan:
        sys.exit(f"No existe: {', '.join(faltan)}")
    torch.set_num_threads(config.HILOS)
    redes, meta = cargar_modelo(a.modelo)
    if a.vista and meta["vistas"] == "posterior" and a.vista != "posterior":
        print(f"Aviso: el modelo {a.modelo} se entrenó solo con fotos posteriores.", file=sys.stderr)

    preds = predecir_fotos(a.imagen, redes, meta)
    salida = {"modelo": a.modelo, "redes": len(redes), "vista": a.vista, "fotos": [{"imagen": r, "bcs": round(b, 2)} for r, b in zip(a.imagen, preds)]}
    if a.misma_vaca:
        salida["bcs_vaca"] = round(sum(preds) / len(preds), 2)

    if a.json:
        print(json.dumps(salida, indent=2, ensure_ascii=False))
        return salida
    for f in salida["fotos"]:
        print(f"{f['imagen']}\tBCS estimado: {f['bcs']:.2f}")
    if a.misma_vaca:
        print(f"Promedio de la vaca ({len(preds)} fotos)\tBCS estimado: {salida['bcs_vaca']:.2f}")
    return salida


if __name__ == "__main__":
    main()

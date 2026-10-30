"""Ajuste fino de EfficientNet para predecir el BCS, con validación cruzada por vaca.

Cómo funciona:

1. Tronco congelado en caché. Para cada foto se generan `aumentos` versiones aumentadas más la
   foto limpia y la foto limpia volteada, y se pasan una sola vez por el tronco congelado de la
   red. Las salidas se guardan en data/cache/. No hay fuga de datos: el tronco no ve etiquetas.
2. Validación cruzada. Para cada pliegue de prueba k se entrena la cola de la red con 3 de los
   otros pliegues y se usa el pliegue (k + 1) % 5 como validación interna para el paro
   temprano (MAE a nivel vaca). El pliegue de prueba solo se usa para predecir al final.
3. Modelo final. Se entrena con todas las vacas por el número de épocas típico (mediana) que
   eligió el paro temprano en la validación cruzada, una red por semilla, y se guarda en
   modelado/artefactos/. La predicción final es el promedio de las redes.

    python -m src.modelado.entrenar --variante b0_todas --cv --semillas 2026 2027 2028
    python -m src.modelado.entrenar --variante b0_todas --final --semillas 2026 2027 2028
"""

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config, datos, metricas, resultados
from .red import REDES, RegresorBCS, transform_entrenamiento, transform_eval

# Hiperparámetros comunes. Se fijaron antes de ver el pliegue de prueba y no se ajustan con él.
BASE = {
    "red": "efficientnet_b0",
    "vistas": "todas",
    "n_etapas": 2,
    "tamano": [384, 288],
    "aumentos": 8,
    "epocas_max": 40,
    "paciencia": 10,
    "lote": 32,
    "lr_cola": 3e-4,
    "lr_cabeza": 1e-3,
    "weight_decay": 0.05,
    "huber_beta": 0.25,
    "dropout": 0.3,
    "peso": "vaca",
}

# Variantes que corrimos con validación cruzada. b0_todas es el modelo final.
VARIANTES = {
    "b0_posterior": {"vistas": "posterior"},
    "b0_todas": {},
    "b2_todas": {"red": "efficientnet_b2"},
}


def hiperparametros(variante):
    return {**BASE, **VARIANTES[variante], "variante": variante}


def ruta_tronco(hp):
    alto, ancho = hp["tamano"]
    return config.CACHE / f"tronco_{hp['red']}_e{hp['n_etapas']}_{alto}x{ancho}_a{hp['aumentos']}.pt"


@torch.no_grad()
def calcular_tronco(hp, indice):
    """Salida del tronco congelado para cada foto: [fotos, aumentos + 2, C, h, w] en float16.

    Las últimas dos versiones de cada foto son la foto limpia y la limpia volteada.
    """
    ruta = ruta_tronco(hp)
    if ruta.exists():
        guardado = torch.load(ruta)
        if list(guardado["rutas"]) == list(indice["ruta"]):
            return guardado["Z"]
    torch.manual_seed(config.SEMILLA)
    modelo = RegresorBCS(hp["red"], hp["n_etapas"]).eval()
    tf_aum = transform_entrenamiento(hp["red"], tuple(hp["tamano"]))
    tf_eval = transform_eval(hp["red"], tuple(hp["tamano"]))
    fotos = datos.cargar_fotos(indice)
    t0 = time.time()
    salidas = []
    for i, foto in enumerate(fotos):
        limpia = tf_eval(foto)
        x = torch.stack([tf_aum(foto) for _ in range(hp["aumentos"])] + [limpia, torch.flip(limpia, dims=[2])])
        salidas.append(modelo.tronco(x).half())
        if (i + 1) % 50 == 0:
            print(f"  tronco {i + 1}/{len(fotos)} ({time.time() - t0:.0f} s)", flush=True)
    Z = torch.stack(salidas)
    torch.save({"Z": Z, "rutas": list(indice["ruta"])}, ruta)
    print(f"Tronco guardado en {ruta} {tuple(Z.shape)} en {time.time() - t0:.0f} s", flush=True)
    return Z


def _pesos(indice, tipo):
    if tipo == "foto":
        w = np.ones(len(indice))
    else:
        w = 1.0 / indice.groupby("id_vaca")["ruta"].transform("size").to_numpy()
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def predecir(modelo, Z, lote=64):
    """Predicción por foto: promedio de la foto limpia y la limpia volteada."""
    modelo.eval()
    preds = []
    for i in range(0, len(Z), lote):
        z = Z[i : i + lote, -2:].float()
        n, v = z.shape[:2]
        p = modelo.cola(z.flatten(0, 1)).view(n, v).mean(1)
        preds.append(p)
    return metricas.recortar(torch.cat(preds).numpy())


def _mae_vaca(indice, pred):
    v = indice.assign(pred=pred).groupby("id_vaca")[["bcs_entrenamiento", "pred"]].mean()
    return float((v["pred"] - v["bcs_entrenamiento"]).abs().mean())


def entrenar_cola(hp, Z, itr, epocas, Zval=None, ival=None, semilla=config.SEMILLA):
    """Entrena la cola de la red. Si hay validación, aplica paro temprano y regresa el mejor estado."""
    torch.manual_seed(semilla)
    gen = np.random.default_rng(semilla)
    y = torch.tensor(itr["bcs_entrenamiento"].to_numpy(), dtype=torch.float32)
    w = _pesos(itr, hp["peso"])
    modelo = RegresorBCS(hp["red"], hp["n_etapas"], centro=float(y.mean()), dropout=hp["dropout"])
    cola, cabeza = modelo.parametros_cola()
    for p in modelo.parameters():
        p.requires_grad_(False)
    for p in cola + cabeza:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(
        [{"params": cola, "lr": hp["lr_cola"]}, {"params": cabeza, "lr": hp["lr_cabeza"]}],
        weight_decay=hp["weight_decay"],
    )
    pasos_epoca = int(np.ceil(len(itr) / hp["lote"]))
    # Calentamiento lineal de una época y luego tasa constante, para que la mejor época que
    # encuentra el paro temprano signifique lo mismo al entrenar el modelo final.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda paso: min(1.0, (paso + 1) / pasos_epoca))
    historia, mejor = [], {"mae": np.inf, "epoca": 0, "estado": None}
    for epoca in range(1, epocas + 1):
        modelo.train()
        orden = gen.permutation(len(itr))
        aum = gen.integers(0, hp["aumentos"], size=len(itr))
        perdida = 0.0
        for i in range(0, len(orden), hp["lote"]):
            idx = torch.from_numpy(orden[i : i + hp["lote"]])
            z = Z[idx, torch.from_numpy(aum)[idx]].float()
            pred = modelo.cola(z)
            loss = (F.smooth_l1_loss(pred, y[idx], beta=hp["huber_beta"], reduction="none") * w[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            perdida += loss.item() * len(idx)
        fila = {"epoca": epoca, "perdida": perdida / len(itr)}
        if Zval is not None:
            fila["mae_vaca_val"] = _mae_vaca(ival, predecir(modelo, Zval))
            if fila["mae_vaca_val"] < mejor["mae"] - 1e-4:
                mejor = {"mae": fila["mae_vaca_val"], "epoca": epoca, "estado": copy.deepcopy(modelo.state_dict())}
            elif epoca - mejor["epoca"] >= hp["paciencia"]:
                historia.append(fila)
                break
        historia.append(fila)
    if Zval is not None:
        modelo.load_state_dict(mejor["estado"])
    else:
        mejor = {"mae": None, "epoca": epocas}
    return modelo, mejor["epoca"], historia


def preparar(hp):
    indice = datos.leer_indice()
    Z = calcular_tronco(hp, indice)
    if hp["vistas"] == "posterior":
        mascara = (indice["vista"] == "posterior").to_numpy()
        indice, Z = indice[mascara].reset_index(drop=True), Z[torch.tensor(mascara)]
    return indice, Z


def validacion_cruzada(hp, semilla=config.SEMILLA, guardar=True):
    indice, Z = preparar(hp)
    pred = indice[["ruta", "id_vaca", "vista", "fold"]].copy()
    pred["bcs"] = indice["bcs_entrenamiento"]
    detalle = {}
    for k in range(config.K):
        t0 = time.time()
        kval = (k + 1) % config.K
        prueba = torch.tensor((indice["fold"] == k).to_numpy())
        val = torch.tensor((indice["fold"] == kval).to_numpy())
        tr = ~prueba & ~val
        modelo, mejor_epoca, historia = entrenar_cola(
            hp, Z[tr], indice[tr.numpy()], hp["epocas_max"], Z[val], indice[val.numpy()], semilla=semilla + k
        )
        pred.loc[prueba.numpy(), "pred"] = predecir(modelo, Z[prueba])
        mae_val = min(h["mae_vaca_val"] for h in historia)
        detalle[k] = {"pliegue_val": kval, "mejor_epoca": mejor_epoca, "mae_vaca_val": mae_val, "segundos": round(time.time() - t0)}
        print(f"  pliegue {k}: val {kval}, mejor época {mejor_epoca}, MAE vaca val {mae_val:.3f}, {time.time() - t0:.0f} s", flush=True)
    nombre = f"efficientnet_{hp['variante']}" + (f"_s{semilla}" if semilla != config.SEMILLA else "")
    if guardar:
        desc = (
            f"Ajuste fino de {REDES[hp['red']]} (últimas {hp['n_etapas']} etapas + cabeza), "
            f"vistas: {hp['vistas']}, entrada {hp['tamano'][0]}x{hp['tamano'][1]}; vaca = promedio de sus fotos."
        )
        resultados.guardar_modelo(nombre, desc, pred, extra={"hiperparametros": hp, "semilla": semilla, "pliegues": detalle})
    return pred, detalle


def entrenar_final(hp, epocas, semillas=(config.SEMILLA,)):
    """Entrena con todas las vacas de entrenamiento, una red por semilla, y guarda los pesos.

    Con varias semillas el modelo final es el promedio de las redes (ensamble), igual que el
    modelo <variante>_ensamble de la validación cruzada.
    """
    indice, Z = preparar(hp)
    config.ARTEFACTOS.mkdir(parents=True, exist_ok=True)
    nombre = f"efficientnet_{hp['variante']}"
    miembros = []
    for s in semillas:
        t0 = time.time()
        modelo, _, historia = entrenar_cola(hp, Z, indice, epocas, semilla=s)
        archivo = f"{nombre}_s{s}.pt"
        torch.save(modelo.state_dict(), config.ARTEFACTOS / archivo)
        miembros.append({"semilla": s, "pesos": archivo, "perdida_final": historia[-1]["perdida"]})
        print(f"  semilla {s}: {epocas} épocas, pérdida final {historia[-1]['perdida']:.4f}, {time.time() - t0:.0f} s", flush=True)
    meta = {
        **hp,
        "epocas_final": epocas,
        "centro": float(modelo.centro),
        "n_fotos": len(indice),
        "n_vacas": int(indice["id_vaca"].nunique()),
        "carpeta": "modelado/artefactos",
        "miembros": miembros,
    }
    (config.ARTEFACTOS / f"{nombre}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Modelo final guardado en {config.ARTEFACTOS / nombre}.json ({len(miembros)} redes)", flush=True)
    return meta


def epocas_de_cv(variante):
    """Mediana de las mejores épocas del paro temprano en todas las corridas de validación cruzada
    de la variante (todas las semillas y pliegues). Con 13 vacas de validación la mejor época de un
    solo pliegue es ruidosa, por eso usamos la mediana."""
    modelos = config.RESULTADOS / "modelos"
    carpetas = [modelos / f"efficientnet_{variante}", *sorted(modelos.glob(f"efficientnet_{variante}_s[0-9]*"))]
    epocas = []
    for c in carpetas:
        res = json.loads((c / "resumen.json").read_text())
        epocas += [p["mejor_epoca"] for p in res["pliegues"].values()]
    print(f"Mejores épocas en CV ({len(epocas)} entrenamientos): {sorted(epocas)}")
    return int(np.median(epocas))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variante", required=True, choices=list(VARIANTES))
    p.add_argument("--cv", action="store_true", help="validación cruzada de 5 pliegues por vaca")
    p.add_argument("--semillas", type=int, nargs="+", default=[config.SEMILLA])
    p.add_argument("--final", action="store_true", help="entrena el modelo final con todas las vacas")
    p.add_argument("--solo-tronco", action="store_true", help="solo calcula la caché del tronco")
    a = p.parse_args()
    torch.set_num_threads(config.HILOS)
    config.fijar_semillas()
    hp = hiperparametros(a.variante)
    t0 = time.time()
    if a.solo_tronco:
        calcular_tronco(hp, datos.leer_indice())
    if a.cv:
        for s in a.semillas:
            validacion_cruzada(hp, semilla=s)
        resultados.tabla_comparativa()
    if a.final:
        entrenar_final(hp, epocas_de_cv(a.variante), a.semillas)
    print(f"Listo en {time.time() - t0:.0f} s")

"""Mide cuánto tarda cada variante de EfficientNet en esta máquina, para elegir cuál cabe.

Mide, en milisegundos por foto y con lotes de 16:
* inferencia de la red completa,
* un paso de entrenamiento de la red completa (ajuste fino total),
* el tronco congelado (se calcula una sola vez por foto y aumento),
* un paso de entrenamiento solo de la cola (ajuste fino de las últimas etapas).

La máquina es compartida, así que también se guarda la carga promedio del sistema al medir.

    python -m src.modelado.tiempos
"""

import os
import statistics
import time

import pandas as pd
import torch

from . import config
from .red import REDES, RegresorBCS

TAMANOS = [(320, 240), (384, 288)]
LOTE = 16
REPETICIONES = 5


def _medir(fn):
    """Mediana de varias repeticiones, porque la carga de otros procesos mete mucho ruido."""
    fn()  # calentamiento
    tiempos = []
    for _ in range(REPETICIONES):
        t0 = time.perf_counter()
        fn()
        tiempos.append(time.perf_counter() - t0)
    return 1000 * statistics.median(tiempos) / LOTE


def medir(red, tamano, n_etapas=2):
    m = RegresorBCS(red, n_etapas=n_etapas)
    x = torch.randn(LOTE, 3, *tamano)
    y = torch.full((LOTE,), 3.0)
    opt_total = torch.optim.AdamW(m.parameters(), lr=1e-5)
    opt_cola = torch.optim.AdamW([p for g in m.parametros_cola() for p in g], lr=1e-5)
    with torch.no_grad():
        z = m.tronco(x)

    def paso(opt, salida):
        opt.zero_grad()
        torch.nn.functional.smooth_l1_loss(salida(), y).backward()
        opt.step()

    with torch.no_grad():
        inferencia = _medir(lambda: m(x))
        tronco = _medir(lambda: m.tronco(x))
    total = _medir(lambda: paso(opt_total, lambda: m(x)))
    cola = _medir(lambda: paso(opt_cola, lambda: m.cola(z)))
    return {
        "red": red,
        "alto": tamano[0],
        "ancho": tamano[1],
        "n_etapas_cola": n_etapas,
        "ms_inferencia": round(inferencia, 1),
        "ms_paso_red_completa": round(total, 1),
        "ms_tronco": round(tronco, 1),
        "ms_paso_cola": round(cola, 1),
        "carga_sistema_1min": round(os.getloadavg()[0], 1),
        "hilos_torch": torch.get_num_threads(),
    }


if __name__ == "__main__":
    config.fijar_semillas()
    torch.set_num_threads(config.HILOS)
    filas = []
    for red in REDES:
        for tamano in TAMANOS:
            filas.append(medir(red, tamano))
            print(filas[-1], flush=True)
    config.RESULTADOS.mkdir(exist_ok=True)
    pd.DataFrame(filas).to_csv(config.RESULTADOS / "tiempos_efficientnet.csv", index=False)

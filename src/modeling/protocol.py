"""Papeles de los pliegues por vaca (columna fold del índice, 5 pliegues).

Dos esquemas, elegidos en la configuración con `protocolo`:

- laboratorio (por omisión, el de las corridas del equipo): en el pliegue externo k, el pliegue k no se usa,
  el pliegue evaluado es (k + 1) mod 5 y el TRAIN son los otros 3.
- cv5: validación cruzada clásica; el pliegue evaluado es k y el TRAIN son los otros 4.

En los dos, cada vaca se evalúa exactamente una vez al recorrer k = 0..4 y toda elección (alfa, receta,
estiramiento, época, lr, C...) sale de CV interna dentro del TRAIN: el pliegue evaluado solo mide.
"""
import numpy as np

from . import config

ESQUEMAS = ("laboratorio", "cv5")


def pliegue_evaluado(k, esquema="laboratorio", n=config.K):
    if esquema == "laboratorio":
        return (k + 1) % n
    if esquema == "cv5":
        return k
    raise ValueError(f"esquema desconocido: {esquema}")


def pliegues_train(k, esquema="laboratorio", n=config.K):
    ev = pliegue_evaluado(k, esquema, n)
    fuera = {k, ev} if esquema == "laboratorio" else {ev}
    return [j for j in range(n) if j not in fuera]


def particion(fold, k, esquema="laboratorio", n=config.K):
    """Máscaras booleanas (evaluado, train) por foto para el pliegue externo k."""
    fold = np.asarray(fold).astype(int)
    ev = fold == pliegue_evaluado(k, esquema, n)
    tr = np.isin(fold, pliegues_train(k, esquema, n))
    return ev, tr


def pliegue_paro(k, esquema="laboratorio", n=config.K):
    """Pliegue interno del TRAIN que decide la época de paro de las redes entrenadas de punta a punta
    (el siguiente al evaluado, en orden cíclico; en el esquema de laboratorio es (k + 2) mod 5)."""
    return (pliegue_evaluado(k, esquema, n) + 1) % n


def revisar(id_vaca, ev, tr):
    """Falla si una vaca queda a la vez en TRAIN y en el pliegue evaluado."""
    id_vaca = np.asarray(id_vaca)
    if set(id_vaca[ev]) & set(id_vaca[tr]):
        raise ValueError("una vaca aparece en TRAIN y en el pliegue evaluado")
    if (ev & tr).any():
        raise ValueError("una foto aparece en TRAIN y en el pliegue evaluado")

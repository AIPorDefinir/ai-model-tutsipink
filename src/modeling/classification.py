"""Modelo 5: clasificación por clases BCS (logística multiclase sobre la rejilla de 0.25).

- Entrada: los mismos embeddings congelados del Modelo 4 (ResNet-50 preentrenada en vacas, foto segmentada).
- Clases: múltiplos de 0.25 que cubren el rango de BCS del TRAIN del pliegue externo. Una vaca cuyo BCS cae entre dos
  clases (p. ej. x.125, promedio de dos evaluadores) recibe un objetivo suave repartido entre las dos vecinas
  (0.5/0.5 en x.125); el error se mide siempre contra su BCS real.
- Objetivo: C · Σ wᵢ CE(pᵢ, tᵢ) + ½‖W‖² (sin penalizar el sesgo), columnas estandarizadas, L-BFGS en float64;
  wᵢ = 1 / fotos de la vaca, opcionalmente × peso balanceado por clase.
- Vaca = media de las probabilidades de sus fotos -> clase más probable, o valor esperado.
- C ∈ 10^(-4 … 1, paso 0.5) × {sin peso de clase, balanceado}, elegido por CV anidada sobre los pliegues del TRAIN
  (más vacas ±0.25, luego menor MAE, luego C menor, luego sin peso de clase), por separado para cada decodificación.
"""
import numpy as np
import pandas as pd

from . import config

EPS = 1e-9
CS = [float(10 ** e) for e in np.arange(-4, 1.01, 0.5)]
PESOS_CLASE = ["ninguno", "balanceado"]
DECODIFICACIONES = ("clase_mas_probable", "valor_esperado")


def clases_de(y_train, paso=config.PASO_BCS):
    lo = np.floor(np.min(y_train) / paso + EPS) * paso
    hi = np.ceil(np.max(y_train) / paso - EPS) * paso
    return np.round(np.arange(lo, hi + paso / 2, paso), 4)


def objetivos_suaves(y, clases):
    T = np.zeros((len(y), len(clases)))
    for i, v in enumerate(np.asarray(y, float)):
        d = np.abs(clases - v)
        if d.min() < EPS:
            T[i, d.argmin()] = 1.0
        elif v < clases[0] or v > clases[-1]:
            T[i, d.argmin()] = 1.0
        else:
            lo = int(np.flatnonzero(clases < v).max())
            t = (v - clases[lo]) / (clases[lo + 1] - clases[lo])
            T[i, lo], T[i, lo + 1] = 1.0 - t, t
    return T


def ajustar_predecir(X, y, vacas, Xe, C, peso_clase, clases):
    """Probabilidades (len(Xe), len(clases)); clases sin masa en el ajuste quedan con probabilidad 0."""
    from scipy.optimize import minimize

    T = objetivos_suaves(y, clases)
    con_masa = T.sum(0) > 0
    T = T[:, con_masa]
    _, inv, cuenta = np.unique(np.asarray(vacas), return_inverse=True, return_counts=True)
    w = 1.0 / cuenta[inv]
    if peso_clase == "balanceado":
        masa_vaca = pd.DataFrame(T).groupby(np.asarray(vacas)).mean()
        masa = masa_vaca.sum(0).to_numpy()
        w = w * (T @ (len(masa_vaca) / (T.shape[1] * masa)))
    w = w / w.mean()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z, Ze = (X - mu) / sd, (Xe - mu) / sd
    d, c = Z.shape[1], T.shape[1]

    def f(theta):
        W, b = theta[: d * c].reshape(d, c), theta[d * c:]
        L = Z @ W + b
        L = L - L.max(1, keepdims=True)
        logp = L - np.log(np.exp(L).sum(1, keepdims=True))
        perdida = C * float((w * -(T * logp).sum(1)).sum()) + 0.5 * float((W * W).sum())
        G = C * w[:, None] * (np.exp(logp) * T.sum(1, keepdims=True) - T)
        return perdida, np.concatenate([(Z.T @ G + W).ravel(), G.sum(0)])

    res = minimize(f, np.zeros(d * c + c), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "gtol": 1e-9, "ftol": 1e-12})
    W, b = res.x[: d * c].reshape(d, c), res.x[d * c:]
    L = Ze @ W + b
    P = np.exp(L - L.max(1, keepdims=True))
    P = P / P.sum(1, keepdims=True)
    salida = np.zeros((len(Xe), len(clases)))
    salida[:, con_masa] = P
    return salida


def decodificar_vacas(P, vacas, y, clases):
    df = pd.DataFrame(P, columns=range(len(clases))).assign(c=np.asarray(vacas), y=np.asarray(y, float))
    g = df.groupby("c", sort=True)
    Pm = g[list(range(len(clases)))].mean().to_numpy()
    return g["y"].first().index.to_numpy(), g["y"].first().to_numpy(), clases[Pm.argmax(1)], Pm @ clases


def puntaje(p, y):
    e = np.abs(np.asarray(p) - np.asarray(y))
    return int((e <= 0.25 + EPS).sum()), float(e.mean())


def seleccion_anidada(E, y, vacas, fold, tr, ev, cs=CS, pesos_clase=PESOS_CLASE):
    """Devuelve {decodificación: DataFrame(id_vaca, bcs, pred)} para las vacas de `ev`, y la elección interna."""
    clases = clases_de(y[tr])
    internos = sorted(set(fold[tr]))
    tabla = {d: {} for d in DECODIFICACIONES}
    for C in cs:
        for pc in pesos_clase:
            pa, pe, yy = [], [], []
            for j in internos:
                a, b = tr & (fold != j), tr & (fold == j)
                P = ajustar_predecir(E[a], y[a], vacas[a], E[b], C, pc, clases)
                _, yc, am, vesp = decodificar_vacas(P, vacas[b], y[b], clases)
                pa.append(am); pe.append(vesp); yy.append(yc)
            yy = np.concatenate(yy)
            tabla["clase_mas_probable"][(C, pc)] = puntaje(np.concatenate(pa), yy)
            tabla["valor_esperado"][(C, pc)] = puntaje(np.concatenate(pe), yy)
    salida, eleccion = {}, {}
    for dec in DECODIFICACIONES:
        t = tabla[dec]
        mejor = min(t, key=lambda k: (-t[k][0], round(t[k][1], 9), k[0], pesos_clase.index(k[1])))
        P = ajustar_predecir(E[tr], y[tr], vacas[tr], E[ev], *mejor, clases)
        c, yc, am, vesp = decodificar_vacas(P, vacas[ev], y[ev], clases)
        salida[dec] = pd.DataFrame({"id_vaca": c, "bcs": yc, "pred": am if dec == "clase_mas_probable" else vesp})
        eleccion[dec] = {"C": mejor[0], "peso_clase": mejor[1], "vacas_025_interno": t[mejor][0],
                         "mae_interno": t[mejor][1]}
    return salida, {"clases": clases.tolist(), "eleccion": eleccion}

import numpy as np

from src.modeling import classification, protocol, synthetic


def test_clases_cubren_el_rango_del_train():
    assert classification.clases_de(np.array([2.375, 3.5])).tolist() == [2.25, 2.5, 2.75, 3.0, 3.25, 3.5]


def test_objetivo_suave_en_x125():
    clases = np.array([2.75, 3.0, 3.25])
    T = classification.objetivos_suaves([3.125, 3.0], clases)
    assert T[0].tolist() == [0.0, 0.5, 0.5]
    assert T[1].tolist() == [0.0, 1.0, 0.0]


def test_probabilidades_validas_y_clases_sin_masa_en_cero():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = np.repeat([2.5, 2.75, 3.0], 10)
    vacas = np.repeat(np.arange(15), 2).astype(str)
    clases = np.array([2.25, 2.5, 2.75, 3.0])
    P = classification.ajustar_predecir(X, y, vacas, X[:5], 1.0, "balanceado", clases)
    assert np.allclose(P.sum(1), 1.0)
    assert (P[:, 0] == 0).all()


def test_ajuste_determinista_y_con_senal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(24, 3))
    y = np.repeat([2.5, 3.0, 3.5], 8)
    vacas = np.arange(24).astype(str)
    clases = np.array([2.5, 2.75, 3.0, 3.25, 3.5])
    P1 = classification.ajustar_predecir(X, y, vacas, X, 0.5, "ninguno", clases)
    P2 = classification.ajustar_predecir(X, y, vacas, X, 0.5, "ninguno", clases)
    assert np.allclose(P1, P2)
    pred = (P1 @ clases)
    assert np.corrcoef(pred, y)[0, 1] > 0.5


def test_seleccion_anidada_y_sin_fuga():
    E, y, vacas, fold = synthetic.embeddings(n_vacas=30, dim=6, semilla=2)
    ev, tr = protocol.particion(fold, 0)
    cs = [0.01, 1.0]
    a, info = classification.seleccion_anidada(E, y, vacas, fold, tr, ev, cs=cs)
    assert set(a) == set(classification.DECODIFICACIONES)
    assert np.isin(a["clase_mas_probable"]["pred"], info["clases"]).all()
    y2 = y.copy()
    y2[ev] = 2.0
    b, info2 = classification.seleccion_anidada(E, y2, vacas, fold, tr, ev, cs=cs)
    assert info["eleccion"] == info2["eleccion"]
    assert np.allclose(a["valor_esperado"]["pred"], b["valor_esperado"]["pred"])

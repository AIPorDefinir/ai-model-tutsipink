import numpy as np
import pytest

from src.modeling import heads, metrics, protocol, synthetic

BASES_RAPIDAS = ["ridge_min", "ridge_1se", "ridge_ens1se", "ridge_enstop5"]


def test_ridge_svd_igual_a_forma_cerrada():
    rng = np.random.default_rng(0)
    X, y, w = rng.normal(size=(40, 6)), rng.normal(3, 0.4, 40), np.ones(40)
    fit = heads.ajustar_svd(X, y, w)
    Z = (X - fit["mu"]) / fit["sd"]
    alfa = 3.0
    beta = np.linalg.solve(Z.T @ Z + alfa * np.eye(6), Z.T @ (y - y.mean()))
    assert np.allclose(heads.coef_ridge(fit, alfa), beta)


def test_pesos_vaca_igualan_vacas():
    w = metrics.pesos_vaca(np.array(["a", "a", "a", "b"]))
    assert np.isclose(w[:3].sum(), w[3:].sum())
    assert np.isclose(w.mean(), 1.0)


def test_reglas_de_alfa():
    rejilla = [0.1, 1, 10, 100, 1000, 10000]
    curvas = {0.1: [0.30, 0.32], 1: [0.25, 0.27], 10: [0.26, 0.26], 100: [0.27, 0.27], 1000: [0.40, 0.4], 10000: [0.5, 0.5]}
    assert list(heads.elegir_alfas(rejilla, curvas, "min")[0]) == [1]
    assert list(heads.elegir_alfas(rejilla, curvas, "1se")[0]) == [100]
    assert set(heads.elegir_alfas(rejilla, curvas, "ens1se")[0]) == {1, 10, 100}
    pesos = heads.elegir_alfas(rejilla, curvas, "enstop5")[0]
    assert len(pesos) == 5 and np.isclose(sum(pesos.values()), 1.0)


def test_isotonica_es_monotona():
    rng = np.random.default_rng(1)
    x = rng.random(50)
    ux, uy = heads.isotonica(x, x + rng.normal(0, 0.2, 50))
    assert (np.diff(uy) >= -1e-12).all()


@pytest.mark.parametrize("metodo", ["afin", "inverso", "isotonico", "pendiente"])
def test_estiramientos_abren_predicciones_comprimidas(metodo):
    y = np.linspace(2.25, 3.75, 30)
    p = 3.0 + 0.4 * (y - 3.0)
    _, fn = heads.ajustar_estiramiento(metodo, p, y)
    assert np.ptp(fn(p)) > np.ptp(p)


def _datos():
    return synthetic.embeddings(n_vacas=40, dim=12, semilla=3)


def test_seleccion_anidada_mejora_a_la_media():
    E, y, vacas, fold = _datos()
    ev, tr = protocol.particion(fold, 0)
    pred, receta, info, puntajes = heads.seleccion_anidada(E, y, vacas, fold, tr, ev, BASES_RAPIDAS)
    assert receta[0] in BASES_RAPIDAS and receta[1] in heads.ESTIRAMIENTOS
    assert len(puntajes) == len(BASES_RAPIDAS) * len(heads.ESTIRAMIENTOS)
    mae = metrics.mae_vaca(vacas[ev], y[ev], pred)
    mae_media = metrics.mae_vaca(vacas[ev], y[ev], np.full(ev.sum(), y[tr].mean()))
    assert mae < mae_media


def test_el_pliegue_evaluado_no_influye_en_la_eleccion():
    """Cambiar las etiquetas del pliegue evaluado no debe cambiar ni la receta ni las predicciones."""
    E, y, vacas, fold = _datos()
    ev, tr = protocol.particion(fold, 1)
    a = heads.seleccion_anidada(E, y, vacas, fold, tr, ev, BASES_RAPIDAS)
    y2 = y.copy()
    y2[ev] = 5.0 - y2[ev]
    b = heads.seleccion_anidada(E, y2, vacas, fold, tr, ev, BASES_RAPIDAS)
    assert a[1] == b[1]
    assert np.allclose(a[0], b[0])


def test_mlp_corre_con_rejilla_minima():
    E, y, vacas, fold = _datos()
    ev, tr = protocol.particion(fold, 0)
    hp = {**heads.MLP_HP, "epocas_max": 5, "paciencia": 2}
    modelo = heads.modelo_mlp(rejilla=heads.MLP_REJILLA[:1], semillas=[0], hp_base=hp)
    pred, oof, info = modelo(E, y, vacas, fold, tr, ev)
    assert pred.shape == (ev.sum(),) and not np.isnan(oof).any()
    assert 1.0 <= pred.min() and pred.max() <= 5.0

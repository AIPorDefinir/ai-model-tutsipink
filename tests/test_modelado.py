"""Pruebas ligeras del código de modelado.

    .venv/bin/python -m pytest tests -q

Las pruebas que necesitan el dataset o los pesos del modelo final se saltan si no están.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.modelado import baselines, config, metricas
from src.modelado.red import RegresorBCS


def _hay_dataset():
    try:
        config.buscar_dataset()
        return True
    except FileNotFoundError:
        return False


def test_metricas_valores_conocidos():
    m = metricas.metricas([3.0, 3.0, 3.0, 3.0], [3.0, 3.25, 3.5, 2.0])
    assert m["mae"] == pytest.approx((0 + 0.25 + 0.5 + 1.0) / 4)
    assert m["rmse"] == pytest.approx(np.sqrt((0 + 0.0625 + 0.25 + 1.0) / 4))
    # Un error de exactamente 0.25 cuenta como dentro de ±0.25.
    assert m["dentro_025"] == pytest.approx(50.0)
    assert m["dentro_050"] == pytest.approx(75.0)


def test_agregar_por_vaca_promedia_fotos():
    fotos = pd.DataFrame({"id_vaca": ["1", "1", "2"], "fold": [0, 0, 1], "bcs": [3.0, 3.0, 2.5], "pred": [2.8, 3.2, 2.0]})
    v = metricas.agregar_por_vaca(fotos).set_index("id_vaca")
    assert v.loc["1", "pred"] == pytest.approx(3.0)
    assert v.loc["1", "n_fotos"] == 2
    assert v.loc["2", "pred"] == pytest.approx(2.0)


def _indice_sintetico(semilla=0):
    rng = np.random.default_rng(semilla)
    filas = []
    for v in range(30):
        bcs = rng.choice([2.5, 2.75, 3.0, 3.25, 3.5])
        for f in range(rng.integers(1, 5)):
            filas.append({"ruta": f"{v}/{f}.jpg", "id_vaca": str(v), "vista": "posterior", "fold": v % 5, "bcs_entrenamiento": bcs})
    indice = pd.DataFrame(filas)
    X = indice[["bcs_entrenamiento"]].to_numpy() + rng.normal(0, 0.1, (len(indice), 4))
    return indice, X


def test_ridge_no_usa_etiquetas_de_prueba():
    """Si el pliegue de prueba tiene etiquetas NaN, la búsqueda anidada debe funcionar igual."""
    indice, X = _indice_sintetico()
    pred_limpio, _ = baselines.ridge_foto(X, indice)
    for k in range(config.K):
        sucio = indice.copy()
        sucio.loc[sucio["fold"] == k, "bcs_entrenamiento"] = np.nan
        pred_sucio, _ = baselines.ridge_foto_pliegue(X, sucio, k)
        prueba = (indice["fold"] == k).to_numpy()
        assert np.allclose(pred_sucio, pred_limpio.loc[prueba, "pred"])


def test_tronco_mas_cola_igual_a_red_completa():
    torch.manual_seed(0)
    m = RegresorBCS("efficientnet_b0", n_etapas=2, pretrained=False).eval()
    torch.nn.init.normal_(m.cabeza[1].weight, std=0.01)
    x = torch.randn(2, 3, 128, 96)
    with torch.no_grad():
        completo = m.cabeza(m.base(x)).squeeze(1) + m.centro
        assert torch.allclose(m(x), completo, atol=1e-5)


def test_batchnorm_queda_fijo_al_entrenar():
    m = RegresorBCS("efficientnet_b0", pretrained=False).train()
    assert not m.base.training
    assert m.cabeza.training


@pytest.mark.skipif(not _hay_dataset(), reason="no está el dataset en data/")
def test_pliegues_separados_por_vaca():
    from src.modelado.datos import leer_indice

    indice = leer_indice()
    assert len(indice) == 325
    assert indice["id_vaca"].nunique() == 66
    assert (indice.groupby("id_vaca")["fold"].nunique() == 1).all()
    assert (indice.groupby("id_vaca")["bcs_entrenamiento"].nunique() == 1).all()
    assert set(indice["fold"]) == set(range(config.K))
    assert "2123" not in set(indice["id_vaca"])
    assert indice["vista"].isin(config.VISTAS).all()


@pytest.mark.skipif(not (config.ARTEFACTOS / "efficientnet_b0_todas.json").exists() or not _hay_dataset(), reason="faltan los pesos o el dataset")
def test_inferencia_en_una_foto():
    from src.modelado import inferir
    from src.modelado.datos import leer_indice

    ruta = config.buscar_dataset() / leer_indice()["ruta"].iloc[0]
    salida = inferir.main(["--imagen", str(ruta), "--json"])
    assert config.BCS_MIN <= salida["fotos"][0]["bcs"] <= config.BCS_MAX

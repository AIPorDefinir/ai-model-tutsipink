import numpy as np
import pandas as pd

from src.modeling import metrics


def test_redondeo_a_025_medios_hacia_arriba_y_recorte():
    p = np.array([2.37, 2.375, 3.12, 3.13, 1.2, 4.9])
    r = metrics.redondear_025(p, 2.25, 3.75)
    assert r.tolist() == [2.25, 2.5, 3.0, 3.25, 2.25, 3.75]


def test_redondeo_hace_mas_laxa_la_ventana():
    # error continuo 0.30 (> 0.25) pasa a error 0.25 tras redondear
    assert abs(metrics.redondear_025(3.30) - 3.0) > 0.25 - 1e-9
    assert abs(metrics.redondear_025(3.30) - 3.25) < 1e-9


def test_resumen_cuenta_vacas_y_no_fotos():
    fotos = pd.DataFrame({"id_vaca": ["a", "a", "a", "b"], "bcs": [3.0, 3.0, 3.0, 2.5], "pred": [3.1, 3.2, 3.6, 2.5]})
    v = metrics.por_vaca(fotos)
    assert len(v) == 2
    r = metrics.resumen(v["bcs"], v["pred"])
    assert r["n_vacas"] == 2 and r["vacas_025"] == 1  # vaca a: media 3.3, error 0.3
    assert np.isclose(r["mae"], (0.3 + 0.0) / 2)
    assert r["pct_050"] == 100.0


def test_borde_exacto_de_025_cuenta():
    r = metrics.resumen([3.0, 3.0], [3.25, 2.74])
    assert r["vacas_025"] == 1


def test_tabla_reporta_continua_y_redondeada():
    v = pd.DataFrame({"bcs": [3.0, 2.5], "pred": [3.30, 2.5], "bcs_min_train": 2.25, "bcs_max_train": 3.75})
    t = metrics.tabla(v)
    assert t["continua"]["vacas_025"] == 1
    assert t["redondeada_025"]["vacas_025"] == 2


def test_mediana_por_vaca():
    fotos = pd.DataFrame({"id_vaca": ["a"] * 3, "bcs": [3.0] * 3, "pred": [2.0, 3.0, 3.1]})
    assert metrics.por_vaca(fotos, "mediana")["pred"].iloc[0] == 3.0


def test_lectura_oficial_toma_la_salida_redondeada():
    salidas = {"valor_esperado": {"n_vacas": 4, "vacas_025": 2, "pct_025": 50.0, "mae": 0.3, "pct_050": 75.0,
                                  "vacas_025_redondeada": 3, "pct_025_redondeada": 75.0, "mae_redondeada": 0.25,
                                  "pct_050_redondeada": 100.0}}
    o = metrics.lectura_oficial(salidas, {"salida": "valor_esperado", "redondeada_025": True})
    assert o == {"salida": "valor_esperado", "redondeada_025": True, "n_vacas": 4, "vacas_025": 3,
                 "pct_025": 75.0, "mae": 0.25, "pct_050": 100.0}
    assert metrics.lectura_oficial(salidas, {"salida": "valor_esperado"})["vacas_025"] == 2

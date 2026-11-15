import numpy as np
import pandas as pd

from src.modeling import finetune


def test_pendiente_solo_si_mejora_estrictamente():
    y = np.linspace(2.25, 3.75, 30)
    j = np.arange(30) % 3
    comprimida = 3.0 + 0.4 * (y - 3.0)
    assert finetune.decidir_pendiente(comprimida, y, j)["usar"]
    assert not finetune.decidir_pendiente(y.copy(), y, j)["usar"]


def test_eleccion_lr_epoca_desempata_por_menos_epocas():
    tabla = [{"lr": 3e-5, "epoca": 5, "mae": 0.2}, {"lr": 1e-5, "epoca": 3, "mae": 0.2}, {"lr": 1e-5, "epoca": 9, "mae": 0.3}]
    assert finetune.elegir_lr_epoca(tabla) == {"lr": 1e-5, "epoca": 3, "mae": 0.2}


def test_combinar_partes_media_de_semillas_y_mediana_por_vaca():
    fotos = pd.DataFrame({"ruta": ["f1", "f2", "f3", "f4"], "id_vaca": ["a", "a", "a", "b"],
                          "bcs": [3.0, 3.0, 3.0, 2.5]})
    oof = {"id_vaca": ["x", "y", "z"], "pred": [3.0, 2.5, 3.5], "j": [0, 1, 2], "bcs": [3.0, 2.5, 3.5]}
    partes = [{"oof": oof, "eval": {"ruta": ["f1", "f2", "f3", "f4"], "pred": [2.8, 3.0, 3.6, 2.4]}},
              {"oof": oof, "eval": {"ruta": ["f4", "f3", "f2", "f1"], "pred": [2.6, 3.4, 3.0, 3.2]}}]
    v, d = finetune.combinar_partes(partes, fotos)
    assert not d["usar"]
    v = v.set_index("id_vaca")
    assert np.isclose(v.loc["a", "pred"], 3.0)  # mediana de (3.0, 3.0, 3.5)
    assert np.isclose(v.loc["b", "pred"], 2.5)

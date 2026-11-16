import numpy as np
import pytest

from src.modeling import config, protocol


@pytest.mark.parametrize("protocolo", config.PROTOCOLOS)
def test_cada_vaca_se_evalua_una_vez(protocolo):
    fold = np.repeat(np.arange(5), 7)
    evaluadas = np.zeros(fold.size, int)
    for k in range(5):
        ev, tr = protocol.particion(fold, k, protocolo)
        assert not (ev & tr).any()
        assert set(fold[ev]) == {protocol.pliegue_evaluado(k, protocolo)}
        assert protocol.pliegue_paro(k, protocolo) in set(fold[tr])
        evaluadas += ev
    assert (evaluadas == 1).all()


def test_protocolo_laboratorio_deja_fuera_el_pliegue_k():
    fold = np.arange(5)
    ev, tr = protocol.particion(fold, 2, "laboratorio")
    assert fold[ev].tolist() == [3]
    assert fold[tr].tolist() == [0, 1, 4]
    assert protocol.pliegue_paro(2, "laboratorio") == 4


def test_protocolo_cv5_usa_los_otros_cuatro():
    ev, tr = protocol.particion(np.arange(5), 2, "cv5")
    assert np.arange(5)[ev].tolist() == [2]
    assert tr.sum() == 4


def test_revisar_detecta_fuga():
    vacas = np.array(["a", "a", "b"])
    with pytest.raises(ValueError):
        protocol.revisar(vacas, np.array([True, False, False]), np.array([False, True, True]))

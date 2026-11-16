import re
import tokenize
from pathlib import Path

import numpy as np
import pytest

from src.modeling import config, synthetic

RAIZ = Path(__file__).resolve().parents[1]


def test_tablas_sinteticas_con_forma_del_dataset():
    vacas, indice = synthetic.tablas(n_vacas=25)
    assert set(config.COLUMNAS.values()) <= set(indice.columns) | {"en_entrenamiento"}
    assert sorted(vacas["fold"].unique()) == list(range(config.K))
    assert vacas.groupby("fold").size().min() >= 4
    assert (indice.groupby("id_vaca")["fold"].nunique() == 1).all()
    assert (indice.groupby("id_vaca")["usar_en_entrenamiento"].apply(lambda s: (s == "si").any())).all()


def test_escribir_jpgs(tmp_path):
    vacas, indice = synthetic.escribir(tmp_path, n_vacas=6)
    assert (tmp_path / "vacas.csv").is_file()
    assert all((tmp_path / r).is_file() for r in indice["ruta"])


@pytest.mark.parametrize("archivo", sorted((RAIZ / "src/modeling/configs").glob("*.yaml")))
def test_configuraciones_validas(archivo):
    cfg = config.cargar_config(archivo)
    assert cfg["tipo"] in {"cnn", "embeddings_regresion", "embeddings_clasificacion", "ajuste_fino"}
    assert cfg["nombre"] in config.MODELOS or cfg["nombre"] == "demo_sintetica"


def test_configuracion_por_nombre_corto():
    assert config.cargar_config("resnet50_vacas")["nombre"] == "resnet50_vacas"


def test_cinco_modelos_numerados():
    assert [t.split(":")[0] for t in config.MODELOS.values()] == [f"Modelo {i}" for i in range(1, 6)]


PROHIBIDAS = re.compile(r"\baccuracy\b|\bprecisi[oó]n\b", re.IGNORECASE)
CODIGOS = re.compile(r"\bM\d\d[a-z]?\b|\+R\b")


def _archivos():
    for p in list((RAIZ / "src/modeling").rglob("*")) + list((RAIZ / "src/notebooks/04-modeling").rglob("*")):
        if p.is_file() and p.suffix in {".py", ".yaml", ".md", ".ipynb"}:
            yield p


def test_sin_palabras_prohibidas():
    for p in _archivos():
        assert not PROHIBIDAS.search(p.read_text(encoding="utf-8")), p


def test_codigos_de_laboratorio_solo_en_el_anexo():
    for p in _archivos():
        texto = p.read_text(encoding="utf-8")
        if p.name == "README.md" and p.parent.name == "modeling":
            texto = texto.split("## Anexo")[0]
        assert not CODIGOS.search(texto), p


def test_codigo_sin_comentarios():
    for p in (RAIZ / "src/modeling").rglob("*.py"):
        with p.open(encoding="utf-8") as f:
            comentarios = [t for t in tokenize.generate_tokens(f.readline) if t.type == tokenize.COMMENT]
        assert not comentarios, (p, comentarios[0].start)
    for p in (RAIZ / "src/modeling/configs").glob("*.yaml"):
        assert "#" not in p.read_text(encoding="utf-8"), p


def test_modelo_final_es_valor_esperado_redondeado():
    cfg = config.cargar_config("clasificacion_bcs")
    assert cfg["lectura_oficial"] == {"salida": "valor_esperado", "redondeada_025": True}
    assert cfg["salidas"][0] == "valor_esperado" and "clase_mas_probable" in cfg["salidas"]


def test_lectura_oficial_debe_ser_una_salida(tmp_path):
    archivo = tmp_path / "x.yaml"
    archivo.write_text("nombre: x\ntipo: embeddings_clasificacion\nsalidas: [clase_mas_probable]\n"
                       "lectura_oficial: {salida: valor_esperado, redondeada_025: true}\n")
    with pytest.raises(ValueError, match="lectura oficial"):
        config.cargar_config(archivo)

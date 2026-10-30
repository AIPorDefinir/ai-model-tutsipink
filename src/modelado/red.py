"""EfficientNet preentrenada (timm) y transformaciones de las fotos.

Las fotos son verticales (3:4), así que no las recortamos a un cuadrado: se reducen completas
a ALTO x ANCHO para no perder la parte de arriba o de abajo de la vaca.
"""

import timm
import torch
from torch import nn
from torchvision.transforms import v2 as T

# Nombres de timm de las redes. Los pesos se descargan de Hugging Face sin credenciales.
REDES = {
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "efficientnet_b2": "efficientnet_b2.ra_in1k",
}

# Tamaño de entrada (alto, ancho) con proporción 3:4.
TAMANO = (384, 288)


def crear_red(red, pretrained=True):
    """Crea la red sin su capa de clasificación (devuelve el vector de características)."""
    return timm.create_model(REDES[red], pretrained=pretrained, num_classes=0)


def normalizacion(red):
    cfg = timm.get_pretrained_cfg(REDES[red])
    return T.Normalize(mean=list(cfg.mean), std=list(cfg.std))


def transform_eval(red, tamano=TAMANO):
    return T.Compose([
        T.ToImage(),
        T.Resize(tamano, antialias=True),
        T.ToDtype(torch.float32, scale=True),
        normalizacion(red),
    ])


def transform_entrenamiento(red, tamano=TAMANO):
    """Aumentos moderados: recorte aleatorio leve, giro horizontal, rotación pequeña y color.

    El giro horizontal convierte una lateral izquierda en una derecha, lo cual está bien porque
    la condición corporal no depende del lado.
    """
    return T.Compose([
        T.ToImage(),
        T.RandomResizedCrop(tamano, scale=(0.7, 1.0), ratio=(0.68, 0.82), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomRotation(8),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
        T.ToDtype(torch.float32, scale=True),
        normalizacion(red),
    ])


class RegresorBCS(nn.Module):
    """EfficientNet preentrenada más una cabeza lineal que predice el BCS.

    La red se divide en dos partes: el tronco (congelado, con los pesos preentrenados) y la cola
    (las últimas `n_etapas` etapas de bloques MBConv, la capa conv_head y la cabeza), que es lo
    que se ajusta. Así el tronco se calcula una sola vez por foto y el ajuste fino corre en
    minutos en CPU. Con n_etapas = 7 se ajusta la red completa.

    La cabeza predice la diferencia contra un BCS de referencia (la media del entrenamiento),
    así la salida inicial ya está cerca de la escala correcta.
    """

    def __init__(self, red="efficientnet_b0", n_etapas=2, pretrained=True, centro=3.0, dropout=0.2):
        super().__init__()
        self.red = red
        self.n_etapas = n_etapas
        self.base = crear_red(red, pretrained)
        self.cabeza = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.base.num_features, 1))
        nn.init.zeros_(self.cabeza[1].weight)
        nn.init.zeros_(self.cabeza[1].bias)
        self.register_buffer("centro", torch.tensor(float(centro)))

    def _corte(self):
        return len(self.base.blocks) - self.n_etapas

    def tronco(self, x):
        """Parte congelada: capa inicial y las primeras etapas de bloques."""
        b = self.base
        return b.blocks[: self._corte()](b.bn1(b.conv_stem(x)))

    def cola(self, z):
        """Últimas etapas, conv_head, pooling y cabeza lineal."""
        b = self.base
        z = b.bn2(b.conv_head(b.blocks[self._corte() :](z)))
        return self.cabeza(b.forward_head(z, pre_logits=True)).squeeze(1) + self.centro

    def parametros_cola(self):
        """Parámetros que se ajustan, en dos grupos: (etapas finales y conv_head, cabeza)."""
        b = self.base
        cola = [*b.blocks[self._corte() :].parameters(), *b.conv_head.parameters(), *b.bn2.parameters()]
        return cola, list(self.cabeza.parameters())

    def train(self, mode=True):
        # Las estadísticas de BatchNorm se quedan fijas (las preentrenadas): con lotes chicos y
        # pocas vacas, recalcularlas mete ruido. Solo el dropout de la cabeza cambia de modo.
        super().train(False)
        self.cabeza.train(mode)
        return self

    def forward(self, x):
        return self.cola(self.tronco(x))

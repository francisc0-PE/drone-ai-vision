"""Pruebas de geometría y emparejamiento sin modelos ni GPU."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "herramientas"))
from evaluar import a_720p, de_720p, emparejar, iou, tamano


def probar_iou():
    caja = (0, 0, 10, 10)
    assert iou(caja, caja) == 1
    assert iou(caja, (20, 20, 30, 30)) == 0
    assert iou(caja, (5, 0, 15, 10)) == 1 / 3


def probar_emparejamiento():
    primera, segunda = (0, 0, 10, 10), (6, 0, 16, 10)
    puente = (2, 0, 12, 10)
    cajas = [primera, segunda]
    assert emparejar([(primera, 0.5), (segunda, 0.7)], cajas, 1) == ({0, 1}, 0)
    assert emparejar([(primera, 0.8)] * 2, cajas, 0.5) == ({0}, 1)
    assert emparejar([(primera, 0.8)], [], 0.3) == (set(), 1)
    assert emparejar([(puente, 0.8)], cajas, 0.7) == (set(), 1)
    # El puente prefiere la primera, pero acepta la segunda si la primera ya se usó.
    assert emparejar([(puente, 0.5), (primera, 0.9)], cajas, 0.4) == ({0, 1}, 0)
    assert emparejar([(primera, 0.5), (puente, 0.9)], cajas, 0.4) == ({0}, 1)


def probar_720p():
    for ancho, alto, margen in ((1920, 1080, 0), (576, 1024, 437), (1280, 720, 0)):
        original = np.zeros((alto, ancho, 3), dtype=np.uint8)
        imagen, escala, dx, dy = a_720p(original)
        assert imagen.shape == (720, 1280, 3)
        assert escala == 720 / alto and (dx, dy) == (margen, 0)
        fin = dx + round(ancho * escala)
        assert np.all(imagen[:, :dx] == 114) and np.all(imagen[:, fin:] == 114)
        assert np.all(imagen[:, dx:fin] == 0)
        caja = (17, 23, ancho - 7, alto - 5)
        ajustada = [round(p * escala + d) for p, d in zip(caja, (dx, dy, dx, dy))]
        recuperada = de_720p(ajustada, escala, dx, dy)
        assert max(abs(a - b) for a, b in zip(caja, recuperada)) <= 1


def probar_tamanos():
    for area, esperado in ((49, "pequeña"), (50, "mediana"), (299, "mediana"),
                           (300, "mediana"), (301, "grande")):
        assert tamano((2, 1, area + 2, 2), 500, 20) == esperado


if __name__ == "__main__":
    probar_iou()
    probar_emparejamiento()
    probar_720p()
    probar_tamanos()
    print("Pruebas de evaluación superadas.")

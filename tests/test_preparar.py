"""Pruebas de conversión de cajas sin modelos ni GPU."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "herramientas"))
from preparar_granada import voc_a_yolo


def probar_cajas():
    normal = (0, 20, 5, 60, 25)
    sobresale = (1, -10, -5, 120, 55)
    degenerada = (0, 30, 5, 30, 25)
    estrecha = (1, 10, 5, 11, 25)
    plana = (0, 10, 5, 30, 6)
    esperada = (0, 0.4, 0.3, 0.4, 0.4)
    completa = (1, 0.5, 0.5, 1.0, 1.0)
    assert voc_a_yolo([normal], 100, 50) == ([esperada], 0)
    assert voc_a_yolo([sobresale], 100, 50) == ([completa], 0)
    for caja in (degenerada, estrecha, plana):
        assert voc_a_yolo([caja], 100, 50) == ([], 1)
    cajas = [normal, degenerada, sobresale, estrecha, plana]
    assert voc_a_yolo(cajas, 100, 50) == ([esperada, completa], 3)


if __name__ == "__main__":
    probar_cajas()
    print("Pruebas de conversión de cajas superadas.")

"""Pruebas de main: hilos de PyTorch según el dispositivo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import main


def probar_hilos_pytorch():
    assert main.hilos_pytorch("cpu") == cfg.HILOS_IA
    # Con GPU, PyTorch en CPU solo corre el oído: más hilos giran en vacío y gastan ~4 núcleos
    assert main.hilos_pytorch(0) == 1


if __name__ == "__main__":
    probar_hilos_pytorch()
    print("Pruebas de main OK")

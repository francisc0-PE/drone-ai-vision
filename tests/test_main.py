"""Pruebas de main: hilos de PyTorch y descripción del dispositivo."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import main


def probar_hilos_pytorch():
    assert main.hilos_pytorch("cpu") == cfg.HILOS_IA
    # Con GPU, PyTorch en CPU solo corre el oído: más hilos giran en vacío y gastan ~4 núcleos
    assert main.hilos_pytorch(0) == 1


def probar_dispositivo():
    assert main.describir_dispositivo("cpu") == "CPU"
    if cfg.HAY_CUDA:
        assert main.describir_dispositivo(0) == f"GPU 0 ({torch.cuda.get_device_name(0)})"
    assert main.describir_dispositivo(99) == "GPU 99 (no disponible)"  # No revienta al arrancar


if __name__ == "__main__":
    probar_hilos_pytorch()
    probar_dispositivo()
    print("Pruebas de main OK")

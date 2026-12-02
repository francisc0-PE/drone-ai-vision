"""Entrena el detector de armas (pistol, knife) con el dataset YOLO de preparar_granada.py."""

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--base", default="yolov8n.pt", help="pesos de partida")
    argumentos.add_argument("--imgsz", type=int, default=960)
    argumentos.add_argument("--epochs", type=int, default=60)
    argumentos.add_argument("--batch", type=int, default=16)
    argumentos.add_argument("--nombre", default="granada_v1")
    argumentos.add_argument("--fraccion", type=float, default=1.0, help="fracción del train a usar")
    opciones = argumentos.parse_args()
    datos = RAIZ / "dataset_entrenamiento" / "yolo" / "data.yaml"
    if not datos.is_file():
        sys.exit("Falta data.yaml: ejecuta primero herramientas/preparar_granada.py")

    import torch
    from ultralytics import YOLO

    modelo = YOLO(opciones.base)
    modelo.train(
        data=str(datos), imgsz=opciones.imgsz, epochs=opciones.epochs, batch=opciones.batch,
        fraction=opciones.fraccion, device=0 if torch.cuda.is_available() else "cpu",
        workers=2,  # En Windows, más workers suele colgar el dataloader
        project=str(RAIZ / "runs"), name=opciones.nombre, seed=0, patience=20, plots=True,
        # Las armas de Granada son grandes: el zoom 0.1x-1.9x y el mosaico fabrican armas pequeñas
        scale=0.9, mosaic=1.0, close_mosaic=10,
        fliplr=0.5, flipud=0.0, degrees=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    )
    print(f"Mejores pesos: {modelo.trainer.best}")


if __name__ == "__main__":
    principal()

"""
vision.py - Motores de inferencia (YOLO) y análisis de postura.

Tres motores independientes, cada uno con su propio tracker persistente:
  1. Postura   (obligatorio): personas + 17 keypoints.
  2. Gorras    (opcional):    objetos tipo gorra/sombrero.
  3. Armamento (opcional):    armas de fuego y armas blancas en un solo modelo.
Los modelos opcionales que no existan se desactivan sin detener el sistema.
"""

import sys
from pathlib import Path

from ultralytics import YOLO

import config as cfg


def cargar_modelo(ruta_modelo: str) -> YOLO:
    """Carga un modelo obligatorio (los pesos oficiales se descargan la primera vez)."""
    return YOLO(ruta_modelo)


def cargar_modelo_opcional(ruta_modelo: str, descripcion: str):
    """Carga un modelo auxiliar si existe; devuelve None para degradar sin detenerse."""
    if not Path(ruta_modelo).is_file():
        print(f"[AVISO] No se encontró '{ruta_modelo}': detección de {descripcion} desactivada.",
              file=sys.stderr)
        return None
    return YOLO(ruta_modelo)


def cargar_modelos():
    """Devuelve (postura, gorras, armamento); gorras y armamento pueden ser None."""
    return (
        cargar_modelo(cfg.MODELO_POSTURA),
        cargar_modelo_opcional(cfg.MODELO_GORRAS, "gorras"),
        cargar_modelo_opcional(cfg.MODELO_ARMAMENTO, "armamento"),
    )


def _rastrear(modelo: YOLO, frame, umbral: float, tamano: int):
    # track() con persist=True conserva los IDs entre frames y estabiliza las detecciones
    return modelo.track(
        frame,
        persist=True,
        conf=umbral,
        iou=cfg.UMBRAL_IOU,
        imgsz=tamano,
        device=cfg.DISPOSITIVO,
        quantize=cfg.PRECISION_INFERENCIA,  # 16 = FP16 (sustituye al obsoleto half=True)
        verbose=False,  # Evita imprimir por consola en cada frame (costoso)
    )[0]


def detectar_postura(modelo: YOLO, frame):
    return _rastrear(modelo, frame, cfg.UMBRAL_CONFIANZA_POSTURA, cfg.TAMANO_IMAGEN)


def detectar_gorras(modelo: YOLO, frame):
    return _rastrear(modelo, frame, cfg.UMBRAL_CONFIANZA_GORRAS, cfg.TAMANO_IMAGEN_AUX)


def detectar_armamento(modelo: YOLO, frame):
    return _rastrear(modelo, frame, cfg.UMBRAL_CONFIANZA_ARMAMENTO, cfg.TAMANO_IMAGEN_AUX)


def clasificar_armamento(nombre_clase: str):
    """'fuego', 'blanca' o None según los diccionarios estrictos de config."""
    nombre = nombre_clase.lower()
    if nombre in cfg.CLASES_ARMA_FUEGO:
        return "fuego"
    if nombre in cfg.CLASES_CUCHILLO:
        return "blanca"
    return None


def ids_personas(resultado) -> list:
    """ID de tracking de cada persona (None si el tracker aún no le asignó uno)."""
    if resultado.boxes.id is None:
        return [None] * len(resultado.boxes)
    return [int(i) for i in resultado.boxes.id.cpu().tolist()]


def es_amenaza_postura(pts, conf) -> bool:
    """Heurística: alguna muñeca (9, 10) por encima de la nariz (0).

    En imágenes el eje y crece hacia abajo, así que "más arriba" significa y menor.
    Se exige confianza mínima: un keypoint no detectado llega como (0, 0) y
    dispararía falsas alertas.
    """
    if conf[cfg.NARIZ] < cfg.UMBRAL_KEYPOINT:
        return False
    y_nariz = pts[cfg.NARIZ][1]
    return any(conf[m] >= cfg.UMBRAL_KEYPOINT and pts[m][1] < y_nariz for m in cfg.MUNECAS)


def evaluar_posturas(resultado) -> list:
    """Lista de bool (uno por persona, mismo orden que resultado.boxes)."""
    if resultado.keypoints is None or resultado.keypoints.xy.numel() == 0:
        return []
    puntos = resultado.keypoints.xy.cpu().numpy()        # (personas, 17, 2)
    confianzas = resultado.keypoints.conf.cpu().numpy()  # (personas, 17)
    return [es_amenaza_postura(p, c) for p, c in zip(puntos, confianzas)]

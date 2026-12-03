"""
vision.py - Motores de inferencia (YOLO) y análisis de postura.

Dos motores, en serie:
  1. Postura   (obligatorio): personas + 17 keypoints, con tracker persistente.
  2. Armamento (opcional):    armas de fuego y blancas, buscadas solo dentro del recorte de cada persona.
El modelo opcional que no exista se desactiva sin detener el sistema.
"""

import sys
from pathlib import Path

import numpy as np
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
    """Devuelve (postura, armamento); armamento puede ser None."""
    return (
        cargar_modelo(cfg.MODELO_POSTURA),
        cargar_modelo_opcional(cfg.MODELO_ARMAMENTO, "armamento"),
    )


def _precision(dispositivo):
    # FP16 solo tiene sentido en GPU; en CPU se fuerza FP32
    return None if dispositivo == "cpu" else cfg.PRECISION_INFERENCIA


def calentar(modelo_postura: YOLO, modelo_armamento, dispositivo=cfg.DISPOSITIVO) -> None:
    """Primera inferencia de cada modelo antes de arrancar el video: la primera siempre es lenta."""
    detectar_postura(modelo_postura, np.zeros((720, 1280, 3), np.uint8), dispositivo)
    if modelo_armamento is not None:
        modelo_armamento.predict(np.zeros((480, 480, 3), np.uint8), imgsz=cfg.TAMANO_IMAGEN_AUX,
                                 device=dispositivo, quantize=_precision(dispositivo), verbose=False)


def detectar_postura(modelo: YOLO, frame, dispositivo=cfg.DISPOSITIVO):
    # track() con persist=True conserva los IDs entre frames y estabiliza las detecciones
    return modelo.track(
        frame,
        persist=True,
        conf=cfg.UMBRAL_CONFIANZA_POSTURA,
        iou=cfg.UMBRAL_IOU,
        imgsz=cfg.TAMANO_IMAGEN,
        device=dispositivo,
        quantize=_precision(dispositivo),  # 16 = FP16 (sustituye al obsoleto half=True)
        verbose=False,  # Evita imprimir por consola en cada frame (costoso)
    )[0]


def detectar_armamento(modelo: YOLO, frame, resultado_pose, dispositivo=cfg.DISPOSITIVO) -> list:
    """Busca armas SOLO dentro de un recorte ampliado de cada persona detectada.

    Un arma vista a distancia ocupa pocos píxeles del frame completo; recortada a la persona y
    reescalada al imgsz del modelo, se ve mucho más grande (se parece a las fotos de entrenamiento).
    Un único predict() procesa todos los recortes en lote. Sin tracking: el ID del arma no se
    usa en la lógica. Devuelve [(xyxy, id_clase, confianza)] en coordenadas del frame completo.
    """
    cajas = resultado_pose.boxes.xyxy.cpu().numpy()
    if len(cajas) == 0:
        return []
    alto, ancho = frame.shape[:2]
    recortes, origenes, areas = [], [], []
    for x1, y1, x2, y2 in cajas[np.argsort(cajas[:, 1] - cajas[:, 3])][:cfg.MAX_RECORTES]:
        mx, my = (x2 - x1) * cfg.RECORTE_MARGEN, (y2 - y1) * cfg.RECORTE_MARGEN
        cx1, cy1 = max(int(x1 - mx), 0), max(int(y1 - my), 0)
        cx2, cy2 = min(int(x2 + mx), ancho), min(int(y2 + my), alto)
        if cx2 - cx1 < 2 or cy2 - cy1 < 2:
            continue
        recortes.append(frame[cy1:cy2, cx1:cx2])
        origenes.append((cx1, cy1))
        areas.append((x2 - x1) * (y2 - y1))
    if not recortes:
        return []
    resultados = modelo.predict(
        recortes,
        conf=cfg.UMBRAL_CONFIANZA_ARMAMENTO,
        iou=cfg.UMBRAL_IOU,
        imgsz=cfg.TAMANO_IMAGEN_AUX,
        device=dispositivo,
        quantize=_precision(dispositivo),
        verbose=False,
    )
    detecciones = []
    for resultado, (ox, oy), area_persona in zip(resultados, origenes, areas):
        for caja in resultado.boxes:
            x1, y1, x2, y2 = caja.xyxy[0].tolist()
            # Un arma nunca ocupa media persona: con el recorte el modelo "ve" la persona entera
            # como el objeto (bolsos, mochilas...), así que esas cajas gigantes se descartan
            if (x2 - x1) * (y2 - y1) > cfg.MAX_AREA_ARMA * area_persona:
                continue
            detecciones.append(((int(x1 + ox), int(y1 + oy), int(x2 + ox), int(y2 + oy)),
                                int(caja.cls[0]), float(caja.conf[0])))
    return detecciones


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

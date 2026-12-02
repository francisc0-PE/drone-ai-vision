"""Compara detecciones de armas con cajas etiquetadas en fotogramas originales."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2


RAIZ = Path(__file__).resolve().parents[1]
UMBRALES = (0.3, 0.4, 0.5, 0.6, 0.7)
TAMANOS = ("pequeña", "mediana", "grande")


def iou(a, b):
    """Calcula el área de intersección dividida por la unión."""
    ancho = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    alto = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    comun = ancho * alto
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - comun)
    return comun / union if union else 0.0


def emparejar(detecciones, cajas, umbral_iou):
    """Toma pares (xyxy, confianza) y devuelve índices acertados y sobrantes."""
    acertadas = set()
    for puntos, _ in sorted(detecciones, key=lambda par: par[1], reverse=True):
        candidatas = ((iou(puntos, caja), i) for i, caja in enumerate(cajas)
                      if i not in acertadas)
        solape, indice = max(candidatas, key=lambda par: par[0], default=(-1, None))
        if solape >= umbral_iou:
            acertadas.add(indice)
    return acertadas, len(detecciones) - len(acertadas)


def a_720p(img):
    """Centra la imagen a escala uniforme y rellena los márgenes con gris."""
    alto, ancho = img.shape[:2]
    escala = min(1280 / ancho, 720 / alto)
    ajustada = cv2.resize(img, None, fx=escala, fy=escala)
    alto, ancho = ajustada.shape[:2]
    dx, dy = (1280 - ancho) // 2, (720 - alto) // 2
    imagen = cv2.copyMakeBorder(ajustada, dy, 720 - alto - dy, dx, 1280 - ancho - dx,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return imagen, escala, dx, dy


def de_720p(xyxy, escala, dx, dy):
    """Devuelve la caja a píxeles enteros del original."""
    return tuple(round((p - margen) / escala) for p, margen in zip(xyxy, (dx, dy, dx, dy)))


def tamano(caja, ancho, alto):
    x1, y1, x2, y2 = caja
    fraccion = (x2 - x1) * (y2 - y1) / (ancho * alto)
    if fraccion < 0.005:
        return "pequeña"
    return "mediana" if fraccion <= 0.03 else "grande"


def cociente(aciertos, total):
    return f"{aciertos / total:.3f}" if total else "-"


def mostrar_tabla(fotogramas, totales, umbral_iou):
    formato = "{:>6} | {:>15} | {:>8} | {:>7} | {:>14} | {:>8} | {:>9} | {:>7} | {:>7} | {:>7}"
    print(formato.format("umbral", "fot.TP/FP/FN/TN", "prec.fot", "rec.fot", "cajas ok/total",
                         "rec.caja", "prec.caja", "rec.peq", "rec.med", "rec.gra"))
    total = sum(totales.values())
    for umbral in UMBRALES:
        matriz = Counter()
        por_tamano = Counter()
        sobrantes = 0
        for _, estado, cajas, tamanos, detecciones in fotogramas:
            positivas = [par for par in detecciones if par[1] >= umbral]
            matriz[estado, bool(positivas)] += 1
            indices, extras = emparejar(positivas, cajas, umbral_iou)
            sobrantes += extras
            por_tamano.update(tamanos[i] for i in indices)
        tp, fn = matriz["con_arma", True], matriz["con_arma", False]
        fp, tn = matriz["sin_arma", True], matriz["sin_arma", False]
        ok = sum(por_tamano.values())
        print(formato.format(umbral, f"{tp}/{fp}/{fn}/{tn}", cociente(tp, tp + fp),
                             cociente(tp, tp + fn), f"{ok}/{total}", cociente(ok, total),
                             cociente(ok, ok + sobrantes),
                             *(f"{por_tamano[t]}/{totales[t]}" for t in TAMANOS)))


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--modelo", required=True)
    argumentos.add_argument("--modo", choices=("completo", "recorte"), default="completo")
    argumentos.add_argument("--imgsz", type=int, default=640)
    argumentos.add_argument("--iou", type=float, default=0.3)
    argumentos.add_argument("--area-max", type=float, default=0.25)
    argumentos.add_argument("--sin-720p", action="store_true")
    argumentos.add_argument("--detalle", action="store_true")
    opciones = argumentos.parse_args()
    if opciones.imgsz <= 0 or not 0 <= opciones.iou <= 1 or not 0 <= opciones.area_max <= 1:
        argumentos.error("imgsz debe ser positivo e iou y area-max deben estar entre 0 y 1.")

    sys.path.insert(0, str(RAIZ))
    import config as cfg
    import vision
    from ultralytics import YOLO

    modelo = YOLO(opciones.modelo)
    nombres = modelo.names
    if opciones.modo == "recorte":
        postura = YOLO(cfg.MODELO_POSTURA)
        cfg.UMBRAL_CONFIANZA_ARMAMENTO = 0.1
        cfg.TAMANO_IMAGEN_AUX = opciones.imgsz
        cfg.MAX_AREA_ARMA = opciones.area_max

    carpeta = RAIZ / "dataset"
    manifiesto = json.loads((carpeta / "manifiesto.json").read_text(encoding="utf-8"))
    etiquetas = json.loads((carpeta / "etiquetas.json").read_text(encoding="utf-8"))
    estados, totales = Counter(), Counter()
    fotogramas = []
    for fila in manifiesto:
        archivo = fila["archivo"]
        etiqueta = etiquetas.get(archivo, {})
        estado = etiqueta.get("estado", "sin_etiqueta")
        estados[estado] += 1
        if estado not in ("con_arma", "sin_arma"):
            continue
        img = cv2.imread(str(carpeta / "fotogramas" / archivo))
        if img is None or img.shape[:2] != (fila["alto"], fila["ancho"]):
            raise SystemExit(f"Fotograma ilegible o dimensiones distintas del manifiesto: {archivo}")
        cajas = [c["xyxy"] for c in etiqueta["cajas"]]
        tamanos = [tamano(c, fila["ancho"], fila["alto"]) for c in cajas]
        totales.update(tamanos)
        if not opciones.sin_720p:
            img, escala, dx, dy = a_720p(img)
        if opciones.modo == "recorte":
            pose = postura.predict(img, conf=cfg.UMBRAL_CONFIANZA_POSTURA, imgsz=cfg.TAMANO_IMAGEN,
                                   device=cfg.DISPOSITIVO, verbose=False)[0]
            candidatas = vision.detectar_armamento(modelo, img, pose, cfg.DISPOSITIVO)
        else:
            resultado = modelo.predict(img, conf=0.1, imgsz=opciones.imgsz,
                                       device=cfg.DISPOSITIVO, verbose=False)[0]
            candidatas = ((c.xyxy[0].tolist(), int(c.cls[0]), float(c.conf[0]))
                          for c in resultado.boxes.cpu())
        detecciones = []
        for puntos, clase, confianza in candidatas:
            if vision.clasificar_armamento(nombres[clase]) is not None:
                if not opciones.sin_720p:
                    puntos = de_720p(puntos, escala, dx, dy)
                detecciones.append((puntos, confianza))
        fotogramas.append((archivo, estado, cajas, tamanos, detecciones))

    print(f"Modelo: {opciones.modelo} | modo: {opciones.modo} | imgsz: {opciones.imgsz} | "
          f"720p: {'no' if opciones.sin_720p else 'sí'} | IoU: {opciones.iou}")
    print(f"Fotogramas: con_arma={estados['con_arma']} sin_arma={estados['sin_arma']}")
    print(f"Omitidos: dudoso={estados['dudoso']} descartado={estados['descartado']} "
          f"sin_etiqueta={estados['sin_etiqueta']}")
    print("Cajas etiquetadas:", " ".join(f"{t}={totales[t]}" for t in TAMANOS))
    mostrar_tabla(fotogramas, totales, opciones.iou)
    if opciones.detalle:
        print("\narchivo estado nº_cajas_etiquetadas nº_detecciones(conf>=0.5) mejor_conf")
        for archivo, estado, cajas, _, detecciones in fotogramas:
            confianzas = [confianza for _, confianza in detecciones]
            print(archivo, estado, len(cajas), sum(c >= 0.5 for c in confianzas),
                  f"{max(confianzas):.3f}" if confianzas else "-")


if __name__ == "__main__":
    principal()

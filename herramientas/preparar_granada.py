"""Convierte el dataset de Granada (VOC) a formato YOLO para entrenar el detector de armas."""

import argparse
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from math import isfinite
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ORIGEN = RAIZ / "dataset_entrenamiento" / "granada"
DESTINO = RAIZ / "dataset_entrenamiento" / "yolo"
CLASES = {"pistol": 0, "knife": 1}
# (prefijo del nombre, carpeta de imágenes, carpeta de XML)
GRUPOS = (("pistola", "Pistol detection/Weapons", "Pistol detection/xmls"),
          ("cuchillo", "Knife_detection/Images", "Knife_detection/annotations"))
EXTENSIONES = (".jpg", ".jpeg", ".png")


def voc_a_yolo(cajas, ancho, alto):
    """Recorta las cajas y cuenta las que no alcanzan dos píxeles en cada eje."""
    if ancho <= 0 or alto <= 0:
        raise ValueError("Las dimensiones deben ser positivas.")

    lineas = []
    for clase, xmin, ymin, xmax, ymax in cajas:
        if not all(isfinite(p) for p in (xmin, ymin, xmax, ymax)):
            continue
        izquierda, derecha = max(0, xmin), min(ancho, xmax)
        arriba, abajo = max(0, ymin), min(alto, ymax)
        if derecha - izquierda < 2 or abajo - arriba < 2:
            continue
        lineas.append((clase, (izquierda + derecha) / (2 * ancho),
                       (arriba + abajo) / (2 * alto),
                       (derecha - izquierda) / ancho, (abajo - arriba) / alto))
    return lineas, len(cajas) - len(lineas)


def leer_xml(ruta):
    """Devuelve (cajas VOC en píxeles, objetos de otra clase, (ancho, alto) según el XML)."""
    texto = ruta.read_text(encoding="utf-8", errors="replace")
    # Unas anotaciones nunca declaran entidades: rechazarlas evita ataques XXE/"billion laughs"
    # sin añadir dependencias (los XML vienen de un tercero)
    if "<!DOCTYPE" in texto or "<!ENTITY" in texto:
        raise ValueError("XML con declaración de entidades")
    raiz = ET.fromstring(texto)
    cajas, otras = [], 0
    for objeto in raiz.findall("object"):
        clase = CLASES.get((objeto.findtext("name") or "").strip().lower())
        if clase is None:
            otras += 1
            continue
        caja = objeto.find("bndbox")
        cajas.append((clase, *(float(caja.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    tamano = (int(raiz.findtext("size/width")), int(raiz.findtext("size/height")))
    return cajas, otras, tamano


def enlazar(origen, destino):
    """Enlace duro (no duplica el disco); si no se puede, copia."""
    try:
        os.link(origen, destino)
    except OSError:
        shutil.copy2(origen, destino)


def cargar_grupo(prefijo, carpeta_imagenes, carpeta_xml, cuenta):
    """Lee un grupo: [(nombre seguro, ruta de la imagen, líneas YOLO)]."""
    import cv2

    elementos = []
    for xml in sorted((ORIGEN / carpeta_xml).glob("*.xml")):
        # Se empareja por nombre de archivo: la etiqueta <filename> del XML no es fiable
        imagen = next((p for e in EXTENSIONES if (p := ORIGEN / carpeta_imagenes / (xml.stem + e)).is_file()), None)
        if imagen is None:
            cuenta["omitida: sin imagen"] += 1
            continue
        try:
            cajas, otras, tamano_xml = leer_xml(xml)
        except (ET.ParseError, TypeError, ValueError):
            cuenta["omitida: XML corrupto"] += 1
            continue
        pixeles = cv2.imread(str(imagen))
        if pixeles is None:
            cuenta["omitida: imagen ilegible"] += 1
            continue
        alto, ancho = pixeles.shape[:2]
        cuenta["aviso: tamaño real distinto del XML"] += tamano_xml != (ancho, alto)
        cuenta["objetos de otra clase (ignorados)"] += otras
        lineas, descartadas = voc_a_yolo(cajas, ancho, alto)
        cuenta["cajas descartadas (<2 px o inválidas)"] += descartadas
        if not lineas:
            cuenta["omitida: sin cajas válidas"] += 1
            continue
        elementos.append((f"{prefijo}_{len(elementos) + 1:05d}", imagen, lineas))
    return elementos


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--val", type=float, default=0.1, help="fracción para validación")
    opciones = argumentos.parse_args()
    if not 0 < opciones.val < 1:
        argumentos.error("--val debe estar entre 0 y 1.")
    if not ORIGEN.is_dir():
        sys.exit(f"Falta {ORIGEN}: descarga primero el dataset de Granada.")
    if DESTINO.exists():
        # Solo se borra la carpeta que este mismo script genera
        if DESTINO.resolve() != (RAIZ / "dataset_entrenamiento" / "yolo").resolve():
            sys.exit("Ruta de destino inesperada: no se borra nada.")
        shutil.rmtree(DESTINO)

    cuenta = Counter()
    for prefijo, carpeta_imagenes, carpeta_xml in GRUPOS:
        elementos = cargar_grupo(prefijo, carpeta_imagenes, carpeta_xml, cuenta)
        random.Random(0).shuffle(elementos)
        n_val = max(1, round(len(elementos) * opciones.val))
        for i, (nombre, imagen, lineas) in enumerate(elementos):
            conjunto = "val" if i < n_val else "train"
            for tipo in ("images", "labels"):
                (DESTINO / tipo / conjunto).mkdir(parents=True, exist_ok=True)
            enlazar(imagen, DESTINO / "images" / conjunto / (nombre + imagen.suffix.lower()))
            texto = "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in lineas)
            (DESTINO / "labels" / conjunto / (nombre + ".txt")).write_text(texto, encoding="utf-8")
            cuenta[f"{prefijo} {conjunto}: imágenes"] += 1
            cuenta[f"{prefijo} {conjunto}: cajas"] += len(lineas)

    (DESTINO / "data.yaml").write_text(
        f"path: {DESTINO.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: pistol\n  1: knife\n", encoding="utf-8")
    for clave, valor in sorted(cuenta.items()):
        print(f"{clave}: {valor}")
    print(f"Listo: {DESTINO / 'data.yaml'}")


if __name__ == "__main__":
    principal()

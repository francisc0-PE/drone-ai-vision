"""Extrae fotogramas para la evaluación manual."""

import argparse
import json
import sys
from pathlib import Path

import cv2


RAIZ = Path(__file__).resolve().parents[1]


def indices_uniformes(total, n):
    """Reparte los índices entre los dos márgenes del 5 %."""
    margen = total // 20
    ultimo = total - 1 - margen
    cantidad = min(n, ultimo - margen + 1)
    if cantidad <= 0:
        return []
    if cantidad == 1:
        return [(margen + ultimo) // 2]
    return [margen + round(i * (ultimo - margen) / (cantidad - 1))
            for i in range(cantidad)]


def leer_fotograma(captura, video, indice):
    """Si falla el salto, vuelve a contar desde el inicio."""
    if captura.set(cv2.CAP_PROP_POS_FRAMES, indice):
        correcto, imagen = captura.read()
        if correcto:
            return imagen
    respaldo = cv2.VideoCapture(str(video))
    try:
        for _ in range(indice):
            if not respaldo.grab():
                return None
        correcto, imagen = respaldo.read()
        return imagen if correcto else None
    finally:
        respaldo.release()


def extraer(video, cantidad, carpeta, entradas):
    captura = cv2.VideoCapture(str(video))
    guardados = 0
    origen = video.relative_to(RAIZ / "videos").as_posix()
    try:
        total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
        if not captura.isOpened() or total <= 0:
            print(f"Aviso: no se pudo leer {origen}", file=sys.stderr)
            return 0
        for indice in indices_uniformes(total, cantidad):
            nombre = f"{video.stem}_f{indice:05d}.jpg"
            destino = carpeta / nombre
            if nombre in entradas and entradas[nombre]["video"] != origen:
                print(f"Aviso: nombre repetido {nombre} en {origen}", file=sys.stderr)
                continue
            if destino.exists():
                imagen = cv2.imread(str(destino))
            else:
                imagen = leer_fotograma(captura, video, indice)
                if imagen is not None:
                    correcto = cv2.imwrite(str(destino), imagen, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not correcto:
                        print(f"Aviso: no se pudo guardar {nombre}", file=sys.stderr)
                        continue
                    guardados += 1
            if imagen is None:
                print(f"Aviso: no se pudo leer {nombre}", file=sys.stderr)
                continue
            alto, ancho = imagen.shape[:2]
            entradas[nombre] = {
                "archivo": nombre, "video": origen, "indice": indice,
                "ancho": ancho, "alto": alto,
                "grupo": "armas" if video.parent.name == "armas" else "otros",
            }
    finally:
        captura.release()
    return guardados


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--armas", type=int, default=3)
    argumentos.add_argument("--otros", type=int, default=4)
    opciones = argumentos.parse_args()
    carpeta = RAIZ / "dataset" / "fotogramas"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta.parent / "manifiesto.json"
    anteriores = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else []
    entradas = {fila["archivo"]: fila for fila in anteriores}
    guardados = 0
    for grupo in ("armas", "peleas", "multitud"):
        directorio = RAIZ / "videos" / grupo
        if not directorio.is_dir():
            print(f"Aviso: falta {directorio}", file=sys.stderr)
            continue
        cantidad = opciones.armas if grupo == "armas" else opciones.otros
        for video in sorted(directorio.glob("*.mp4")):
            guardados += extraer(video, cantidad, carpeta, entradas)
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(list(entradas.values()), ensure_ascii=False, indent=2)
                        + "\n", encoding="utf-8")
    temporal.replace(ruta)
    print(f"Fotogramas guardados: {guardados}")


if __name__ == "__main__":
    principal()

"""Pruebas del dibujado: colores por gravedad, textos en pantalla y panel técnico."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import interfaz
from estado import MemoriaAmenazas

CAJAS = [(100, 100, 300, 500), (500, 100, 700, 500), (900, 100, 1100, 500)]


def resultado_falso(cajas):
    """Lo que el dibujado lee de un resultado de Ultralytics: cajas con clase y confianza, sin keypoints."""
    return SimpleNamespace(keypoints=None, boxes=[
        SimpleNamespace(xyxy=torch.tensor([caja], dtype=torch.float32), cls=torch.tensor([0.0]),
                        conf=torch.tensor([0.9])) for caja in cajas])


def hay_color(zona, color):
    return bool(np.all(zona == np.array(color, np.uint8), axis=-1).any())


def borde_izquierdo(frame, caja):
    """Franja sobre el lado izquierdo de la caja, a media altura (lejos de los rótulos)."""
    x1, y1, _, y2 = caja
    medio = (y1 + y2) // 2
    return frame[medio - 5:medio + 5, x1 - 4:x1 + 5]


def probar_textos_ascii():
    # Las fuentes de OpenCV no dibujan tildes ni eñes: saldrían como "??" en pantalla
    textos = {nombre: valor for nombre, valor in vars(cfg).items() if nombre.startswith("TEXTO_")}
    assert textos and all(valor.isascii() for valor in textos.values()), textos


def probar_colores_por_gravedad():
    memoria = MemoriaAmenazas()
    for _ in range(6):  # La persona 2 queda confirmada con arma de fuego
        memoria.avanzar_ronda()
        memoria.registrar_arma(2, cfg.ESTADO_ARMA_FUEGO)
    frame = np.zeros((720, 1280, 3), np.uint8)
    interfaz.dibujar_personas(frame, resultado_falso(CAJAS), {0: "person"}, [1, 2, 3],
                              [False, False, True], memoria)
    assert hay_color(borde_izquierdo(frame, CAJAS[0]), cfg.VERDE)     # Sin alertas
    assert hay_color(borde_izquierdo(frame, CAJAS[1]), cfg.ROJO)      # Arma de fuego confirmada
    assert hay_color(borde_izquierdo(frame, CAJAS[2]), cfg.AMARILLO)  # Manos alzadas: precaución


def probar_panel():
    frame = np.full((720, 1280, 3), 200, np.uint8)
    interfaz.dibujar_panel(frame, 30.0, 29.0, "GPU", nivel=0.1)
    assert frame[:60, :300].mean() < 200              # Video oscurecido bajo el texto
    assert not hay_color(frame[:80, :500], cfg.ROJO)  # Bajo el umbral, el medidor no alarma
    interfaz.dibujar_panel(frame, 30.0, 29.0, "GPU", nivel=0.9)
    assert hay_color(frame[:80, :500], cfg.ROJO)      # Sobre el umbral, en rojo
    assert (frame[200:] == 200).all()                 # El resto del video queda intacto
    interfaz.dibujar_panel(np.zeros((40, 64, 3), np.uint8), 30.0, 29.0, "CPU")  # Chico y sin oído


if __name__ == "__main__":
    probar_textos_ascii()
    probar_colores_por_gravedad()
    probar_panel()
    print("Pruebas de interfaz OK")

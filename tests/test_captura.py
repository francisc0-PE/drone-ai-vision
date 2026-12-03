"""Pruebas del lector en vivo sin cámara ni conexión de red."""

import io
import sys
import time
from contextlib import redirect_stderr
from pathlib import Path
from queue import Empty, Queue

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from captura import (LectorReciente, LectorTiempoReal, es_en_vivo, es_red, ocultar_credenciales,
                     reducir)


class CapturaFalsa:
    def __init__(self):
        self.datos = Queue()
        self.leidos = 0
        self.liberada = False

    def read(self):
        # Al solicitar el siguiente dato ya se publicó el anterior.
        self.leidos += 1
        try:
            dato = self.datos.get(timeout=0.4)
        except Empty:
            return False, None
        if isinstance(dato, Exception):
            raise dato
        return dato is not None, dato

    def release(self):
        assert not self.liberada
        self.liberada = True


def probar_fuentes():
    for prefijo in ("rtsp", "RTSP", "rtsps", "http", "https", "rtmp", "udp", "tcp"):
        fuente = prefijo + "://servidor/video"
        assert es_red(fuente) and es_en_vivo(fuente)
        assert ocultar_credenciales(fuente) == fuente
    for ruta in ("video.mp4", r"C:\v.mp4"):
        assert not es_red(ruta) and not es_en_vivo(ruta)
    assert es_en_vivo(0) and not es_red(0)
    assert ocultar_credenciales("rtsp://a:b@cam:554/v") == "rtsp://***@cam:554/v"


def probar_reciente():
    captura = CapturaFalsa()
    lector = LectorReciente(lambda: captura)
    try:
        for inicio in (0, 10, 20):
            for numero in range(inicio, inicio + 10):
                captura.datos.put(numero)
            limite = time.monotonic() + 3
            while captura.leidos < inicio + 11 and time.monotonic() < limite:
                time.sleep(0.002)
            assert lector.read() == (True, inicio + 9)
            assert lector.read(timeout=0) == (False, None)
    finally:
        lector.release()
    assert captura.liberada and not lector._hilo.is_alive()
    assert lector.read() == (False, None)


def probar_reconexion(fallo, falla_apertura):
    primera, segunda = CapturaFalsa(), CapturaFalsa()
    for dato in (*range(5), fallo):
        primera.datos.put(dato)
    segunda.datos.put(1000)
    aperturas = 0

    def abrir():
        nonlocal aperturas
        aperturas += 1
        if aperturas == 1:
            return primera
        if aperturas == 2 and falla_apertura:
            raise RuntimeError("Sin señal")
        return segunda

    mensajes = io.StringIO()
    with redirect_stderr(mensajes):
        lector = LectorReciente(abrir, espera_reconexion=0.01)
        try:
            limite = time.monotonic() + 3
            while time.monotonic() < limite:
                if lector.read(timeout=0.2) == (True, 1000):
                    break
            else:
                raise AssertionError("No llegó el fotograma tras la reconexión")
        finally:
            lector.release()
    assert aperturas == (3 if falla_apertura else 2)
    assert primera.liberada and segunda.liberada
    assert mensajes.getvalue().count("[AVISO]") == mensajes.getvalue().count("[INFO]") == 1


def probar_primera_apertura():
    def abrir():
        raise RuntimeError("Fallo inicial")

    try:
        LectorReciente(abrir)
    except RuntimeError as error:
        assert str(error) == "Fallo inicial"
    else:
        raise AssertionError("Se esperaba el error inicial")


def probar_sin_datos():
    captura = CapturaFalsa()
    lector = LectorReciente(lambda: captura)
    try:
        inicio = time.monotonic()
        assert lector.read(timeout=0.1) == (False, None)
        assert 0.08 <= time.monotonic() - inicio < 1.5
    finally:
        lector.release()
    assert not lector._hilo.is_alive() and captura.liberada


class ArchivoFalso:
    """Imita un cv2.VideoCapture de archivo: los fotogramas son los enteros 0..n-1."""

    def __init__(self, n, fps, tiempos=None):
        self.n, self.fps, self.pos, self.liberado = n, fps, 0, False
        # Marca de tiempo (s) de cada fotograma; por defecto, ritmo constante
        self.tiempos = tiempos if tiempos is not None else [i / (fps or 30) for i in range(n)]

    def get(self, propiedad):
        if propiedad == cv2.CAP_PROP_POS_MSEC:  # Marca del último fotograma leído
            return 1000 * self.tiempos[self.pos - 1] if self.pos else 0.0
        return self.fps

    def read(self):
        if self.pos >= self.n:
            return False, None
        self.pos += 1
        return True, self.pos - 1

    def release(self):
        self.liberado = True


class RelojFalso:
    """Reloj que solo avanza cuando el lector duerme (o cuando la prueba lo mueve)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def dormir(self, segundos):
        self.t += segundos


def lector_falso(n, fps, reloj):
    return LectorTiempoReal(ArchivoFalso(n, fps), 30, reloj, reloj.dormir)


def probar_tiempo_real():
    reloj = RelojFalso()
    lector = lector_falso(300, 30, reloj)
    assert [lector.read()[1] for _ in range(5)] == [0, 1, 2, 3, 4]
    assert abs(reloj.t - 4 / 30) < 1e-9
    reloj.t += 0.5  # El bucle se atrasó medio segundo: salta, nunca va en cámara lenta
    assert lector.read() == (True, 19) and lector.indice == 19
    assert lector.read()[1] == 20


def probar_fps_distintos():
    casos = ((60, [0, 2, 4], 30), (25, [0, 1, 2], 25), (29.97, [0, 1, 2], 29.97), (0, [0, 1, 2], 30))
    for fps, esperado, ritmo in casos:
        reloj = RelojFalso()
        lector = lector_falso(100, fps, reloj)
        assert [lector.read()[1] for _ in range(3)] == esperado, fps
        assert lector.fps == ritmo, fps


def probar_fps_variable():
    # Ritmo variable (VFR), típico de celulares: faltan fotogramas entre 0,2 s y 0,5 s
    reloj = RelojFalso()
    lector = LectorTiempoReal(ArchivoFalso(5, 10, [0.0, 0.1, 0.2, 0.5, 0.6]), 30, reloj, reloj.dormir)
    # Cada fotograma sale cuando marca su tiempo: el 2 se mantiene hasta que toca el 3 (imagen y sonido a la par)
    assert [lector.read()[1] for _ in range(7)] == [0, 1, 2, 2, 2, 3, 4]
    assert lector.read() == (False, None)
    # Marcas rotas (todas en 0): ritmo nominal, en vez de correr hasta el final de golpe
    reloj = RelojFalso()
    lector = LectorTiempoReal(ArchivoFalso(5, 10, [0.0] * 5), 30, reloj, reloj.dormir)
    assert [lector.read()[1] for _ in range(3)] == [0, 1, 2]


def probar_fin_y_desfase():
    reloj = RelojFalso()
    archivo = ArchivoFalso(2, 30)
    lector = LectorTiempoReal(archivo, 30, reloj, reloj.dormir)
    lector.iniciar(desfase=0.1)
    assert lector.read() == (True, 0) and abs(reloj.t - 0.1) < 1e-9
    assert lector.read() == (True, 1)
    assert lector.read() == (False, None)
    lector.release()
    assert archivo.liberado


def probar_reducir():
    casos = (((1080, 1920), (720, 1280)), ((2160, 3840), (720, 1280)),
             ((1080, 1440), (720, 960)), ((1920, 1080), (1280, 720)))
    for (alto, ancho), esperado in casos:
        assert reducir(np.zeros((alto, ancho, 3), np.uint8)).shape[:2] == esperado
    for forma in ((720, 1280, 3), (1280, 720, 3), (1024, 576, 3)):
        frame = np.zeros(forma, np.uint8)
        assert reducir(frame) is frame


if __name__ == "__main__":
    probar_fuentes()
    probar_reciente()
    probar_reconexion(None, False)
    probar_reconexion(RuntimeError("Error de lectura"), True)
    probar_primera_apertura()
    probar_sin_datos()
    probar_tiempo_real()
    probar_fps_distintos()
    probar_fps_variable()
    probar_fin_y_desfase()
    probar_reducir()
    print("Pruebas de captura OK")

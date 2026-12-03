"""Lectura de video: fotograma más reciente de una cámara o red, archivos a tiempo real y reducción a 720p."""

import os
import re
import sys
import threading
import time

# RTSP por TCP es más fiable que por UDP cuando se pierden paquetes.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2


PREFIJOS_RED = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://")


def es_red(fuente):
    return isinstance(fuente, str) and fuente.lower().startswith(PREFIJOS_RED)


def es_en_vivo(fuente):
    return isinstance(fuente, int) or es_red(fuente)


def ocultar_credenciales(fuente):
    if es_red(fuente):
        return re.sub(r"^([^:]+://)[^/?#]*@", r"\1***@", fuente, count=1)
    return str(fuente)


def reducir(frame, ancho=1280, alto=720):
    """Reduce el fotograma para que quepa en ancho×alto (o alto×ancho si es vertical); nunca amplía."""
    alto_frame, ancho_frame = frame.shape[:2]
    escala = min(1.0, ancho / max(alto_frame, ancho_frame), alto / min(alto_frame, ancho_frame))
    if escala >= 1.0:
        return frame
    return cv2.resize(frame, (round(ancho_frame * escala), round(alto_frame * escala)),
                      interpolation=cv2.INTER_AREA)


class LectorTiempoReal:
    """Lee un archivo al ritmo del reloj, como una cámara: entrega el fotograma que toca ahora y
    descarta los atrasados, así el video nunca va en cámara lenta aunque el bucle se retrase.

    "Lo que toca" lo decide la marca de tiempo de cada fotograma, no su número: en archivos de
    ritmo variable (VFR, típicos de celulares) la imagen sigue a la par del sonido.
    """

    def __init__(self, captura, fps_maximos=30, reloj=time.perf_counter, dormir=time.sleep):
        self._captura = captura
        fps = captura.get(cv2.CAP_PROP_FPS)
        self._fps_fuente = fps if fps > 0 else 30.0  # Algunos archivos no declaran sus FPS
        self.fps = min(self._fps_fuente, fps_maximos)
        self._reloj, self._dormir = reloj, dormir
        self._t0 = None
        self._tick = 0
        self._frame = None       # Último fotograma entregado
        self._pendiente = None   # Siguiente fotograma, leído por adelantado
        self._t_pendiente = None  # Su marca de tiempo (s)
        self._fin = False
        self.indice = -1

    def _leer_pendiente(self):
        """Lee por adelantado el siguiente fotograma y su marca de tiempo."""
        ok, frame = self._captura.read()
        if not ok:
            self._fin = True
            return
        t = self._captura.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        previo = self._t_pendiente
        if previo is not None and not t > previo:  # Marca ausente o rota: ritmo nominal
            t = previo + 1.0 / self._fps_fuente
        self._pendiente, self._t_pendiente = frame, t

    def iniciar(self, desfase=0.0):
        """Arranca el reloj del video; el desfase retrasa la imagen para igualar la latencia del audio."""
        self._t0 = self._reloj() + desfase

    def segundos(self):
        return 0.0 if self._t0 is None else self._reloj() - self._t0

    def read(self):
        if self._t0 is None:
            self.iniciar()
        siguiente = self._tick / self.fps
        espera = siguiente - self.segundos()
        if espera > 0:
            self._dormir(espera)
        t = max(self.segundos(), siguiente)  # Si el bucle va tarde, manda el reloj
        if self._pendiente is None and not self._fin:
            self._leer_pendiente()
        # Entrega el último fotograma cuya marca ya llegó y descarta los atrasados. Si el siguiente
        # aún no toca (hueco de un VFR), repite el anterior. El primero sale siempre.
        nuevo = False
        while self._pendiente is not None and (self._t_pendiente <= t + 1e-6 or self._frame is None):
            self._frame, self._pendiente = self._pendiente, None
            self.indice += 1
            nuevo = True
            if not self._fin:
                self._leer_pendiente()
        if not nuevo and self._pendiente is None:  # Fin del archivo
            return False, None
        self._tick = int(t * self.fps + 1e-6) + 1
        return True, self._frame

    def release(self):
        self._captura.release()


class LectorReciente:
    def __init__(self, abrir, espera_reconexion=2.0):
        self._abrir = abrir
        self._espera = espera_reconexion
        self._parar = threading.Event()
        self._condicion = threading.Condition()
        self._fotograma = None
        self._version = self._entregada = 0
        captura = self._abrir_captura()
        self._hilo = threading.Thread(target=self._leer, args=(captura,), daemon=True)
        self._hilo.start()

    def _abrir_captura(self):
        captura = self._abrir()
        try:
            captura.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass  # Hay capturas sin búfer configurable.
        return captura

    def _leer(self, captura):
        sin_senal = False
        try:
            while not self._parar.is_set():
                if captura is None:
                    if self._parar.wait(self._espera):
                        break
                    try:
                        captura = self._abrir_captura()
                    except Exception:
                        continue
                    continue
                try:
                    ok, fotograma = captura.read()
                except Exception:
                    ok, fotograma = False, None
                if self._parar.is_set():
                    break
                if not ok or fotograma is None:
                    if not sin_senal:
                        print("[AVISO] Se perdió la señal", file=sys.stderr)
                    sin_senal = True
                    captura.release()
                    captura = None
                    continue
                if sin_senal:
                    print("[INFO] Señal recuperada", file=sys.stderr)
                    sin_senal = False
                with self._condicion:
                    self._fotograma = fotograma
                    self._version += 1
                    self._condicion.notify_all()
        finally:
            if captura is not None:
                captura.release()

    def read(self, timeout=1.0):
        with self._condicion:
            self._condicion.wait_for(
                lambda: self._parar.is_set() or self._version != self._entregada, timeout)
            if self._parar.is_set() or self._version == self._entregada:
                return False, None
            self._entregada = self._version
            return True, self._fotograma

    def release(self):
        with self._condicion:
            self._parar.set()
            self._condicion.notify_all()
        # El hilo libera su captura al salir, sin competir con una lectura nativa bloqueada.
        self._hilo.join(timeout=2.0)

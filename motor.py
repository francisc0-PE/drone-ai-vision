"""
motor.py - IA en paralelo al video.

El video avanza al ritmo de la cámara y la IA al que le permita el equipo: MotorIA procesa siempre
el fotograma más reciente (descarta los que no alcanzó) y publica su último resultado.
"""

import threading
import time
from collections import deque


class MedidorFPS:
    """FPS reales en la última ventana de tiempo: estables, a diferencia de 1/dt."""

    def __init__(self, ventana=1.0, reloj=time.perf_counter):
        self._ventana, self._reloj = ventana, reloj
        self._marcas = deque()

    def marcar(self):
        ahora = self._reloj()
        self._marcas.append(ahora)
        while ahora - self._marcas[0] > self._ventana:
            self._marcas.popleft()

    @property
    def fps(self):
        if len(self._marcas) < 2 or self._marcas[-1] <= self._marcas[0]:
            return 0.0
        return (len(self._marcas) - 1) / (self._marcas[-1] - self._marcas[0])


class MotorIA:
    """Hilo de inferencia: toma el último dato enviado y publica (resultado, FPS de la IA)."""

    def __init__(self, procesar):
        self._procesar = procesar
        self._condicion = threading.Condition()
        self._pendiente = None
        self._hay_pendiente = False
        self._parar = False
        self._publicado = (None, 0.0)  # Una sola asignación: el hilo principal lo lee entero
        self._error = None
        self._hilo = threading.Thread(target=self._trabajar, daemon=True)
        self._hilo.start()

    def enviar(self, dato):
        """Deja el dato pendiente; si el anterior aún no se procesó, lo sustituye."""
        with self._condicion:
            self._pendiente, self._hay_pendiente = dato, True
            self._condicion.notify()

    def resultado(self):
        if self._error is not None:
            raise RuntimeError("El hilo de IA falló") from self._error
        return self._publicado

    def cerrar(self):
        with self._condicion:
            self._parar = True
            self._condicion.notify()
        self._hilo.join(timeout=2.0)

    def _trabajar(self):
        medidor = MedidorFPS()
        while True:
            with self._condicion:
                self._condicion.wait_for(lambda: self._parar or self._hay_pendiente)
                if self._parar:
                    return
                dato, self._pendiente, self._hay_pendiente = self._pendiente, None, False
            try:
                resultado = self._procesar(dato)  # Fuera del candado: enviar() nunca espera a la IA
            except Exception as error:  # Se entrega al hilo principal en resultado()
                self._error = error
                return
            medidor.marcar()
            self._publicado = (resultado, medidor.fps)

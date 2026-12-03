"""
oido.py - Oídos del dron: detecta disparos en el audio con YAMNet especializado.

Fuentes: la banda sonora de un archivo (extraída con ffmpeg y leída al ritmo del reloj del video)
o el micrófono en vivo. Un hilo analiza cada SEGUNDOS_ENTRE_ESCUCHAS los últimos 0,975 s.
Toda detección es un indicio para REVISIÓN HUMANA, no una conclusión.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import config as cfg
import yamnet

try:
    import sounddevice as sd
except (ImportError, OSError):  # Sin PortAudio la demo sigue, solo que sin sonido ni micrófono
    sd = None


def cargar_modelo(ruta=cfg.MODELO_OIDO):
    """YAMNet especializado en CLASES_DISPARO, o None (con aviso) si no se puede cargar."""
    try:
        return yamnet.cargar(ruta, list(cfg.CLASES_DISPARO))
    except (OSError, RuntimeError) as error:  # Los fallos de red son OSError
        print(f"[AVISO] Oído desactivado: no se pudo cargar YAMNet ({error})", file=sys.stderr)
        return None


def extraer_audio(ruta, frecuencia, canales):
    """Pista de audio en float32: (n,) si es mono, (n, canales) si no; None si no hay audio."""
    orden = ["ffmpeg", "-v", "error", "-nostdin",
             "-i", str(Path(ruta).resolve()),  # Ruta absoluta: nunca se confunde con una opción
             "-vn", "-ac", str(canales), "-ar", str(frecuencia), "-f", "f32le", "-"]
    try:
        salida = subprocess.run(orden, capture_output=True, check=True).stdout
    except FileNotFoundError:
        print("[AVISO] ffmpeg no está instalado (winget install Gyan.FFmpeg): video sin audio",
              file=sys.stderr)
        return None
    except subprocess.CalledProcessError:
        salida = b""
    if not salida:
        print(f"[AVISO] {Path(ruta).name} no tiene pista de audio: oído desactivado", file=sys.stderr)
        return None
    audio = np.frombuffer(salida, dtype=np.float32)
    return audio if canales == 1 else audio.reshape(-1, canales)


def ventana_en(onda, segundos):
    """Las últimas MUESTRAS_VENTANA muestras de `onda` (16 kHz) que terminan en `segundos`."""
    fin = min(max(int(segundos * yamnet.FRECUENCIA), 0), len(onda))
    trozo = onda[max(fin - yamnet.MUESTRAS_VENTANA, 0):fin]
    if len(trozo) == yamnet.MUESTRAS_VENTANA:
        return trozo
    return np.concatenate([np.zeros(yamnet.MUESTRAS_VENTANA - len(trozo), np.float32), trozo])


class Microfono:
    """Micrófono por defecto a 16 kHz mono; guarda siempre los últimos 0,975 s."""

    def __init__(self):
        self._bufer = np.zeros(yamnet.MUESTRAS_VENTANA, np.float32)
        self._candado = threading.Lock()
        self._stream = sd.InputStream(samplerate=yamnet.FRECUENCIA, channels=1, dtype="float32",
                                      callback=self._recibir)
        self._stream.start()

    def _recibir(self, datos, _frames, _tiempo, _estado):
        with self._candado:
            self._bufer = np.concatenate([self._bufer, datos[:, 0]])[-yamnet.MUESTRAS_VENTANA:]

    def ventana(self):
        with self._candado:
            return self._bufer.copy()

    def cerrar(self):
        self._stream.stop()
        self._stream.close()


def abrir_microfono():
    if sd is None:
        print("[AVISO] sounddevice no está disponible: oído sin micrófono", file=sys.stderr)
        return None
    try:
        return Microfono()
    except Exception as error:  # PortAudio lanza tipos distintos según el sistema
        print(f"[AVISO] No se pudo abrir el micrófono ({error}): oído desactivado", file=sys.stderr)
        return None


class Reproductor:
    """Reproduce un audio (n, canales) por los altavoces desde que se crea, trozo a trozo."""

    def __init__(self, audio, frecuencia):
        self._audio, self._posicion = audio, 0
        self._stream = sd.OutputStream(samplerate=frecuencia, channels=audio.shape[1],
                                       dtype="float32", latency="low", callback=self._llenar)
        self._stream.start()
        # Latencia de salida (s): el video se retrasa lo mismo para coincidir con el sonido
        self.latencia = self._stream.latency

    def _llenar(self, salida, frames, _tiempo, _estado):
        trozo = self._audio[self._posicion:self._posicion + frames]
        salida[:len(trozo)] = trozo
        salida[len(trozo):] = 0  # Terminado el audio, silencio
        self._posicion += frames

    def cerrar(self):
        self._stream.stop()
        self._stream.close()


def abrir_reproductor(audio, frecuencia):
    """Empieza a sonar en el acto (Reproductor) o devuelve None con un aviso si no hay altavoces."""
    if sd is None:
        print("[AVISO] sounddevice no está disponible: video sin sonido", file=sys.stderr)
        return None
    try:
        return Reproductor(audio, frecuencia)
    except Exception as error:  # PortAudio lanza tipos distintos según el sistema
        print(f"[AVISO] No se pudieron abrir los altavoces ({error}): video sin sonido",
              file=sys.stderr)
        return None


class Oido:
    """Hilo de escucha: puntúa la ventana de audio actual y decide si hubo un disparo.

    modelo(onda) -> (n_parches, n_clases); la puntuación es la mayor. Una ráfaga es un solo evento:
    tras avisar, durante SEGUNDOS_AVISO_DISPARO no se registra otro.
    """

    def __init__(self, modelo, ventana, reloj=time.monotonic):
        self._modelo, self._ventana, self._reloj = modelo, ventana, reloj
        self.nivel = None  # Última puntuación de disparo (None hasta el primer análisis)
        self._ultimo = None  # (instante, puntuación) del último evento
        self._silencio_hasta = float("-inf")  # Tras 'd': el disparo descartado aún suena en la ventana
        self._eventos = []
        self._candado = threading.Lock()
        self._parar = threading.Event()
        self._hilo = None

    def iniciar(self):
        self._hilo = threading.Thread(target=self._escuchar, daemon=True)
        self._hilo.start()

    def _escuchar(self):
        try:
            while not self._parar.wait(cfg.SEGUNDOS_ENTRE_ESCUCHAS):
                self.escuchar_una_vez()
        except Exception as error:  # El oído es secundario: si falla, la demo sigue
            print(f"[AVISO] El oído se detuvo: {error}", file=sys.stderr)
            self.nivel = None

    def escuchar_una_vez(self):
        puntuacion = float(np.max(self._modelo(self._ventana())))
        ahora = self._reloj()
        with self._candado:
            self.nivel = puntuacion
            if puntuacion >= cfg.UMBRAL_DISPARO and ahora >= self._silencio_hasta and (
                    self._ultimo is None or ahora - self._ultimo[0] >= cfg.SEGUNDOS_AVISO_DISPARO):
                self._ultimo = (ahora, puntuacion)
                self._eventos.append(puntuacion)

    def aviso(self):
        """Puntuación del último disparo mientras dura su aviso en pantalla; si no, None."""
        with self._candado:
            if self._ultimo is not None and self._reloj() - self._ultimo[0] < cfg.SEGUNDOS_AVISO_DISPARO:
                return self._ultimo[1]
            return None

    def sacar_eventos(self):
        """Disparos nuevos (sus puntuaciones), entregados una sola vez."""
        with self._candado:
            eventos, self._eventos = self._eventos, []
            return eventos

    def apagar_aviso(self):
        """Tecla 'd': quita el aviso. El disparo descartado sigue dentro de la ventana de 0,975 s
        un rato: hasta que salga no se registra otro, y después cualquier disparo nuevo avisa."""
        with self._candado:
            self._ultimo = None
            self._silencio_hasta = self._reloj() + yamnet.MUESTRAS_VENTANA / yamnet.FRECUENCIA

    def cerrar(self):
        self._parar.set()
        if self._hilo is not None:
            self._hilo.join(timeout=2.0)

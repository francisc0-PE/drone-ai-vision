"""Pruebas del oído sin micrófono ni altavoces: ventanas, decisión, audio de archivos y fallos."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oido
import yamnet


def directorio_temporal():
    if os.name == "nt":
        # El directorio de prueba debe heredar los permisos del entorno aislado de Windows.
        crear = os.mkdir
        with patch.object(os, "mkdir", lambda ruta, modo: crear(ruta)):
            return tempfile.TemporaryDirectory()
    return tempfile.TemporaryDirectory()


def probar_ventana():
    onda = np.arange(48000, dtype=np.float32)
    inicio = oido.ventana_en(onda, 0.0)
    assert inicio.shape == (15600,) and np.all(inicio == 0)
    media = oido.ventana_en(onda, 0.5)
    assert np.all(media[:7600] == 0) and np.all(media[7600:] == onda[:8000])
    assert np.all(oido.ventana_en(onda, 2.0) == onda[16400:32000])
    assert np.all(oido.ventana_en(onda, 9.0) == onda[-15600:])  # Pasado el final: lo último que sonó
    assert oido.ventana_en(onda, -0.1).shape == (15600,)       # Durante el desfase inicial


def probar_decision():
    puntuaciones = iter([0.1, 0.5, 0.6, 0.2, 0.9, 0.95, 0.95])
    instantes = iter([0.0, 1.0, 2.0, 3.5, 4.5, 4.6, 5.6])
    ahora = [0.0]
    escucha = oido.Oido(lambda _onda: np.array([[next(puntuaciones), 0.0]]),
                        lambda: np.zeros(15600, np.float32), lambda: ahora[0])

    def paso():
        ahora[0] = next(instantes)
        escucha.escuchar_una_vez()

    assert escucha.nivel is None and escucha.aviso() is None
    paso()
    assert escucha.nivel == 0.1 and escucha.aviso() is None
    paso()
    assert escucha.aviso() == 0.5                       # Primer evento
    paso()
    paso()
    assert escucha.aviso() == 0.5                       # 0,6 no es evento: llegó dentro de los 3 s
    paso()
    assert escucha.sacar_eventos() == [0.5, 0.9] and escucha.sacar_eventos() == []
    escucha.apagar_aviso()                               # Tecla 'd' (en t = 4,5)
    assert escucha.aviso() is None
    paso()
    # El mismo disparo sigue dentro de la ventana de 0,975 s: no se registra dos veces
    assert escucha.sacar_eventos() == [] and escucha.aviso() is None
    paso()
    assert escucha.sacar_eventos() == [0.95]            # Pasada la ventana, un disparo nuevo avisa (sin esperar 3 s)


def probar_extraer_audio():
    if shutil.which("ffmpeg") is None:
        print("[AVISO] ffmpeg no está en el PATH: se salta probar_extraer_audio")
        return
    with directorio_temporal() as temporal:
        tono, mudo = Path(temporal) / "tono.wav", Path(temporal) / "mudo.mp4"
        for argumentos, salida in ((["-f", "lavfi", "-i", "sine=frequency=440:duration=1"], tono),
                                   (["-f", "lavfi", "-i", "color=c=black:s=64x64:d=1", "-an"], mudo)):
            subprocess.run(["ffmpeg", "-v", "error", "-y", *argumentos, str(salida)], check=True)
        onda = oido.extraer_audio(tono, 16000, 1)
        assert onda.dtype == np.float32 and onda.ndim == 1 and abs(len(onda) - 16000) < 200
        assert 0.05 < np.sqrt(np.mean(onda ** 2)) < 1.0  # Hay señal, no silencio
        estereo = oido.extraer_audio(tono, 48000, 2)
        assert estereo.ndim == 2 and estereo.shape[1] == 2
        assert oido.extraer_audio(mudo, 16000, 1) is None  # Video sin pista de audio


def probar_sin_dispositivos():
    class SdRoto:
        class PortAudioError(Exception):
            pass

        def InputStream(*_args, **_kwargs):
            raise SdRoto.PortAudioError("sin dispositivo")

        OutputStream = InputStream

    class StreamQueNoArranca:  # Se abre, pero falla al arrancar (dispositivo ocupado o desconectado)
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("no arranca")

        def close(self):
            pass

    class SdSinArranque:
        InputStream = OutputStream = StreamQueNoArranca

    for sustituto in (SdRoto, SdSinArranque, None):  # PortAudio falla, o sounddevice ni cargó
        with patch.object(oido, "sd", sustituto):
            assert oido.abrir_microfono() is None
            assert oido.abrir_reproductor(np.zeros((10, 2), np.float32), 48000) is None


def probar_sin_pesos():
    with directorio_temporal() as temporal:
        with patch.object(yamnet, "URL", "http://127.0.0.1:9/yamnet.h5"):  # Sin internet
            assert oido.cargar_modelo(Path(temporal) / "no_existe.h5") is None
        assert list(Path(temporal).iterdir()) == []  # No deja descargas a medias


if __name__ == "__main__":
    probar_ventana()
    probar_decision()
    probar_extraer_audio()
    probar_sin_dispositivos()
    probar_sin_pesos()
    print("Pruebas del oido OK")

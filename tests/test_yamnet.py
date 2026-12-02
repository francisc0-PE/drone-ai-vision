"""Pruebas de YAMNet en PyTorch: espectrograma, pesos alterados y clases conocidas."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import yamnet

RUTA = RAIZ / "modelos" / "yamnet.h5"
CLASES_DISPARO = [421, 422, 423, 424]


def directorio_temporal():
    if os.name == "nt":
        # El directorio de prueba debe heredar los permisos del entorno aislado de Windows.
        crear = os.mkdir
        with patch.object(os, "mkdir", lambda ruta, modo: crear(ruta)):
            return tempfile.TemporaryDirectory()
    return tempfile.TemporaryDirectory()


def probar_espectrograma():
    parches = yamnet.espectrograma(np.zeros(15600, np.float32))
    assert parches.shape == (1, 96, 64) and parches.dtype == np.float32
    assert np.allclose(parches, np.log(0.001))
    assert yamnet.espectrograma(np.zeros(48000, np.float32)).shape == (5, 96, 64)


def probar_sha_incorrecto():
    with directorio_temporal() as temporal:
        falso = Path(temporal) / "yamnet.h5"
        falso.write_bytes(b"no es yamnet")
        try:
            yamnet.cargar(falso)
        except RuntimeError as error:
            assert "SHA-256" in str(error)
        else:
            raise AssertionError("aceptó pesos alterados")
        assert falso.exists()  # Un archivo que ya estaba no se borra; solo una descarga nueva


def probar_clases_conocidas(modelo):
    """Mismas comprobaciones que yamnet_test.py de Google: la clase esperada entre las 10 primeras."""
    t = np.arange(48000) / 16000
    casos = ((np.zeros(48000), 494),                                      # Silence
             (np.random.default_rng(51773).uniform(-1, 1, 48000), 514),   # White noise
             (np.sin(2 * np.pi * 440 * t), 495))                          # Sine wave
    for onda, clase in casos:
        media = modelo(onda.astype(np.float32)).mean(axis=0)
        assert clase in np.argsort(media)[-10:], (clase, np.argsort(media)[-10:])


def probar_especializado(completo):
    onda = np.random.default_rng(1).uniform(-1, 1, 32000).astype(np.float32)
    disparos = yamnet.cargar(RUTA, CLASES_DISPARO)
    assert np.allclose(disparos(onda), completo(onda)[:, CLASES_DISPARO], atol=1e-6)


if __name__ == "__main__":
    probar_espectrograma()
    probar_sha_incorrecto()
    if RUTA.is_file():
        completo = yamnet.cargar(RUTA)
        probar_clases_conocidas(completo)
        probar_especializado(completo)
    else:
        print(f"[AVISO] Falta {RUTA}: se saltan las pruebas que usan los pesos")
    print("Pruebas de YAMNet OK")

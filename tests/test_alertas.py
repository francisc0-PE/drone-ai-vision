"""Pruebas de escalada, descarte y registro local de alertas."""

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from alertas import RegistroAlertas
from estado import MemoriaAmenazas


def probar_memoria():
    memoria = MemoriaAmenazas()
    blanca, fuego = cfg.ESTADO_ARMA_BLANCA, cfg.ESTADO_ARMA_FUEGO

    def contacto(persona, estado, rondas):
        for _ in range(rondas):
            memoria.avanzar_ronda()
            memoria.registrar_arma(persona, estado)

    assert memoria.descartar() == []
    contacto(1, blanca, 5)
    assert memoria.sacar_eventos() == []
    contacto(1, blanca, 1)
    assert memoria.sacar_eventos() == [{"id_persona": 1, "estado": blanca, "ronda": 6}]
    assert memoria.sacar_eventos() == []
    contacto(1, blanca, 3)
    assert memoria.sacar_eventos() == []
    contacto(1, fuego, 6)
    assert memoria.sacar_eventos() == [{"id_persona": 1, "estado": fuego, "ronda": 15}]
    contacto(1, blanca, 6)
    assert memoria.sacar_eventos() == []
    assert memoria.alerta_global_activa
    assert memoria.descartar() == [(1, fuego)]
    assert memoria.estado_de(1) is None and not memoria.alerta_global_activa
    contacto(1, fuego, 20)
    assert memoria.sacar_eventos() == [] and memoria.barras_evidencia(1) == []
    contacto(2, blanca, 6)
    assert memoria.sacar_eventos() == [{"id_persona": 2, "estado": blanca, "ronda": 47}]
    assert memoria.estado_de(1) is None


def probar_tirador():
    memoria, fuego = MemoriaAmenazas(), cfg.ESTADO_ARMA_FUEGO
    memoria.avanzar_ronda()
    memoria.registrar_arma(1, cfg.ESTADO_ARMA_BLANCA)
    assert memoria.probable_tirador([1, 2]) is None          # Un cuchillo no dispara
    memoria.registrar_arma(2, fuego)
    assert memoria.probable_tirador([1, 2]) == 2             # La sostiene ahora
    assert memoria.probable_tirador([1, None]) is None       # Quien la sostiene no está a la vista
    for _ in range(3):
        memoria.avanzar_ronda()                              # La suelta: le queda la evidencia
    memoria.registrar_arma(3, fuego)
    assert memoria.probable_tirador([2, 3]) == 3             # Sostenerla pesa más que la evidencia
    assert memoria.probable_tirador([2]) == 2                # Solo con evidencia también cuenta
    for _ in range(6):
        memoria.avanzar_ronda()
        memoria.registrar_arma(4, fuego)
    memoria.registrar_arma(3, fuego)
    assert memoria.estado_de(4) == fuego and memoria.probable_tirador([3, 4]) == 4  # Confirmada gana


def probar_tirador_entre_confirmadas():
    memoria, fuego = MemoriaAmenazas(), cfg.ESTADO_ARMA_FUEGO
    for _ in range(8):  # A (7): confirmada con más evidencia, pero soltó el arma
        memoria.avanzar_ronda()
        memoria.registrar_arma(7, fuego)
    for _ in range(6):  # B (8): confirmada y con el arma en la mano ahora
        memoria.avanzar_ronda()
        memoria.registrar_arma(8, fuego)
    assert memoria.probable_tirador([7, 8]) == 8 and memoria.probable_tirador([8, 7]) == 8


def probar_tirador_tras_descarte():
    memoria, fuego = MemoriaAmenazas(), cfg.ESTADO_ARMA_FUEGO
    for _ in range(6):
        memoria.avanzar_ronda()
        memoria.registrar_arma(4, fuego)
    memoria.descartar()                      # 'd' tras el primer disparo
    for _ in range(6):                       # Otra persona confirmada: vuelve la alerta global
        memoria.avanzar_ronda()
        memoria.registrar_arma(6, fuego)
    memoria.registrar_arma(4, fuego)         # La 4 sigue con el arma en la mano
    assert memoria.probable_tirador([4]) == 4  # Un segundo disparo la vuelve a señalar
    assert memoria.estado_de(4) is None        # Pero su descarte se respeta: no vuelve a rojo


def probar_registro():
    if os.name == "nt":
        # El directorio de prueba debe heredar los permisos del entorno aislado de Windows.
        crear = os.mkdir
        with patch.object(os, "mkdir", lambda ruta, modo: crear(ruta)):
            directorio = tempfile.TemporaryDirectory()
    else:
        directorio = tempfile.TemporaryDirectory()
    with directorio as temporal:
        carpeta = Path(temporal) / "alertas"
        registro = RegistroAlertas(carpeta)
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        primera = registro.registrar("confirmada", 7, cfg.ESTADO_ARMA_BLANCA, "cámara", 6, frame)
        segunda = registro.registrar("descartada", 7, cfg.ESTADO_ARMA_BLANCA, "cámara", 8)
        lineas = (carpeta / "alertas.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lineas) == 2 and "cámara" in lineas[0]
        assert [json.loads(linea) for linea in lineas] == [primera, segunda]
        fecha = datetime.fromisoformat(primera["fecha"])
        assert fecha.utcoffset() is not None
        nombre = f"{fecha:%Y%m%d_%H%M%S}_001_confirmada_id7.jpg"
        assert primera == {"fecha": primera["fecha"], "evento": "confirmada", "id_persona": 7,
                           "estado": cfg.ESTADO_ARMA_BLANCA, "fuente": "cámara",
                           "fotograma": 6, "captura": nombre}
        imagen = cv2.imread(str(carpeta / "capturas" / nombre))
        assert imagen is not None and imagen.shape == frame.shape
        assert segunda["evento"] == "descartada" and segunda["captura"] is None
        tercera = registro.registrar("disparo", None, cfg.ESTADO_DISPARO, "robo.mp4", 120, frame)
        assert tercera["evento"] == "disparo" and tercera["id_persona"] is None
        assert tercera["estado"] == "DISPARO" and tercera["captura"].endswith("_003_disparo_idNA.jpg")
        assert (carpeta / "capturas" / tercera["captura"]).is_file()


if __name__ == "__main__":
    probar_memoria()
    probar_tirador()
    probar_tirador_entre_confirmadas()
    probar_tirador_tras_descarte()
    probar_registro()
    print("Pruebas de alertas OK")

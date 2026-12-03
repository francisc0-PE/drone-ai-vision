"""Registro local de alertas para revisión humana."""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2


class RegistroAlertas:
    def __init__(self, carpeta):
        self._carpeta = Path(carpeta)
        self._capturas = self._carpeta / "capturas"
        self._capturas.mkdir(parents=True, exist_ok=True)
        self._contador = 0

    def registrar(self, evento, id_persona, estado, fuente, fotograma, frame=None):
        """Guarda la captura opcional y añade la alerta al registro de la sesión."""
        if evento not in ("confirmada", "descartada", "disparo"):
            raise ValueError(f"Evento de alerta desconocido: {evento}")
        ahora = datetime.now().astimezone()
        self._contador += 1
        captura = None
        if frame is not None:
            identificador = id_persona if id_persona is not None else "NA"
            nombre = f"{ahora:%Y%m%d_%H%M%S}_{self._contador:03d}_{evento}_id{identificador}.jpg"
            try:
                if cv2.imwrite(str(self._capturas / nombre), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    captura = nombre
                else:
                    print(f"[AVISO] No se pudo guardar {nombre}", file=sys.stderr)
            except (cv2.error, OSError) as error:
                print(f"[AVISO] No se pudo guardar {nombre}: {error}", file=sys.stderr)

        datos = {"fecha": ahora.isoformat(timespec="seconds"), "evento": evento,
                 "id_persona": id_persona, "estado": estado, "fuente": str(fuente),
                 "fotograma": int(fotograma), "captura": captura}
        try:
            with (self._carpeta / "alertas.jsonl").open("a", encoding="utf-8") as archivo:
                archivo.write(json.dumps(datos, ensure_ascii=False) + "\n")
                archivo.flush()
                os.fsync(archivo.fileno())
        except OSError as error:
            print(f"[AVISO] No se pudo guardar la alerta: {error}", file=sys.stderr)
            return None
        return datos

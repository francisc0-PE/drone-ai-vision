"""Sirve el etiquetador local de fotogramas."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import unquote


CARPETA = Path(__file__).resolve().parents[1] / "dataset"
PAGINA = Path(__file__).with_suffix(".html")
CERROJO = Lock()


def validar_etiqueta(dato, manifiesto):
    """Comprueba el estado y las cajas en píxeles del original."""
    if not isinstance(dato, dict):
        raise ValueError("Se esperaba un objeto.")
    fila = next((f for f in manifiesto if f["archivo"] == dato.get("archivo")), None)
    if fila is None:
        raise ValueError("El archivo no figura en el manifiesto.")
    estado = dato.get("estado")
    cajas = dato.get("cajas")
    if estado not in ("con_arma", "sin_arma", "dudoso", "descartado"):
        raise ValueError("Estado desconocido.")
    if not isinstance(cajas, list):
        raise ValueError("Las cajas deben ser una lista.")
    if (estado == "con_arma") != bool(cajas):
        raise ValueError("Con arma exige al menos una caja y los demás estados, ninguna.")
    limpias = []
    for caja in cajas:
        if not isinstance(caja, dict) or caja.get("clase") not in ("pistola", "cuchillo"):
            raise ValueError("Clase de caja desconocida.")
        puntos = caja.get("xyxy")
        if (not isinstance(puntos, list) or len(puntos) != 4
                or any(type(p) is not int for p in puntos)):
            raise ValueError("Cada caja necesita cuatro coordenadas enteras.")
        x1, y1, x2, y2 = puntos
        if not (0 <= x1 < x2 <= fila["ancho"] and 0 <= y1 < y2 <= fila["alto"]):
            raise ValueError("Caja invertida, vacía o fuera del fotograma.")
        limpias.append({"clase": caja["clase"], "xyxy": puntos.copy()})
    return {"estado": estado, "cajas": limpias}


def leer_manifiesto():
    return json.loads((CARPETA / "manifiesto.json").read_text(encoding="utf-8"))


def leer_etiquetas():
    try:
        return json.loads((CARPETA / "etiquetas.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def guardar(archivo, etiqueta):
    with CERROJO:
        etiquetas = leer_etiquetas()
        etiquetas[archivo] = etiqueta
        with NamedTemporaryFile("w", encoding="utf-8", dir=CARPETA, delete=False) as temporal:
            json.dump(etiquetas, temporal, ensure_ascii=False, indent=2)
            temporal.write("\n")
        os.replace(temporal.name, CARPETA / "etiquetas.json")


class Peticiones(BaseHTTPRequestHandler):
    def responder(self, contenido, tipo, codigo=200):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(contenido)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(contenido)

    def enviar_json(self, dato, codigo=200):
        self.responder(json.dumps(dato, ensure_ascii=False).encode(), "application/json", codigo)

    def do_GET(self):
        ruta = self.path.partition("?")[0]
        try:
            if ruta == "/":
                self.responder(PAGINA.read_bytes(), "text/html; charset=utf-8")
            elif ruta == "/api/datos":
                self.enviar_json({"manifiesto": leer_manifiesto(), "etiquetas": leer_etiquetas()})
            elif ruta.startswith("/img/"):
                nombre = unquote(ruta[5:])
                if (not nombre.lower().endswith(".jpg") or Path(nombre).name != nombre
                        or any(p in nombre for p in ("/", "\\", "..", ":", "\x00"))
                        or not any(f["archivo"] == nombre for f in leer_manifiesto())):
                    self.send_error(404)
                    return
                self.responder((CARPETA / "fotogramas" / nombre).read_bytes(), "image/jpeg")
            else:
                self.send_error(404)
        except FileNotFoundError:
            self.enviar_json({"error": "Falta el archivo solicitado."}, 404)
        except (OSError, ValueError):
            self.enviar_json({"error": "No se pudieron leer los datos."}, 500)

    def do_POST(self):
        if self.path != "/api/etiqueta":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.enviar_json({"error": "Se esperaba contenido JSON."}, 400)
            return
        try:
            longitud = int(self.headers.get("Content-Length", 0))
            if not 0 < longitud <= 1_000_000:
                raise ValueError("Tamaño de etiqueta no válido.")
            dato = json.loads(self.rfile.read(longitud))
            etiqueta = validar_etiqueta(dato, leer_manifiesto())
        except ValueError as error:
            self.enviar_json({"error": str(error)}, 400)
            return
        except OSError:
            self.enviar_json({"error": "No se pudo leer el manifiesto."}, 500)
            return
        try:
            guardar(dato["archivo"], etiqueta)
        except (OSError, ValueError):
            self.enviar_json({"error": "No se pudieron guardar las etiquetas."}, 500)
            return
        self.enviar_json(etiqueta)


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--puerto", type=int, default=8765)
    opciones = argumentos.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", opciones.puerto), Peticiones) as servidor:
        print(f"http://127.0.0.1:{servidor.server_port}", flush=True)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    principal()

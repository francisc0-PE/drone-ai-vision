"""
main.py - Orquestador del sistema de vigilancia para drones (Edge Computing).

Arquitectura (módulos desacoplados):
    config.py  -> constantes, clases, umbrales y colores.
    vision.py  -> carga de los 3 modelos YOLO y ejecución de .track().
    estado.py  -> memoria de amenazas y Matriz de Escalada.
    interfaz.py-> dibujado con OpenCV (cajas, esqueletos, semáforo).
    main.py    -> captura de video, hilos, cruce espacial persona-objeto y bucle principal.

Flujo por frame:
    1. Captura del frame limpio.
    2. Inferencia en paralelo (3 hilos): Postura, Gorras, Armamento.
    3. Cruce espacial: cada objeto se asigna a la persona con mayor solape.
    4. La evidencia alimenta estado.py; interfaz.py dibuja el resultado.
    5. Limitador de FPS, ventana en tiempo real y salida limpia con 'q'.
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

import config as cfg
import estado
import interfaz
import vision


# ------------------------------------------------------------------ Captura
def preparar_carpetas() -> None:
    """Crea la estructura de carpetas de videos si no existe."""
    for carpeta in cfg.CARPETAS_VIDEO:
        os.makedirs(carpeta, exist_ok=True)


def resolver_ruta_video(preferida: str, respaldo: str) -> str:
    """Devuelve la ruta preferida si existe; si no, el respaldo (con aviso)."""
    if Path(preferida).is_file():
        return preferida
    print(f"[AVISO] No se encontró '{preferida}': usando '{respaldo}'.", file=sys.stderr)
    return respaldo


def abrir_video(ruta: str) -> cv2.VideoCapture:
    """Abre el video local y falla de forma explícita si no existe o no se puede decodificar."""
    if not Path(ruta).is_file():
        raise FileNotFoundError(f"No se encontró el video: {ruta}")
    captura = cv2.VideoCapture(ruta)
    if not captura.isOpened():
        raise RuntimeError(f"OpenCV no pudo abrir el video: {ruta}")
    return captura


# ------------------------------------------------------------------ Cruce espacial
def encontrar_portador(caja_objeto, resultado_personas):
    """Índice de la ÚNICA persona dueña del objeto, o None si no toca a nadie.

    Asociación exclusiva: se elige un solo ganador por objeto, ordenando candidatos por
      1) mayor área de intersección con el objeto;
      2) en empate, centro de la persona más cercano al centro del objeto.
    Así, en un forcejeo con cajas solapadas, el arma no se reparte entre varias personas.
    """
    ox1, oy1, ox2, oy2 = caja_objeto
    cx_obj, cy_obj = (ox1 + ox2) / 2, (oy1 + oy2) / 2
    mejor, mejor_clave = None, None
    for i, (px1, py1, px2, py2) in enumerate(resultado_personas.boxes.xyxy.cpu().tolist()):
        ancho = min(ox2, px2) - max(ox1, px1)
        alto = min(oy2, py2) - max(oy1, py1)
        if ancho <= 0 or alto <= 0:
            continue
        distancia = (((px1 + px2) / 2 - cx_obj) ** 2 + ((py1 + py2) / 2 - cy_obj) ** 2) ** 0.5
        clave = (-(ancho * alto), distancia)  # menor clave = mejor candidato
        if mejor_clave is None or clave < mejor_clave:
            mejor, mejor_clave = i, clave
    return mejor


def encontrar_portador_munecas(caja_arma, resultado_pose):
    """Índice de la persona cuyas muñecas (9 y 10) están más cerca del arma, o None.

    Distancia = de la muñeca al rectángulo del arma (0 si está dentro), normalizada por la
    altura de la persona para que no dependa de la distancia al dron. Si la mejor muñeca
    supera DISTANCIA_MAX_MUNECA_ARMA, el arma queda sin dueño. Solo se usan muñecas con
    confianza >= UMBRAL_KEYPOINT. Un único ganador por arma: no hay contagio entre personas.
    """
    if resultado_pose.keypoints is None or resultado_pose.keypoints.xy.numel() == 0:
        return None
    ox1, oy1, ox2, oy2 = caja_arma
    puntos = resultado_pose.keypoints.xy.cpu().numpy()        # (personas, 17, 2)
    confianzas = resultado_pose.keypoints.conf.cpu().numpy()  # (personas, 17)
    cajas = resultado_pose.boxes.xyxy.cpu().numpy()

    mejor, mejor_dist = None, cfg.DISTANCIA_MAX_MUNECA_ARMA
    for i, (pts, conf) in enumerate(zip(puntos, confianzas)):
        altura = max(float(cajas[i][3] - cajas[i][1]), 1.0)
        for m in cfg.MUNECAS:
            if conf[m] < cfg.UMBRAL_KEYPOINT:
                continue
            x, y = pts[m]
            dx = max(ox1 - x, 0.0, x - ox2)
            dy = max(oy1 - y, 0.0, y - oy2)
            distancia = ((dx * dx + dy * dy) ** 0.5) / altura
            if distancia <= mejor_dist:
                mejor, mejor_dist = i, distancia
    return mejor


def _id_portador(xyxy, resultado_pose, ids):
    """ID de tracking de la persona que porta el objeto (por solape de cajas), o None."""
    portador = encontrar_portador(xyxy, resultado_pose)
    return ids[portador] if portador is not None else None


def procesar_gorras(resultado_gorras, nombres: dict, resultado_pose, ids: list) -> list:
    """Acumula evidencia de gorra en su portador y devuelve lo que debe dibujarse."""
    detecciones = []
    for caja in resultado_gorras.boxes:
        nombre = nombres[int(caja.cls[0])]
        if nombre.lower() not in cfg.CLASES_GORRA:
            continue
        confianza = float(caja.conf[0])
        xyxy = tuple(map(int, caja.xyxy[0].tolist()))
        id_persona = _id_portador(xyxy, resultado_pose, ids)
        if id_persona is not None:
            estado.registrar_gorra(id_persona, confianza)
        detecciones.append((xyxy, nombre, confianza))
    return detecciones


def procesar_armamento(resultado_armamento, nombres: dict, resultado_pose, ids: list) -> list:
    """Clasifica cada detección (fuego/blanca), acumula evidencia y devuelve lo que se dibuja."""
    detecciones = []
    for caja in resultado_armamento.boxes:
        nombre = nombres[int(caja.cls[0])]
        if cfg.DEPURAR_CLASES:
            print(f"Armamento detectado: {nombre}")  # Nombre exacto que arroja el modelo
        tipo = vision.clasificar_armamento(nombre)
        if tipo is None:
            continue
        confianza = float(caja.conf[0])
        xyxy = tuple(map(int, caja.xyxy[0].tolist()))
        id_track = int(caja.id[0]) if caja.id is not None else None
        estado.notificar_arma_en_escena()  # Mantiene viva la alerta global, tenga dueño o no
        # El dueño se decide en cada detección por cercanía de muñecas, sin depender del ID
        # del arma (que el tracker pierde con la oclusión de un forcejeo)
        portador = encontrar_portador_munecas(xyxy, resultado_pose)
        id_persona = ids[portador] if portador is not None else None
        if id_persona is not None:
            if tipo == "fuego":
                estado.registrar_arma_fuego(id_persona, confianza)
            else:
                estado.registrar_cuchillo(id_persona, confianza)
        detecciones.append((xyxy, nombre, confianza, tipo, id_track))
    return detecciones


# ------------------------------------------------------------------ Bucle principal
def main() -> int:
    preparar_carpetas()
    modelo_postura, modelo_gorras, modelo_armamento = vision.cargar_modelos()
    try:
        captura = abrir_video(resolver_ruta_video(cfg.RUTA_VIDEO, cfg.RUTA_VIDEO_RESPALDO))
    except (FileNotFoundError, RuntimeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1

    try:
        # Un hilo por motor: PyTorch libera el GIL durante la inferencia en GPU,
        # así que los modelos pueden solaparse en lugar de ejecutarse en serie.
        with ThreadPoolExecutor(max_workers=cfg.NUM_HILOS) as pool:
            duracion_frame = 1.0 / cfg.FPS_MAXIMOS
            tiempo_previo = time.time()
            frame_count = 0
            # Últimas detecciones auxiliares: se redibujan en los fotogramas de descanso
            gorras, armamento = [], []
            while True:
                inicio_frame = time.time()
                ok, frame = captura.read()
                if not ok:  # Fin del video
                    break

                # Postura/tracking corre en cada fotograma; los auxiliares solo cada N
                f_postura = pool.submit(vision.detectar_postura, modelo_postura, frame)
                inferir_aux = frame_count % cfg.SALTO_FOTOGRAMAS == 0
                f_gorras = (pool.submit(vision.detectar_gorras, modelo_gorras, frame)
                            if inferir_aux and modelo_gorras is not None else None)
                f_armamento = (pool.submit(vision.detectar_armamento, modelo_armamento, frame)
                               if inferir_aux and modelo_armamento is not None else None)

                # .result() espera a cada hilo y propaga sus excepciones al hilo principal
                resultado_pose = f_postura.result()
                ids = vision.ids_personas(resultado_pose)
                posturas = vision.evaluar_posturas(resultado_pose)

                # La evidencia se acumula solo con inferencia nueva (reutilizar cajas no la infla)
                if inferir_aux:
                    estado.avanzar_ronda()  # Decae la evidencia que dejó de recibirse
                if f_gorras:
                    gorras = procesar_gorras(f_gorras.result(), modelo_gorras.names,
                                             resultado_pose, ids)
                if f_armamento:
                    armamento = procesar_armamento(f_armamento.result(), modelo_armamento.names,
                                                   resultado_pose, ids)
                frame_count += 1

                frame = interfaz.dibujar_gorras(frame, gorras)
                frame = interfaz.dibujar_armamento(frame, armamento)
                frame = interfaz.dibujar_personas(frame, resultado_pose,
                                                  modelo_postura.names, ids, posturas)
                frame = interfaz.dibujar_esqueletos(frame, resultado_pose, ids, posturas)

                # Limitador: duerme el tiempo sobrante para no superar FPS_MAXIMOS
                sobrante = duracion_frame - (time.time() - inicio_frame)
                if sobrante > 0:
                    time.sleep(sobrante)

                # FPS reales (incluyen la espera) = 1 / tiempo entre frames consecutivos
                tiempo_actual = time.time()
                fps = 1.0 / max(tiempo_actual - tiempo_previo, 1e-6)
                tiempo_previo = tiempo_actual
                frame = interfaz.dibujar_fps(frame, fps)

                cv2.imshow(cfg.NOMBRE_VENTANA, frame)
                # waitKey(1) cede tiempo a la GUI; 'q' = salida limpia
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Liberación de recursos garantizada incluso ante excepciones
        captura.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

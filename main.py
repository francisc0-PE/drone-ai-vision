"""
main.py - Orquestador del sistema de vigilancia para drones (Edge Computing).

Arquitectura (módulos desacoplados):
    config.py  -> constantes, clases, umbrales y colores.
    vision.py  -> carga de los 2 modelos YOLO y ejecución de .track().
    estado.py  -> MemoriaAmenazas: matriz de escalada, evidencia, decaimiento y alerta global.
    interfaz.py-> dibujado con OpenCV (cajas, esqueletos, semáforo).
    main.py    -> argumentos, captura de video, hilos, cruce espacial y bucle principal.

Uso:
    python main.py                          # webcam, dispositivo autodetectado
    python main.py --video clip.mp4 --device cpu

Flujo por frame:
    1. Captura del frame limpio.
    2. Inferencia en paralelo (2 hilos): Postura y Armamento.
    3. Cruce espacial: cada arma se asigna a la persona con la muñeca más cercana.
    4. La evidencia alimenta a MemoriaAmenazas; interfaz.py dibuja el resultado.
    5. Limitador de FPS, ventana en tiempo real y salida limpia con 'q'.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

import config as cfg
import interfaz
import vision
from estado import MemoriaAmenazas


# ------------------------------------------------------------------ Argumentos
def _fuente_video(valor: str):
    """'0', '1'... -> índice de cámara (int); cualquier otro texto -> ruta de archivo."""
    return int(valor) if valor.isdigit() else valor


def _dispositivo(valor: str):
    """'cpu' -> 'cpu'; '0', '1'... -> índice de GPU (int)."""
    if valor.lower() == "cpu":
        return "cpu"
    if valor.isdigit():
        return int(valor)
    raise argparse.ArgumentTypeError("use 'cpu' o el índice de la GPU (p. ej. 0)")


def leer_argumentos(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vigilancia con dron: YOLO-Pose + detección de armas.")
    parser.add_argument("--video", type=_fuente_video, default=cfg.RUTA_VIDEO,
                        help="ruta de un video, o 0 para la webcam (por defecto: %(default)s)")
    parser.add_argument("--device", type=_dispositivo, default=cfg.DISPOSITIVO,
                        help="'cpu' o índice de GPU, p. ej. 0 (por defecto: autodetección = %(default)s)")
    return parser.parse_args(argv)


# ------------------------------------------------------------------ Captura
def preparar_carpetas() -> None:
    """Crea la estructura de carpetas de videos si no existe."""
    for carpeta in cfg.CARPETAS_VIDEO:
        os.makedirs(carpeta, exist_ok=True)


def resolver_fuente(fuente, respaldo: str):
    """Una cámara (int) se usa tal cual; un archivo inexistente cae al respaldo (con aviso)."""
    if isinstance(fuente, int) or Path(fuente).is_file():
        return fuente
    print(f"[AVISO] No se encontró '{fuente}': usando '{respaldo}'.", file=sys.stderr)
    return respaldo


def abrir_video(fuente) -> cv2.VideoCapture:
    """Abre una cámara o un video local y falla de forma explícita si no se puede abrir."""
    if isinstance(fuente, str) and not Path(fuente).is_file():
        raise FileNotFoundError(f"No se encontró el video: {fuente}")
    captura = cv2.VideoCapture(fuente)
    if not captura.isOpened():
        raise RuntimeError(f"OpenCV no pudo abrir la fuente de video: {fuente}")
    return captura


# ------------------------------------------------------------------ Cruce espacial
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


def procesar_armamento(resultado_armamento, nombres: dict, resultado_pose, ids: list,
                       memoria: MemoriaAmenazas) -> list:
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
        memoria.notificar_arma_en_escena()  # Mantiene viva la alerta global, tenga dueño o no
        # El dueño se decide en cada detección por cercanía de muñecas, sin depender del ID
        # del arma (que el tracker pierde con la oclusión de un forcejeo)
        portador = encontrar_portador_munecas(xyxy, resultado_pose)
        id_persona = ids[portador] if portador is not None else None
        if id_persona is not None:
            memoria.registrar_arma(id_persona, cfg.ESTADO_POR_TIPO_ARMA[tipo])
        detecciones.append((xyxy, nombre, confianza, tipo, id_track))
    return detecciones


# ------------------------------------------------------------------ Bucle principal
def main(argv=None) -> int:
    args = leer_argumentos(argv)
    preparar_carpetas()
    modelo_postura, modelo_armamento = vision.cargar_modelos()
    try:
        captura = abrir_video(resolver_fuente(args.video, cfg.RUTA_VIDEO_RESPALDO))
    except (FileNotFoundError, RuntimeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    memoria = MemoriaAmenazas()
    print(f"[INFO] Dispositivo: {args.device}")

    try:
        # Un hilo por motor: PyTorch libera el GIL durante la inferencia en GPU,
        # así que los modelos pueden solaparse en lugar de ejecutarse en serie.
        with ThreadPoolExecutor(max_workers=cfg.NUM_HILOS) as pool:
            duracion_frame = 1.0 / cfg.FPS_MAXIMOS
            tiempo_previo = time.time()
            frame_count = 0
            # Últimas detecciones de armamento: se redibujan en los fotogramas de descanso
            armamento = []
            while True:
                inicio_frame = time.time()
                ok, frame = captura.read()
                if not ok:  # Fin del video o cámara desconectada
                    break

                # Postura/tracking corre en cada fotograma; armamento solo cada N
                f_postura = pool.submit(vision.detectar_postura, modelo_postura, frame, args.device)
                inferir_aux = frame_count % cfg.SALTO_FOTOGRAMAS == 0
                f_armamento = (pool.submit(vision.detectar_armamento, modelo_armamento, frame,
                                           args.device)
                               if inferir_aux and modelo_armamento is not None else None)

                # .result() espera a cada hilo y propaga sus excepciones al hilo principal
                resultado_pose = f_postura.result()
                ids = vision.ids_personas(resultado_pose)
                posturas = vision.evaluar_posturas(resultado_pose)

                # La evidencia se acumula solo con inferencia nueva (reutilizar cajas no la infla)
                if inferir_aux:
                    memoria.avanzar_ronda()  # Decae la evidencia que dejó de recibirse
                if f_armamento:
                    armamento = procesar_armamento(f_armamento.result(), modelo_armamento.names,
                                                   resultado_pose, ids, memoria)
                frame_count += 1

                frame = interfaz.dibujar_armamento(frame, armamento)
                frame = interfaz.dibujar_personas(frame, resultado_pose, modelo_postura.names,
                                                  ids, posturas, memoria)
                frame = interfaz.dibujar_esqueletos(frame, resultado_pose, ids, posturas, memoria)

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

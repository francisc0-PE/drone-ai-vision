"""
main.py - Orquestador del sistema de vigilancia para drones (Edge Computing).

Arquitectura (módulos desacoplados):
    config.py  -> constantes, clases, umbrales y colores.
    captura.py -> cámara/red (último fotograma) o archivo a tiempo real; reducción a 720p.
    vision.py  -> carga de los 2 modelos YOLO; postura con .track(), armas sobre recortes de persona.
    motor.py   -> hilo de IA en paralelo al video y medidor de FPS.
    yamnet.py  -> YAMNet (Google) en PyTorch con sus pesos oficiales.
    oido.py    -> oído: banda sonora o micrófono, sonido de la demo y detección de disparos.
    estado.py  -> MemoriaAmenazas: matriz de escalada, evidencia, decaimiento y alerta global.
    interfaz.py-> dibujado con OpenCV (colores por gravedad, panel técnico, aviso de disparo).
    main.py    -> argumentos, cruce espacial y bucle principal.

Uso:
    python main.py                          # webcam, dispositivo autodetectado
    python main.py --video clip.mp4 --device cpu
    python main.py --video clip.mp4 --sin-ventana --device cpu
    python main.py --video rtsp://usuario:clave@192.168.1.50:554/stream --sin-ventana --device 0
    Con ventana, pulse 'q' para salir. Sin ventana, use Ctrl+C.

Dos ritmos independientes:
    Video (hilo principal): lee el fotograma que toca (un archivo va a tiempo real, como una cámara),
        lo reduce a 720p, dibuja los últimos resultados de la IA, registra alertas y lo muestra.
    IA (MotorIA): toma siempre el fotograma más reciente; postura en cada iteración y armamento cada
        SALTO_FOTOGRAMAS sobre el recorte de cada persona; cada arma se asigna a la persona con la
        muñeca más cercana y la evidencia alimenta a MemoriaAmenazas (protegida con un candado).
    Oído (oido.Oido): cada 0,25 s analiza los últimos 0,975 s de audio con YAMNet especializado en
        disparos. Con un archivo, su banda sonora suena sincronizada con la imagen; con la webcam,
        escucha el micrófono. Un disparo se avisa en pantalla (borde rojo, cartel y posible tirador:
        la persona a la vista con más señales de arma de fuego) y se registra como evento "disparo".
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path

# captura va antes que cv2: fija opciones de FFmpeg que solo se leen al importar OpenCV
from captura import (LectorReciente, LectorTiempoReal, es_en_vivo, es_red, ocultar_credenciales,
                     reducir)
import cv2
import torch

import config as cfg
import interfaz
import oido
import vision
import yamnet
from alertas import RegistroAlertas
from estado import MemoriaAmenazas
from motor import MedidorFPS, MotorIA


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
                        help="ruta de un video, URL de red (rtsp://...) o 0 para la webcam "
                             "(por defecto: %(default)s)")
    parser.add_argument("--sin-ventana", action="store_true",
                        help="no abre ventanas; para equipos sin pantalla (se detiene con Ctrl+C)")
    parser.add_argument("--device", type=_dispositivo, default=cfg.DISPOSITIVO,
                        help="'cpu' o índice de GPU, p. ej. 0 (por defecto: autodetección = %(default)s)")
    return parser.parse_args(argv)


# ------------------------------------------------------------------ Captura
def preparar_carpetas() -> None:
    """Crea la estructura de carpetas de videos si no existe."""
    for carpeta in cfg.CARPETAS_VIDEO:
        os.makedirs(carpeta, exist_ok=True)


def abrir_video(fuente) -> cv2.VideoCapture:
    """Abre una cámara o un video local y falla de forma explícita si no se puede abrir."""
    if isinstance(fuente, str) and not es_red(fuente) and not Path(fuente).is_file():
        raise FileNotFoundError(f"No se encontró el video: {ocultar_credenciales(fuente)}")
    captura = cv2.VideoCapture(fuente)
    if not captura.isOpened():
        raise RuntimeError(f"OpenCV no pudo abrir la fuente de video: {ocultar_credenciales(fuente)}")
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


def procesar_armamento(crudas: list, nombres: dict, resultado_pose, ids: list,
                       memoria: MemoriaAmenazas) -> list:
    """Clasifica cada detección (fuego/blanca), acumula evidencia y devuelve lo que se dibuja.

    crudas: [(xyxy, id_clase, confianza)] de vision.detectar_armamento.
    """
    detecciones = []
    for xyxy, id_clase, confianza in crudas:
        nombre = nombres[id_clase]
        if cfg.DEPURAR_CLASES:
            print(f"Armamento detectado: {nombre}")  # Nombre exacto que arroja el modelo
        tipo = vision.clasificar_armamento(nombre)
        if tipo is None:
            continue
        memoria.notificar_arma_en_escena()  # Mantiene viva la alerta global, tenga dueño o no
        # El dueño se decide en cada detección por cercanía de muñecas, sin depender de ningún
        # ID del arma (que se pierde con la oclusión de un forcejeo)
        portador = encontrar_portador_munecas(xyxy, resultado_pose)
        id_persona = ids[portador] if portador is not None else None
        if id_persona is not None:
            memoria.registrar_arma(id_persona, cfg.ESTADO_POR_TIPO_ARMA[tipo])
        detecciones.append((xyxy, nombre, confianza, tipo))
    return detecciones


# ------------------------------------------------------------------ IA (corre en MotorIA)
def crear_analizador(modelo_postura, modelo_armamento, memoria: MemoriaAmenazas,
                     candado: threading.Lock, dispositivo):
    """Función del hilo de IA: postura en cada llamada y armamento cada SALTO_FOTOGRAMAS.

    Devuelve (resultado_pose, ids, posturas, armamento). Las inferencias corren fuera del candado
    (son lo lento); las escrituras en la memoria, dentro, porque el hilo principal la lee al dibujar.
    """
    iteracion = 0
    armamento = []  # Últimas detecciones de armamento: se redibujan en las iteraciones de descanso

    def analizar(frame):
        nonlocal iteracion, armamento
        resultado_pose = vision.detectar_postura(modelo_postura, frame, dispositivo)
        ids = vision.ids_personas(resultado_pose)
        posturas = vision.evaluar_posturas(resultado_pose)
        # La evidencia se acumula solo con inferencia nueva (reutilizar cajas no la infla).
        # Armamento siempre DESPUÉS de la postura: busca armas dentro del recorte de cada persona
        if iteracion % cfg.SALTO_FOTOGRAMAS == 0:
            crudas = (vision.detectar_armamento(modelo_armamento, frame, resultado_pose, dispositivo)
                      if modelo_armamento is not None else None)
            with candado:
                memoria.avanzar_ronda()  # Decae la evidencia que dejó de recibirse
                if crudas is not None:
                    armamento = procesar_armamento(crudas, modelo_armamento.names,
                                                   resultado_pose, ids, memoria)
        iteracion += 1
        return resultado_pose, ids, posturas, armamento

    return analizar


# ------------------------------------------------------------------ Oído
def iniciar_audio(fuente, captura):
    """Arranca el sonido de la demo y el oído según la fuente; devuelve (oído o None, [a cerrar]).

    Archivo: la banda sonora suena por los altavoces y el video se retrasa lo mismo que su latencia,
    para que imagen y sonido coincidan; el oído analiza esa banda sonora al ritmo del reloj del video.
    Webcam: el oído escucha el micrófono. Stream de red: pendiente, sin oído.
    """
    cerrar = []
    modelo = oido.cargar_modelo()
    ventana = None
    if isinstance(fuente, int):
        microfono = oido.abrir_microfono()
        if microfono is not None:
            cerrar.append(microfono)
            ventana = microfono.ventana
    elif es_red(fuente):
        print("[AVISO] Audio de streams de red: pendiente; oído desactivado", file=sys.stderr)
    else:
        onda = oido.extraer_audio(fuente, yamnet.FRECUENCIA, 1)
        sonido = oido.extraer_audio(fuente, cfg.FRECUENCIA_ALTAVOZ, 2) if onda is not None else None
        reproductor = (oido.abrir_reproductor(sonido, cfg.FRECUENCIA_ALTAVOZ)
                       if sonido is not None else None)
        latencia = 0.0
        if reproductor is not None:  # Ya está sonando: el video arranca ahora, retrasado lo mismo
            cerrar.append(reproductor)
            latencia = reproductor.latencia
        captura.iniciar(desfase=latencia)
        if onda is not None:
            def ventana():
                return oido.ventana_en(onda, captura.segundos())
    escucha = None
    if modelo is not None and ventana is not None:
        escucha = oido.Oido(modelo, ventana)
        escucha.iniciar()
        cerrar.append(escucha)
    return escucha, cerrar


# ------------------------------------------------------------------ Bucle principal (video)
def hilos_pytorch(dispositivo) -> int:
    """Hilos de PyTorch en CPU: los de la IA si corre en CPU; con GPU, solo los del oído."""
    return cfg.HILOS_IA if dispositivo == "cpu" else cfg.HILOS_CPU_CON_GPU


def describir_dispositivo(dispositivo) -> str:
    """'CPU' o 'GPU 0 (NVIDIA GeForce RTX 3060)', para confirmar al arrancar dónde corre la IA."""
    if dispositivo == "cpu":
        return "CPU"
    try:
        nombre = torch.cuda.get_device_name(dispositivo)
    except (AssertionError, RuntimeError):  # Sin CUDA o índice inexistente: Ultralytics dará el error
        nombre = "no disponible"
    return f"GPU {dispositivo} ({nombre})"


def main(argv=None) -> int:
    args = leer_argumentos(argv)
    preparar_carpetas()
    print(f"[INFO] Dispositivo: {describir_dispositivo(args.device)}")
    # Típico: PyTorch instalado sin CUDA en el equipo de la demo. Con --device 0 y sin CUDA no se avisa
    # aquí: la IA no correrá en CPU, Ultralytics se detiene con su propio error
    if args.device == "cpu" and not cfg.HAY_CUDA:
        linea = "[AVISO] " + "=" * 72
        print(f"{linea}\n[AVISO] No hay GPU CUDA: la IA corre en CPU, mucho más lenta.\n"
              "[AVISO] Si el equipo tiene una GPU NVIDIA, instala PyTorch con CUDA (ver requirements.txt).\n"
              f"{linea}", file=sys.stderr)
    torch.set_num_threads(hilos_pytorch(args.device))  # Deja núcleos libres al video y al audio
    modelo_postura, modelo_armamento = vision.cargar_modelos()
    try:
        fuente = args.video
        en_vivo = es_en_vivo(fuente)
        # Cámaras y streams: un hilo entrega siempre el fotograma más reciente y reconecta solo.
        # Archivos: se leen al ritmo del reloj, como una cámara, saltando los atrasados.
        captura = (LectorReciente(lambda: abrir_video(fuente), cfg.ESPERA_RECONEXION)
                   if en_vivo else LectorTiempoReal(abrir_video(fuente), cfg.FPS_MAXIMOS))
    except (FileNotFoundError, RuntimeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    motor, escucha, cerrar = None, None, []
    try:
        memoria = MemoriaAmenazas()
        candado = threading.Lock()  # El hilo de IA escribe la memoria; el principal la lee al dibujar
        registro = RegistroAlertas(cfg.CARPETA_ALERTAS)
        fuente_texto = ocultar_credenciales(fuente)
        vision.calentar(modelo_postura, modelo_armamento, args.device)
        motor = MotorIA(crear_analizador(modelo_postura, modelo_armamento, memoria, candado,
                                         args.device))
        medidor = MedidorFPS()
        etiqueta_dispositivo = "CPU" if args.device == "cpu" else "GPU"  # Se ve en el panel técnico
        duracion_frame = 1.0 / cfg.FPS_MAXIMOS
        frame_count = 0
        ultimo_latido = time.monotonic()
        minimo = float("inf")  # Peor FPS de video desde el último latido
        tirador = None  # ID del posible tirador mientras dura el aviso de disparo
        # Justo antes del bucle: con un archivo, aquí empiezan a correr a la vez el sonido y el video
        escucha, cerrar = iniciar_audio(fuente, captura)
        proxima_vuelta = time.perf_counter()
        while True:
            # Limitador: como mucho FPS_MAXIMOS vueltas por segundo, contando la vuelta ENTERA
            # (también imshow y waitKey); si una vuelta se atrasa, no intenta recuperar
            ahora = time.perf_counter()
            if ahora < proxima_vuelta:
                time.sleep(proxima_vuelta - ahora)
            proxima_vuelta = max(proxima_vuelta, ahora) + duracion_frame
            ok, frame = captura.read()
            if not ok:
                if en_vivo:  # Sin señal: el lector reintenta solo, no se termina
                    continue
                break  # Fin del video
            frame = reducir(frame, *cfg.RESOLUCION_MAXIMA)
            motor.enviar(frame)  # Limpio para la IA: nadie dibuja sobre este objeto
            # Se dibuja sobre una copia: el lector puede volver a entregar el mismo fotograma
            # (hueco de un video VFR) y debe seguir limpio
            frame = frame.copy()
            frame_count += 1
            numero = frame_count if en_vivo else captura.indice

            resultado, fps_ia = motor.resultado()
            # El oído va primero: un disparo nuevo se atribuye antes de dibujar, para marcar ya al tirador
            disparos = escucha.sacar_eventos() if escucha is not None else []
            aviso = escucha.aviso() if escucha is not None else None
            if disparos:
                with candado:  # De las personas a la vista, la de más señales de arma de fuego
                    tirador = memoria.probable_tirador(resultado[1] if resultado is not None else [])
            elif aviso is None:
                tirador = None  # Terminó el aviso o se descartó con 'd'
            latido = interfaz.latido(time.monotonic())
            eventos = []
            if resultado is not None:
                resultado_pose, ids, posturas, armamento = resultado
                with candado:
                    frame = interfaz.dibujar_armamento(frame, armamento)
                    frame = interfaz.dibujar_personas(frame, resultado_pose, modelo_postura.names,
                                                      ids, posturas, memoria, tirador, latido)
                    frame = interfaz.dibujar_esqueletos(frame, resultado_pose, ids, posturas, memoria,
                                                        tirador)
                    eventos = memoria.sacar_eventos()
            for evento in eventos:
                id_persona, estado = evento["id_persona"], evento["estado"]
                registro.registrar("confirmada", id_persona, estado, fuente_texto, numero, frame=frame)
                print(f"[ALERTA] ID {id_persona}, {estado}, fotograma {numero}")
            frame = interfaz.dibujar_disparo(frame, aviso, tirador, latido)
            for puntuacion in disparos:
                registro.registrar("disparo", tirador, cfg.ESTADO_DISPARO, fuente_texto, numero, frame=frame)
                quien = f"posible tirador ID {tirador}" if tirador is not None else "tirador no identificado"
                print(f"[ALERTA] DISPARO (audio) {puntuacion * 100:.0f}%, {quien}, fotograma {numero}")

            medidor.marcar()
            frame = interfaz.dibujar_panel(frame, medidor.fps, fps_ia, etiqueta_dispositivo,
                                           escucha.nivel if escucha is not None else None)

            if args.sin_ventana:
                if frame_count > cfg.FPS_MAXIMOS:  # El primer segundo aún no llena la ventana del medidor
                    minimo = min(minimo, medidor.fps)
                ahora = time.monotonic()
                if ahora - ultimo_latido >= cfg.SEGUNDOS_LATIDO:
                    peor = minimo if minimo != float("inf") else medidor.fps
                    print(f"[INFO] video {medidor.fps:.1f} fps (min {peor:.1f}), IA {fps_ia:.1f} fps, "
                          f"fotograma {numero}", flush=True)
                    ultimo_latido, minimo = ahora, float("inf")
                continue
            cv2.imshow(cfg.NOMBRE_VENTANA, frame)
            # waitKey(1) cede tiempo a la GUI; 'q' = salida limpia
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            if tecla == ord("d"):
                if escucha is not None:
                    escucha.apagar_aviso()
                with candado:
                    descartados = memoria.descartar()
                for id_persona, estado in descartados:
                    registro.registrar("descartada", id_persona, estado, fuente_texto, numero, frame=None)
                    print(f"[DESCARTADA] ID {id_persona}, {estado}, fotograma {numero}")
    except KeyboardInterrupt:
        print("[INFO] Interrumpido por el usuario")
    finally:
        # Liberación de recursos garantizada incluso ante excepciones
        for recurso in reversed(cerrar):  # Primero el audio: el sonido se corta al salir
            recurso.cerrar()
        if motor is not None:
            motor.cerrar()
        captura.release()
        if not args.sin_ventana:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

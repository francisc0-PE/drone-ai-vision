"""
Esqueleto de vigilancia para drones de bajo costo (Edge Computing).

Arquitectura (pipeline de 4 etapas desacopladas):
    1. Captura   -> abrir_video(): lee frames de un archivo local (test.mp4).
    2. Inferencia-> detectar(): YOLOv8s-pose con tracking en GPU.
    3. Dibujo    -> dibujar_detecciones(): cajas, confianza y esqueletos sobre el frame.
    4. Salida    -> main(): ventana en tiempo real, limitador de FPS (60 máx.),
                    tecla 'q' y liberación de recursos.

Cada etapa es una función independiente para poder reemplazarla después
(p. ej. cambiar el archivo por un stream RTSP del dron, o exportar el modelo a
ONNX/TensorRT/NCNN sin tocar el resto del código).
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from ultralytics import YOLO

# ---------------------------------------------------------------- Configuración
RUTA_VIDEO = "videos/armas/knifecombo.mp4"
RUTA_VIDEO_RESPALDO = "test.mp4"  # Se usa si RUTA_VIDEO no existe (p. ej. subcarpeta vacía)
CARPETAS_VIDEO = ("videos/multitud", "videos/peleas", "videos/armas")
MODELO = "yolov8n-pose.pt"   # Variante "nano": libera GPU para el segundo modelo (solo detecta personas)
# Modelo de armas: el modelo de pose NO detecta objetos, se necesita uno entrenado con armas.
# Si el archivo no existe, el sistema sigue funcionando solo con la heurística de postura.
MODELO_ARMAS = "modelos/armas.pt"
UMBRAL_CONFIANZA_ARMAS = 0.25  # Bajo a propósito: captura armas parcialmente ocultas (más falsos positivos)
# Nombres de clase (en minúsculas) del modelo de armas agrupados por tipo de amenaza.
# Ajustar a las clases reales de tu dataset: print(modelo_armas.names)
CLASES_ARMA_FUEGO = {"gun", "pistol", "firearm", "rifle", "handgun"}  # Sin "0" ni "weapon": no deben cruzarse con cuchillos
UMBRAL_CONFIANZA = 0.35      # Descarta detecciones poco fiables (menos cajas = menos dibujo)
UMBRAL_KEYPOINT = 0.5        # Confianza mínima para dibujar un keypoint individual
TAMANO_IMAGEN = 640          # Resolución de inferencia; bajarla (p. ej. 480) aumenta los FPS
DISPOSITIVO = 0              # GPU NVIDIA #0; usar "cpu" para forzar CPU
FPS_MAXIMOS = 60             # Tope de procesamiento (objetivo: 720p a 60 FPS)
NOMBRE_VENTANA = "Vigilancia Dron - YOLO Pose (q para salir)"
COLOR_CAJA = (0, 255, 0)     # BGR
COLOR_HUESO = (255, 0, 255)  # Magenta: distinto del celeste reservado al arma blanca
COLOR_KEYPOINT = (0, 255, 255)
COLOR_ALERTA = (0, 0, 255)   # Rojo intenso (BGR) para posturas de amenaza
COLOR_ARMA_FUEGO = (0, 165, 255)   # Naranja
COLOR_ARMA_BLANCA = (255, 200, 0)  # Celeste
TEXTO_ARMA_FUEGO = "[ ALERTA: ARMA DE FUEGO ]"
TEXTO_ARMA_BLANCA = "[ ALERTA: ARMA BLANCA ]"
TEXTO_POSTURA = "[ ALERTA: AMENAZA ]"
NARIZ = 0                    # Índice COCO de la nariz
MUNECAS = (9, 10)            # Índices COCO de las muñecas izquierda y derecha
UMBRAL_ASOCIACION_ARMA = 0.80  # Evidencia acumulada mínima para confirmar a un portador armado
UMBRAL_ASOCIACION_GORRA = 0.80  # Evidencia acumulada mínima para marcar a un sospechoso
COLOR_SOSPECHA = (0, 255, 255)  # Amarillo (BGR): texto de las barras de sospecha

# Tercer modelo: gorras. Opcional, igual que el de armas.
MODELO_GORRAS = "modelos/gorras.pt"
UMBRAL_CONFIANZA_GORRAS = 0.25
CLASES_GORRA = {"hat", "cap", "baseball cap", "0"}  # "0": modelos single-class

# Cuarto modelo: cuchillos (armas blancas). Opcional, igual que los demás.
MODELO_CUCHILLOS = "modelos/cuchillos.pt"
UMBRAL_CONFIANZA_CUCHILLOS = 0.25
UMBRAL_ASOCIACION_CUCHILLO = 0.80  # Evidencia acumulada mínima para confirmar arma blanca
CLASES_CUCHILLO = {"knife", "blade", "machete", "dagger", "sword"}

# Matriz de riesgo (semáforo): estados guardados en amenazas_activas y su (color BGR, texto).
# Prioridad: ARMA_FUEGO > ARMA_BLANCA > SOSPECHOSO
ESTADO_SOSPECHOSO = "SOSPECHOSO"
ESTADO_ARMA_BLANCA = "DELINCUENTE_ARMA_BLANCA"
ESTADO_ARMA_FUEGO = "DELINCUENTE_ARMA_FUEGO"
COLOR_SOSPECHOSO = (0, 255, 255)   # Amarillo
COLOR_ARMA_BLANCA_CONFIRMADA = (255, 255, 0)  # Celeste/cian (BGR)
COLOR_ARMADO = (0, 0, 255)         # Rojo puro
ESTADOS_VISUALES = {
    ESTADO_SOSPECHOSO: {"color": COLOR_SOSPECHOSO, "texto": "[ALERTA: SUJETO CON GORRA]"},
    ESTADO_ARMA_BLANCA: {"color": COLOR_ARMA_BLANCA_CONFIRMADA,
                         "texto": "[ALERTA: ARMA BLANCA CONFIRMADA]"},
    ESTADO_ARMA_FUEGO: {"color": COLOR_ARMADO, "texto": "[DELINCUENTE ARMADO CONFIRMADO]"},
}

# Memoria de amenaza: {id_tracking_persona: ESTADO_*}. Persiste mientras corra el programa,
# así la alerta no parpadea aunque el objeto deje de detectarse en frames siguientes.
amenazas_activas = {}

# Evidencia acumulada por ID, una barra independiente por tipo de objeto:
# {id_tracking_persona: suma de confianzas}. Al llegar a su umbral escala el estado.
acumuladores_amenaza = {}   # armas de fuego
acumuladores_gorra = {}     # gorras
acumuladores_cuchillo = {}  # cuchillos

# Conexiones entre los 17 keypoints del formato COCO (índices):
# 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas,
# 11-12 caderas, 13-14 rodillas, 15-16 tobillos

ESQUELETO = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def cargar_modelo(ruta_modelo: str) -> YOLO:
    """Carga YOLO una sola vez (los pesos se descargan automáticamente la primera vez)."""
    return YOLO(ruta_modelo)


def cargar_modelo_opcional(ruta_modelo: str, descripcion: str):
    """Carga un modelo auxiliar si existe; devuelve None para degradar sin detenerse."""
    if not Path(ruta_modelo).is_file():
        print(f"[AVISO] No se encontró '{ruta_modelo}': detección de {descripcion} desactivada.",
              file=sys.stderr)
        return None
    return YOLO(ruta_modelo)


def preparar_carpetas() -> None:
    """Crea la estructura de carpetas de videos si no existe."""
    for carpeta in CARPETAS_VIDEO:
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


def detectar(modelo: YOLO, frame):
    """Ejecuta la inferencia sobre un frame y devuelve el primer (único) resultado."""
    # track() con persist=True conserva los IDs entre frames y estabiliza las detecciones
    resultados = modelo.track(
        frame,
        persist=True,
        conf=UMBRAL_CONFIANZA,
        imgsz=TAMANO_IMAGEN,
        device=DISPOSITIVO,
        verbose=False,  # Evita imprimir por consola en cada frame (costoso)
    )
    return resultados[0]


def detectar_objetos(modelo_objetos, frame, umbral: float):
    """Modelo de objetos (armas, gorras) con tracking persistente propio e independiente."""
    resultados = modelo_objetos.track(
        frame,
        persist=True,
        conf=umbral,
        imgsz=TAMANO_IMAGEN,
        device=DISPOSITIVO,
        verbose=False,
    )
    return resultados[0]


def dibujar_caja(frame, caja, color, etiqueta, texto_alerta=None):
    """Dibuja caja + etiqueta de confianza y, opcionalmente, el texto de alerta encima."""
    x1, y1, x2, y2 = caja
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Fondo de la etiqueta para que el texto sea legible sobre cualquier escena
    (ancho, alto), base = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y_texto = max(y1, alto + base)
    cv2.rectangle(frame, (x1, y_texto - alto - base), (x1 + ancho, y_texto), color, -1)
    cv2.putText(frame, etiqueta, (x1, y_texto - base),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    if texto_alerta:
        y_alerta = max(y_texto - alto - base - 6, 15)
        cv2.putText(frame, texto_alerta, (x1, y_alerta),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def ids_personas(resultado) -> list:
    """ID de tracking de cada persona (None si el tracker aún no le asignó uno)."""
    if resultado.boxes.id is None:
        return [None] * len(resultado.boxes)
    return [int(i) for i in resultado.boxes.id.cpu().tolist()]


def encontrar_portador(caja_arma, resultado_personas):
    """Índice de la persona cuya caja más se superpone con el arma, o None si ninguna."""
    ax1, ay1, ax2, ay2 = caja_arma
    mejor, mejor_area = None, 0.0
    for i, persona in enumerate(resultado_personas.boxes.xyxy.cpu().tolist()):
        px1, py1, px2, py2 = persona
        ancho = min(ax2, px2) - max(ax1, px1)
        alto = min(ay2, py2) - max(ay1, py1)
        if ancho > 0 and alto > 0 and ancho * alto > mejor_area:
            mejor, mejor_area = i, ancho * alto
    return mejor


def acumular_evidencia(acumulador: dict, id_persona: int, confianza: float) -> float:
    """Suma la confianza de una detección al acumulador del ID y devuelve el total."""
    acumulador[id_persona] = acumulador.get(id_persona, 0.0) + confianza
    return acumulador[id_persona]


def dibujar_armas(frame, resultado, nombres: dict, resultado_personas=None):
    """Procesa SOLO las armas de fuego del modelo de armas y acumula evidencia en su portador."""
    ids = ids_personas(resultado_personas) if resultado_personas is not None else []

    for caja in resultado.boxes:
        nombre_clase = nombres[int(caja.cls[0])]
        print(f"Arma detectada: {nombre_clase}")  # DEBUG: nombre exacto que arroja el modelo
        if nombre_clase.lower() not in CLASES_ARMA_FUEGO:
            continue  # Cualquier otra clase (incluidos cuchillos) la maneja su propio modelo
        confianza = float(caja.conf[0])
        xyxy = tuple(map(int, caja.xyxy[0].tolist()))

        if resultado_personas is not None:
            portador = encontrar_portador(xyxy, resultado_personas)
            if portador is not None and ids[portador] is not None:
                id_persona = ids[portador]
                total = acumular_evidencia(acumuladores_amenaza, id_persona, confianza)
                if total >= UMBRAL_ASOCIACION_ARMA:
                    # El arma de fuego tiene la máxima prioridad: sobrescribe cualquier estado
                    amenazas_activas[id_persona] = ESTADO_ARMA_FUEGO

        id_track = int(caja.id[0]) if caja.id is not None else None
        prefijo = f"[ID: {id_track}] " if id_track is not None else ""
        etiqueta = f"{prefijo}{nombre_clase} {confianza * 100:.0f}%"
        dibujar_caja(frame, xyxy, COLOR_ARMA_FUEGO, etiqueta, TEXTO_ARMA_FUEGO)
    return frame


def dibujar_cuchillos(frame, resultado, nombres: dict, resultado_personas=None):
    """Procesa SOLO las detecciones del modelo de cuchillos y acumula evidencia de arma blanca."""
    ids = ids_personas(resultado_personas) if resultado_personas is not None else []

    for caja in resultado.boxes:
        nombre_clase = nombres[int(caja.cls[0])]
        print(f"Cuchillo detectado: {nombre_clase}")  # DEBUG: nombre exacto que arroja el modelo
        if nombre_clase.lower() not in CLASES_CUCHILLO:
            continue
        confianza = float(caja.conf[0])
        xyxy = tuple(map(int, caja.xyxy[0].tolist()))

        if resultado_personas is not None:
            portador = encontrar_portador(xyxy, resultado_personas)
            if portador is not None and ids[portador] is not None:
                id_persona = ids[portador]
                total = acumular_evidencia(acumuladores_cuchillo, id_persona, confianza)
                # Escala sobre SOSPECHOSO pero nunca degrada un ARMA_FUEGO ya confirmado
                if (total >= UMBRAL_ASOCIACION_CUCHILLO
                        and amenazas_activas.get(id_persona) != ESTADO_ARMA_FUEGO):
                    amenazas_activas[id_persona] = ESTADO_ARMA_BLANCA

        dibujar_caja(frame, xyxy, COLOR_ARMA_BLANCA, f"{nombre_clase} {confianza * 100:.0f}%",
                     TEXTO_ARMA_BLANCA)
    return frame


def dibujar_gorras(frame, resultado, nombres: dict, resultado_personas=None):
    """Dibuja las gorras y acumula evidencia sobre la persona que las lleva."""
    ids = ids_personas(resultado_personas) if resultado_personas is not None else []

    for caja in resultado.boxes:
        nombre = nombres[int(caja.cls[0])]
        if nombre.lower() not in CLASES_GORRA:
            continue
        confianza = float(caja.conf[0])
        xyxy = tuple(map(int, caja.xyxy[0].tolist()))

        if resultado_personas is not None:
            portador = encontrar_portador(xyxy, resultado_personas)
            if portador is not None and ids[portador] is not None:
                id_persona = ids[portador]
                total = acumular_evidencia(acumuladores_gorra, id_persona, confianza)
                # No degrada: solo marca SOSPECHOSO si la persona no tiene ya un estado mayor
                if total >= UMBRAL_ASOCIACION_GORRA and id_persona not in amenazas_activas:
                    amenazas_activas[id_persona] = ESTADO_SOSPECHOSO

        dibujar_caja(frame, xyxy, COLOR_SOSPECHOSO, f"{nombre} {confianza * 100:.0f}%")
    return frame


def es_amenaza(pts, conf) -> bool:
    """Heurística: alguna muñeca (9, 10) por encima de la nariz (0).

    En imágenes el eje y crece hacia abajo, así que "más arriba" significa y menor.
    Se exige confianza mínima en ambos puntos: un keypoint no detectado llega como
    (0, 0) y dispararía falsas alertas.
    """
    if conf[NARIZ] < UMBRAL_KEYPOINT:
        return False
    y_nariz = pts[NARIZ][1]
    return any(conf[m] >= UMBRAL_KEYPOINT and pts[m][1] < y_nariz for m in MUNECAS)


def evaluar_amenazas(resultado) -> list:
    """Devuelve una lista de bool (uno por persona, mismo orden que resultado.boxes)."""
    if resultado.keypoints is None or resultado.keypoints.xy.numel() == 0:
        return []
    puntos = resultado.keypoints.xy.cpu().numpy()        # (personas, 17, 2)
    confianzas = resultado.keypoints.conf.cpu().numpy()  # (personas, 17)
    return [es_amenaza(p, c) for p, c in zip(puntos, confianzas)]


def dibujar_esqueletos(frame, resultado):
    """Dibuja el esqueleto de cada persona; en rojo si su postura dispara la alerta."""
    alertas = evaluar_amenazas(resultado)
    if not alertas:
        return frame

    puntos = resultado.keypoints.xy.cpu().numpy()
    confianzas = resultado.keypoints.conf.cpu().numpy()
    ids = ids_personas(resultado)

    for pts, conf, amenaza, id_persona in zip(puntos, confianzas, alertas, ids):
        estado = amenazas_activas.get(id_persona)
        if estado in ESTADOS_VISUALES:   # Estado de riesgo: prioridad sobre la postura
            color_hueso = color_punto = ESTADOS_VISUALES[estado]["color"]
        else:
            color_hueso = COLOR_ALERTA if amenaza else COLOR_HUESO
            color_punto = COLOR_ALERTA if amenaza else COLOR_KEYPOINT
        for a, b in ESQUELETO:
            if conf[a] >= UMBRAL_KEYPOINT and conf[b] >= UMBRAL_KEYPOINT:
                cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])),
                         color_hueso, 2, cv2.LINE_AA)
        for (x, y), c in zip(pts, conf):
            if c >= UMBRAL_KEYPOINT:
                cv2.circle(frame, (int(x), int(y)), 4, color_punto, -1, cv2.LINE_AA)
    return frame


def dibujar_detecciones(frame, resultado, nombres: dict):
    """Dibuja cajas por persona con el semáforo de riesgo y las barras de sospecha."""
    alertas = evaluar_amenazas(resultado)
    ids = ids_personas(resultado)

    for i, caja in enumerate(resultado.boxes):
        amenaza = i < len(alertas) and alertas[i]
        estado = amenazas_activas.get(ids[i])   # None nunca está en el diccionario

        if estado in ESTADOS_VISUALES:
            color = ESTADOS_VISUALES[estado]["color"]
            texto = ESTADOS_VISUALES[estado]["texto"]
        elif amenaza:
            color, texto = COLOR_ALERTA, TEXTO_POSTURA
        else:
            color, texto = COLOR_CAJA, None

        etiqueta = f"{nombres[int(caja.cls[0])]} {float(caja.conf[0]) * 100:.0f}%"
        x1, _, _, y2 = map(int, caja.xyxy[0].tolist())
        dibujar_caja(frame, tuple(map(int, caja.xyxy[0].tolist())), color, etiqueta, texto)

        # Barras de sospecha: evidencia acumulada que aún no dispara su estado
        barras = []
        if estado != ESTADO_ARMA_FUEGO and ids[i] in acumuladores_amenaza:
            barras.append(("arma", acumuladores_amenaza[ids[i]]))
        if estado not in (ESTADO_ARMA_FUEGO, ESTADO_ARMA_BLANCA) and ids[i] in acumuladores_cuchillo:
            barras.append(("cuchillo", acumuladores_cuchillo[ids[i]]))
        if estado is None and ids[i] in acumuladores_gorra:
            barras.append(("gorra", acumuladores_gorra[ids[i]]))
        for n, (tipo, valor) in enumerate(barras):
            cv2.putText(frame, f"[Sospecha {tipo}: {valor * 100:.0f}%]", (x1, y2 + 20 + 22 * n),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_SOSPECHA, 2, cv2.LINE_AA)
    return frame


def dibujar_fps(frame, fps: float):
    """Muestra los FPS en rojo en la esquina superior izquierda."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    return frame


def main() -> int:
    preparar_carpetas()
    modelo = cargar_modelo(MODELO)
    modelo_armas = cargar_modelo_opcional(MODELO_ARMAS, "armas")
    modelo_gorras = cargar_modelo_opcional(MODELO_GORRAS, "gorras")
    modelo_cuchillos = cargar_modelo_opcional(MODELO_CUCHILLOS, "cuchillos")
    try:
        captura = abrir_video(resolver_ruta_video(RUTA_VIDEO, RUTA_VIDEO_RESPALDO))
    except (FileNotFoundError, RuntimeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1

    try:
        # Un hilo por modelo: PyTorch libera el GIL durante la inferencia en GPU,
        # así que los cuatro modelos pueden solaparse en lugar de ejecutarse en serie.
        with ThreadPoolExecutor(max_workers=4) as pool:
            duracion_frame = 1.0 / FPS_MAXIMOS
            tiempo_previo = time.time()
            while True:
                inicio_frame = time.time()
                ok, frame = captura.read()
                if not ok:  # Fin del video
                    break

                # Los cuatro modelos reciben el frame limpio (aún sin dibujos) y corren en paralelo
                futuro_postura = pool.submit(detectar, modelo, frame)
                futuro_armas = (pool.submit(detectar_objetos, modelo_armas, frame,
                                            UMBRAL_CONFIANZA_ARMAS)
                                if modelo_armas is not None else None)
                futuro_gorras = (pool.submit(detectar_objetos, modelo_gorras, frame,
                                             UMBRAL_CONFIANZA_GORRAS)
                                 if modelo_gorras is not None else None)
                futuro_cuchillos = (pool.submit(detectar_objetos, modelo_cuchillos, frame,
                                                UMBRAL_CONFIANZA_CUCHILLOS)
                                    if modelo_cuchillos is not None else None)

                # .result() espera a cada hilo y propaga sus excepciones al hilo principal
                resultado = futuro_postura.result()
                resultado_armas = futuro_armas.result() if futuro_armas else None
                resultado_gorras = futuro_gorras.result() if futuro_gorras else None
                resultado_cuchillos = futuro_cuchillos.result() if futuro_cuchillos else None

                # El dibujo ocurre solo después de fusionar, en el hilo principal.
                # Los objetos van primero: así la memoria de amenazas ya incluye
                # al portador cuando se dibujan sus cajas y esqueleto en este mismo frame.
                if resultado_gorras is not None:
                    frame = dibujar_gorras(frame, resultado_gorras, modelo_gorras.names, resultado)
                if resultado_cuchillos is not None:
                    frame = dibujar_cuchillos(frame, resultado_cuchillos,
                                              modelo_cuchillos.names, resultado)
                if resultado_armas is not None:
                    frame = dibujar_armas(frame, resultado_armas, modelo_armas.names, resultado)
                frame = dibujar_detecciones(frame, resultado, modelo.names)
                frame = dibujar_esqueletos(frame, resultado)

                # Limitador: duerme el tiempo sobrante para no superar FPS_MAXIMOS
                sobrante = duracion_frame - (time.time() - inicio_frame)
                if sobrante > 0:
                    time.sleep(sobrante)

                # FPS reales (incluyen la espera) = 1 / tiempo entre frames consecutivos
                tiempo_actual = time.time()
                fps = 1.0 / max(tiempo_actual - tiempo_previo, 1e-6)
                tiempo_previo = tiempo_actual
                frame = dibujar_fps(frame, fps)

                cv2.imshow(NOMBRE_VENTANA, frame)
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

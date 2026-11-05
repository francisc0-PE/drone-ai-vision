"""
config.py - Configuración central del sistema de vigilancia.

Solo contiene constantes (sin lógica ni estado): rutas, modelos, umbrales,
diccionarios de clases, colores BGR y textos de alerta. Todos los demás módulos
importan desde aquí, de modo que ajustar el comportamiento no exige tocar código.
La única "lógica" es la detección de hardware, que fija el dispositivo por defecto.
"""

import torch

# ------------------------------------------------------------------ Video
RUTA_VIDEO = 0  # 0 = webcam por defecto. Sobrescribible con --video (ruta de archivo o índice)
RUTA_VIDEO_RESPALDO = "test.mp4"  # Se usa si RUTA_VIDEO es un archivo que no existe
CARPETAS_VIDEO = ("videos/multitud", "videos/peleas", "videos/armas")
NOMBRE_VENTANA = "Vigilancia Dron - YOLO (q para salir)"

# ------------------------------------------------------------------ Hardware / rendimiento
DISPOSITIVO = 0 if torch.cuda.is_available() else "cpu"  # Autodetección; sobrescribible con --device
PRECISION_INFERENCIA = 16    # FP16 solo en GPU (en CPU se ignora y se usa FP32); None = FP32
TAMANO_IMAGEN = 640          # imgsz del motor principal (postura)
TAMANO_IMAGEN_AUX = 480      # imgsz del motor auxiliar (armamento)
UMBRAL_IOU = 0.45            # NMS: suprime cajas duplicadas/solapadas
SALTO_FOTOGRAMAS = 2         # El modelo de armamento corre cada N fotogramas
FPS_MAXIMOS = 60             # Tope de procesamiento (objetivo: 720p a 60 FPS)
NUM_HILOS = 2                # Un hilo por motor: Postura, Armamento
DEPURAR_CLASES = False        # Imprime en terminal el nombre de clase de cada detección de armamento

# ------------------------------------------------------------------ Modelos (2 motores)
MODELO_POSTURA = "yolov8n-pose.pt"        # Obligatorio. Nano para liberar GPU
MODELO_ARMAMENTO = "modelos/cuchillos.pt"  # Opcional: detecta armas de fuego Y armas blancas

UMBRAL_CONFIANZA_POSTURA = 0.35
UMBRAL_CONFIANZA_ARMAMENTO = 0.30  # Bajo a propósito: captura armas parcialmente ocultas
UMBRAL_KEYPOINT = 0.5              # Confianza mínima para usar/dibujar un keypoint

# ------------------------------------------------------------------ Clases (en minúsculas, sin solaparse)
CLASES_ARMA_FUEGO = {"gun", "pistol", "firearm", "rifle", "handgun"}
CLASES_CUCHILLO = {"knife", "blade", "machete", "dagger", "sword"}

# ------------------------------------------------------------------ Postura (COCO 17 keypoints)
# 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas,
# 11-12 caderas, 13-14 rodillas, 15-16 tobillos
NARIZ = 0
MUNECAS = (9, 10)
ESQUELETO = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# ------------------------------------------------------------------ Evidencia acumulada
UMBRAL_ASOCIACION_ARMA = 0.80      # Evidencia acumulada para confirmar arma de fuego
UMBRAL_ASOCIACION_CUCHILLO = 0.80  # ... arma blanca

# ------------------------------------------------------------------ Decaimiento de evidencia
# Una "ronda" = una inferencia del modelo de armamento (cada SALTO_FOTOGRAMAS fotogramas)
RONDAS_GRACIA_EVIDENCIA = 6     # Rondas sin nueva evidencia antes de empezar a decaer
DECAIMIENTO_EVIDENCIA = 0.15    # Evidencia que se resta por ronda una vez agotada la gracia

# Incremento FIJO por ronda de contacto (muñeca dentro del radio), sin usar la confianza de YOLO.
# Con umbral 0.80: 0.15 x 6 = 0.90 -> 6 rondas de contacto para confirmar (5 = 0.75 no basta).
INCREMENTO_FIJO_ARMA_FUEGO = 0.15
INCREMENTO_FIJO_ARMA_BLANCA = 0.15
RONDAS_AMNISTIA_GLOBAL = 100    # Rondas sin NINGÚN arma en escena antes de apagar la alerta global
DISTANCIA_MAX_MUNECA_ARMA = 0.12  # Máx. distancia muñeca-arma, en alturas de persona (0.12 ≈ 12 % de su altura)

# ------------------------------------------------------------------ Estados (matriz de riesgo)
ESTADO_ARMA_BLANCA = "ARMA_BLANCA"
ESTADO_ARMA_FUEGO = "ARMA_FUEGO"
# Prioridad numérica: un estado solo puede ser sobrescrito por otro de mayor prioridad
PRIORIDAD_ESTADOS = {
    ESTADO_ARMA_BLANCA: 1,
    ESTADO_ARMA_FUEGO: 2,
}
# Parámetros de confirmación por estado: (umbral, incremento fijo por ronda)
PARAMETROS_ESTADO = {
    ESTADO_ARMA_FUEGO: (UMBRAL_ASOCIACION_ARMA, INCREMENTO_FIJO_ARMA_FUEGO),
    ESTADO_ARMA_BLANCA: (UMBRAL_ASOCIACION_CUCHILLO, INCREMENTO_FIJO_ARMA_BLANCA),
}
# Tipo devuelto por vision.clasificar_armamento -> estado
ESTADO_POR_TIPO_ARMA = {"fuego": ESTADO_ARMA_FUEGO, "blanca": ESTADO_ARMA_BLANCA}

# ------------------------------------------------------------------ Colores (BGR)
COLOR_CAJA = (0, 255, 0)           # Persona sin alertas
COLOR_HUESO = (255, 0, 255)        # Magenta
COLOR_KEYPOINT = (0, 255, 255)
COLOR_ALERTA = (0, 0, 255)         # Alerta de postura (manos alzadas, demo)
COLOR_EVIDENCIA = (0, 255, 255)    # Texto de las barras [Evidencia ...]
COLOR_ARMA_BLANCA_CONFIRMADA = (255, 0, 0)  # Azul puro
COLOR_ARMADO = (0, 0, 255)         # Rojo puro
COLOR_OBJ_ARMA_FUEGO = (0, 165, 255)   # Naranja: caja del objeto arma de fuego
COLOR_OBJ_ARMA_BLANCA = (0, 128, 0)  # Verde Oscuro: caja del objeto arma blanca

# ------------------------------------------------------------------ Textos
TEXTO_POSTURA = "Postura: Manos alzadas (demo)"
TEXTO_OBJ_ARMA_FUEGO = "[ ALERTA: ARMA DE FUEGO ]"
TEXTO_OBJ_ARMA_BLANCA = "[ ALERTA: ARMA BLANCA ]"
TEXTO_ALERTA_ARMA = "ALERTA: ARMA DETECTADA - REVISIÓN HUMANA"

# Semáforo visual por estado de persona: color de caja/esqueleto y texto
ESTADOS_VISUALES = {
    ESTADO_ARMA_BLANCA: {"color": COLOR_ARMA_BLANCA_CONFIRMADA, "texto": TEXTO_ALERTA_ARMA},
    ESTADO_ARMA_FUEGO: {"color": COLOR_ARMADO, "texto": TEXTO_ALERTA_ARMA},
}

"""
config.py - Configuración central del sistema de vigilancia.

Solo contiene constantes (sin lógica ni estado): rutas, modelos, umbrales,
diccionarios de clases, colores BGR y textos de alerta. Todos los demás módulos
importan desde aquí, de modo que ajustar el comportamiento no exige tocar código.
"""

# ------------------------------------------------------------------ Video
RUTA_VIDEO = "videos/armas/robo.mp4"
RUTA_VIDEO_RESPALDO = "test.mp4"  # Se usa si RUTA_VIDEO no existe (p. ej. subcarpeta vacía)
CARPETAS_VIDEO = ("videos/multitud", "videos/peleas", "videos/armas")
NOMBRE_VENTANA = "Vigilancia Dron - YOLO (q para salir)"

# ------------------------------------------------------------------ Hardware / rendimiento
DISPOSITIVO = 0              # GPU NVIDIA #0; usar "cpu" para forzar CPU
PRECISION_INFERENCIA = 16    # FP16 en GPU (equivale a half=True); None = FP32
TAMANO_IMAGEN = 640          # imgsz del motor principal (postura)
TAMANO_IMAGEN_AUX = 480      # imgsz de los motores auxiliares (gorras, armamento)
UMBRAL_IOU = 0.45            # NMS: suprime cajas duplicadas/solapadas
SALTO_FOTOGRAMAS = 2         # Modelos auxiliares (gorras, armamento) corren cada N fotogramas
FPS_MAXIMOS = 60             # Tope de procesamiento (objetivo: 720p a 60 FPS)
NUM_HILOS = 3                # Un hilo por motor: Postura, Gorras, Armamento
DEPURAR_CLASES = False        # Imprime en terminal el nombre de clase de cada detección de armamento

# ------------------------------------------------------------------ Modelos (3 motores)
MODELO_POSTURA = "yolov8n-pose.pt"        # Obligatorio. Nano para liberar GPU
MODELO_GORRAS = "modelos/gorras.pt"       # Opcional: si falta, se desactiva
MODELO_ARMAMENTO = "modelos/cuchillos.pt"  # Opcional: detecta armas de fuego Y armas blancas

UMBRAL_CONFIANZA_POSTURA = 0.35
UMBRAL_CONFIANZA_GORRAS = 0.35
UMBRAL_CONFIANZA_ARMAMENTO = 0.30  # Bajo a propósito: captura armas parcialmente ocultas
UMBRAL_KEYPOINT = 0.5              # Confianza mínima para usar/dibujar un keypoint

# ------------------------------------------------------------------ Clases (en minúsculas, sin solaparse)
CLASES_ARMA_FUEGO = {"gun", "pistol", "firearm", "rifle", "handgun"}
CLASES_CUCHILLO = {"knife", "blade", "machete", "dagger", "sword"}
CLASES_GORRA = {"hat", "cap", "baseball cap", "0"}  # "0": modelos single-class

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
UMBRAL_ASOCIACION_ARMA = 0.80     # Suma de confianzas para confirmar arma de fuego
UMBRAL_ASOCIACION_CUCHILLO = 0.80  # ... arma blanca
UMBRAL_ASOCIACION_GORRA = 0.80    # ... sospechoso por gorra


# ------------------------------------------------------------------ Decaimiento de evidencia
# Una "ronda" = una inferencia de los modelos auxiliares (cada SALTO_FOTOGRAMAS fotogramas)
RONDAS_GRACIA_EVIDENCIA = 6     # Rondas sin nueva evidencia antes de empezar a decaer
DECAIMIENTO_EVIDENCIA = 0.15    # Confianza que se resta por ronda una vez agotada la gracia

# Armas: incremento FIJO por ronda de contacto (muñeca dentro del radio), sin usar la confianza
# de YOLO. Con umbral 0.80: 0.15 x 6 = 0.90 -> 6 rondas de contacto para confirmar (5 = 0.75 no basta).
INCREMENTO_FIJO_ARMA_FUEGO = 0.15
INCREMENTO_FIJO_ARMA_BLANCA = 0.15
# Gorras: se suma max(confianza, piso)
INCREMENTO_MIN_GORRA = 0.25
RONDAS_AMNISTIA = 12            # Rondas sin señal del objeto antes de degradar un estado confirmado
RONDAS_AMNISTIA_GLOBAL = 100    # Rondas sin NINGÚN arma en escena antes de apagar la alerta global
DISTANCIA_MAX_MUNECA_ARMA = 0.12  # Máx. distancia muñeca-arma, en alturas de persona (0.12 ≈ 12 % de su altura)

# ------------------------------------------------------------------ Estados (matriz de riesgo)
ESTADO_SOSPECHOSO = "SOSPECHOSO"
ESTADO_ARMA_BLANCA = "DELINCUENTE_ARMA_BLANCA"
ESTADO_ARMA_FUEGO = "DELINCUENTE_ARMA_FUEGO"
# Prioridad numérica: un estado solo puede ser sobrescrito por otro de mayor prioridad
PRIORIDAD_ESTADOS = {
    ESTADO_SOSPECHOSO: 1,
    ESTADO_ARMA_BLANCA: 2,
    ESTADO_ARMA_FUEGO: 3,
}

# ------------------------------------------------------------------ Colores (BGR)
COLOR_CAJA = (0, 255, 0)           # Persona sin alertas
COLOR_HUESO = (255, 0, 255)        # Magenta
COLOR_KEYPOINT = (0, 255, 255)
COLOR_ALERTA = (0, 0, 255)         # Alerta de postura (manos arriba)
COLOR_SOSPECHA = (0, 255, 255)     # Texto de las barras [Sospecha ...]
COLOR_SOSPECHOSO = (0, 255, 255)   # Amarillo
COLOR_ARMA_BLANCA_CONFIRMADA = (255, 0, 0)  # Azul puro
COLOR_ARMADO = (0, 0, 255)         # Rojo puro
COLOR_OBJ_ARMA_FUEGO = (0, 165, 255)   # Naranja: caja del objeto arma de fuego
COLOR_OBJ_ARMA_BLANCA = (0, 128, 0)  # Verde Oscuro: caja del objeto arma blanca

# ------------------------------------------------------------------ Textos
TEXTO_POSTURA = "[ ALERTA: AMENAZA ]"
TEXTO_OBJ_ARMA_FUEGO = "[ ALERTA: ARMA DE FUEGO ]"
TEXTO_OBJ_ARMA_BLANCA = "[ ALERTA: ARMA BLANCA ]"

# Semáforo visual por estado de persona: color de caja/esqueleto y texto
ESTADOS_VISUALES = {
    ESTADO_SOSPECHOSO: {"color": COLOR_SOSPECHOSO, "texto": "[ALERTA: SUJETO CON GORRA]"},
    ESTADO_ARMA_BLANCA: {"color": COLOR_ARMA_BLANCA_CONFIRMADA,
                         "texto": "[ALERTA: ARMA BLANCA CONFIRMADA]"},
    ESTADO_ARMA_FUEGO: {"color": COLOR_ARMADO, "texto": "[DELINCUENTE ARMADO CONFIRMADO]"},
}

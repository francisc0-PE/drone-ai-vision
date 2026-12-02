"""
config.py - Configuración central del sistema de vigilancia.

Solo contiene constantes (sin lógica ni estado): rutas, modelos, umbrales,
diccionarios de clases, colores BGR y textos de alerta. Todos los demás módulos
importan desde aquí, de modo que ajustar el comportamiento no exige tocar código.
La única "lógica" es la detección de hardware, que fija el dispositivo y los hilos por defecto.
"""

import os

import torch

# ------------------------------------------------------------------ Video
RUTA_VIDEO = 0  # 0 = webcam por defecto. Sobrescribible con --video (ruta de archivo o índice)
CARPETAS_VIDEO = ("videos",)
SEGUNDOS_LATIDO = 10  # Intervalo entre informes de FPS en modo sin ventana.
ESPERA_RECONEXION = 2.0  # Segundos entre reintentos de apertura de un stream.
# Las capturas contienen imágenes de personas, datos sensibles: guardarlas solo en local y borrarlas según la normativa de privacidad aplicable.
CARPETA_ALERTAS = "alertas"
NOMBRE_VENTANA = "Vigilancia Dron - YOLO (q salir, d descartar alerta)"

# ------------------------------------------------------------------ Hardware / rendimiento
# is_available() puede dar True sin ninguna GPU usable (p. ej. CUDA_VISIBLE_DEVICES vacío): se cuentan también
HAY_CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0
DISPOSITIVO = 0 if HAY_CUDA else "cpu"  # Autodetección; sobrescribible con --device
PRECISION_INFERENCIA = 16    # FP16 solo en GPU (en CPU se ignora y se usa FP32); None = FP32
TAMANO_IMAGEN = 640          # imgsz del motor principal (postura)
TAMANO_IMAGEN_AUX = 480      # imgsz del motor auxiliar (armamento), aplicado a CADA recorte de persona
RECORTE_MARGEN = 0.25        # Margen extra (fracción de la caja) al recortar a cada persona: cubre brazos extendidos
MAX_AREA_ARMA = 0.25         # Un arma no puede ocupar más de esta fracción del área de su persona (descarta falsos positivos gigantes)
MAX_RECORTES = 6            # Máx. personas analizadas por ronda (las más grandes = las más cercanas)
UMBRAL_IOU = 0.45            # NMS: suprime cajas duplicadas/solapadas
SALTO_FOTOGRAMAS = 2         # El modelo de armamento corre cada N iteraciones de la IA
FPS_MAXIMOS = 30             # Tope de FPS del video mostrado (cámara del dron: 720p a 30 FPS)
RESOLUCION_MAXIMA = (1280, 720)  # 720p como la cámara del dron: las fuentes mayores se reducen
# Hilos de inferencia en CPU: deja núcleos libres al video y al audio. Medido en un Ryzen 5 5600: de 3 a 6
# hilos la IA rinde igual (~15 FPS), así que 4 basta; en equipos pequeños, como mucho la mitad de los hilos
HILOS_IA = max(1, min(4, (os.cpu_count() or 2) // 2))
# Con GPU, PyTorch en CPU solo corre el oído (8 ms cada 0,25 s): con más hilos, estos se quedan girando
# en vacío y gastan ~4 núcleos. Medido con una RTX 3060: 1 hilo = 0,04 núcleos e igual de rápido
HILOS_CPU_CON_GPU = 1
DEPURAR_CLASES = False        # Imprime en terminal el nombre de clase de cada detección de armamento

# ------------------------------------------------------------------ Modelos (2 motores)
MODELO_POSTURA = "yolov8n-pose.pt"        # Obligatorio. Nano para liberar GPU
# Opcional: pistol + knife. No se incluye en el repo: se genera con herramientas/entrenar.py
# (ver docs/GUIA.md). Si el archivo no existe, la detección de armas se desactiva con un aviso.
MODELO_ARMAMENTO = "modelos/armas_granada_v1.pt"

# ------------------------------------------------------------------ Oído (YAMNet especializado en disparos)
# Pesos oficiales de Google (Apache-2.0): si faltan se descargan solos y siempre se verifica su SHA-256
MODELO_OIDO = "modelos/yamnet.h5"
# Clases de AudioSet (índices de YAMNet) que cuentan como disparo
CLASES_DISPARO = {421: "Gunshot, gunfire", 422: "Machine gun", 423: "Fusillade", 424: "Artillery fire"}
UMBRAL_DISPARO = 0.30           # Puntuación mínima (la mayor de CLASES_DISPARO) para avisar
SEGUNDOS_ENTRE_ESCUCHAS = 0.25  # Cada cuánto se analizan los últimos 0,975 s de audio
SEGUNDOS_AVISO_DISPARO = 3.0    # Duración del aviso; mientras dura no se registra otro disparo
FRECUENCIA_ALTAVOZ = 48000      # Hz del sonido de la demo (el oído usa su propia copia a 16 kHz)
ESTADO_DISPARO = "DISPARO"      # Estado del evento "disparo" en alertas.jsonl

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

# ------------------------------------------------------------------ Colores (BGR): el color indica la gravedad
VERDE = (80, 200, 80)        # Normal: persona sin alertas
AMARILLO = (0, 215, 255)     # Precaución: evidencia en curso, arma vista sin confirmar, manos alzadas
NARANJA = (0, 140, 255)      # Arma blanca confirmada
ROJO = (0, 0, 255)           # Arma de fuego confirmada y disparos
BLANCO = (255, 255, 255)     # Datos técnicos (FPS, oído) sobre el panel oscuro
GRIS = (150, 150, 150)       # Marco del medidor del oído

COLOR_CAJA = VERDE                      # Persona sin alertas: caja, huesos y articulaciones
COLOR_ALERTA = AMARILLO                 # Postura de manos alzadas (demo)
COLOR_EVIDENCIA = AMARILLO              # Rótulos [Evidencia ...]
COLOR_ARMA_BLANCA_CONFIRMADA = NARANJA
COLOR_ARMADO = ROJO
COLOR_OBJ_ARMA_FUEGO = AMARILLO         # Caja del objeto arma: siempre precaución (la confirmación se ve en la persona)
COLOR_OBJ_ARMA_BLANCA = AMARILLO
COLOR_DISPARO = ROJO                    # Borde y cartel del aviso de disparo
FRECUENCIA_LATIDO = 1.5                 # Hz del borde y de la caja del tirador que laten durante el aviso
OSCURECER_PANEL = 0.35                  # Brillo que conserva el video bajo el panel técnico

# ------------------------------------------------------------------ Textos en pantalla
# Solo ASCII: las fuentes de OpenCV no dibujan tildes ni eñes (saldrían como "??")
TEXTO_POSTURA = "Postura: Manos alzadas (demo)"
TEXTO_OBJ_ARMA_FUEGO = "[ ALERTA: ARMA DE FUEGO ]"
TEXTO_OBJ_ARMA_BLANCA = "[ ALERTA: ARMA BLANCA ]"
TEXTO_ALERTA_ARMA = "ALERTA: ARMA DETECTADA - REVISION HUMANA"
TEXTO_DISPARO = "DISPARO DETECTADO (audio)"
TEXTO_TIRADOR = "POSIBLE TIRADOR - REVISION HUMANA"  # Persona a la que se atribuye el disparo
TEXTO_SIN_TIRADOR = "TIRADOR NO IDENTIFICADO"        # Nadie a la vista con señales de arma de fuego

# Semáforo visual por estado de persona: color de caja/esqueleto y texto
ESTADOS_VISUALES = {
    ESTADO_ARMA_BLANCA: {"color": COLOR_ARMA_BLANCA_CONFIRMADA, "texto": TEXTO_ALERTA_ARMA},
    ESTADO_ARMA_FUEGO: {"color": COLOR_ARMADO, "texto": TEXTO_ALERTA_ARMA},
}

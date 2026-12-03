"""
interfaz.py - Todo el dibujado con OpenCV.

Solo dibuja: no ejecuta inferencia ni modifica el estado de amenazas. Recibe los
resultados ya procesados (IDs, posturas, detecciones) y consulta una MemoriaAmenazas en
modo lectura. El color indica la gravedad: verde normal, amarillo precaución, naranja arma
blanca, rojo arma de fuego y disparo. Los datos técnicos van en blanco sobre un panel oscuro.
"""

import math

import cv2

import config as cfg

FUENTE = cv2.FONT_HERSHEY_SIMPLEX


def latido(instante: float) -> float:
    """Pulso suave entre 0 y 1, a FRECUENCIA_LATIDO Hz, de lo que late durante un aviso de disparo."""
    return 0.5 + 0.5 * math.sin(2 * math.pi * cfg.FRECUENCIA_LATIDO * instante)


def _rotulo(frame, texto, x, y, color, escala, grosor):
    """Texto sobre un rótulo de su color con el borde inferior en y; devuelve el borde superior.

    La letra es negra sobre colores claros y blanca sobre oscuros (luminancia BT.601).
    """
    (ancho, alto), base = cv2.getTextSize(texto, FUENTE, escala, grosor)
    x = min(max(x, 0), max(frame.shape[1] - ancho - 4, 0))  # Junto al borde derecho, se corre para caber
    arriba = y - alto - base - 4
    cv2.rectangle(frame, (x, arriba), (x + ancho + 4, y), color, -1)
    tinta = (0, 0, 0) if 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2] > 140 else cfg.BLANCO
    cv2.putText(frame, texto, (x + 2, y - base - 2), FUENTE, escala, tinta, grosor, cv2.LINE_AA)
    return arriba


def dibujar_caja(frame, caja, color, etiqueta, texto_alerta=None, grosor=2):
    """Caja + rótulo de confianza y, opcionalmente, el rótulo de alerta encima."""
    x1, y1, x2, y2 = caja
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)
    arriba = _rotulo(frame, etiqueta, x1, max(y1, 22), color, 0.5, 1)
    if texto_alerta:
        _rotulo(frame, texto_alerta, x1, max(arriba - 3, 50), color, 0.6, 2)


def _color_persona(id_persona, postura_alerta, memoria, tirador=None):
    """(color, texto) de una persona según su gravedad: posible tirador > estado de riesgo > manos
    alzadas > normal."""
    if tirador is not None and id_persona == tirador:
        return cfg.COLOR_DISPARO, cfg.TEXTO_TIRADOR
    estado = memoria.estado_de(id_persona)
    if estado in cfg.ESTADOS_VISUALES:
        return cfg.ESTADOS_VISUALES[estado]["color"], cfg.ESTADOS_VISUALES[estado]["texto"]
    if postura_alerta:
        return cfg.COLOR_ALERTA, cfg.TEXTO_POSTURA
    return cfg.COLOR_CAJA, None


def dibujar_personas(frame, resultado, nombres: dict, ids: list, posturas: list, memoria,
                     tirador=None, latido=0.0):
    """Cajas de persona con el color de su gravedad y, debajo, la evidencia que se acumula.
    La caja del posible tirador (ID `tirador`) va en rojo y su grosor late con `latido` (0 a 1)."""
    for i, caja in enumerate(resultado.boxes):
        color, texto = _color_persona(ids[i], i < len(posturas) and posturas[i], memoria, tirador)
        xyxy = tuple(map(int, caja.xyxy[0].tolist()))
        etiqueta = f"{nombres[int(caja.cls[0])]} {float(caja.conf[0]) * 100:.0f}%"
        es_tirador = tirador is not None and ids[i] == tirador
        dibujar_caja(frame, xyxy, color, etiqueta, texto, 3 + round(4 * latido) if es_tirador else 2)

        x1, y2 = xyxy[0], xyxy[3]
        for n, (tipo, valor) in enumerate(memoria.barras_evidencia(ids[i])):
            _rotulo(frame, f"Evidencia {tipo}: {valor * 100:.0f}%", x1, y2 + 24 * (n + 1),
                    cfg.COLOR_EVIDENCIA, 0.5, 1)
    return frame


def dibujar_esqueletos(frame, resultado, ids: list, posturas: list, memoria, tirador=None):
    """Esqueleto de cada persona, del mismo color que su caja: una persona, un color."""
    if resultado.keypoints is None or resultado.keypoints.xy.numel() == 0:
        return frame

    puntos = resultado.keypoints.xy.cpu().numpy()
    confianzas = resultado.keypoints.conf.cpu().numpy()

    for i, (pts, conf) in enumerate(zip(puntos, confianzas)):
        color, _ = _color_persona(ids[i], i < len(posturas) and posturas[i], memoria, tirador)
        for a, b in cfg.ESQUELETO:
            if conf[a] >= cfg.UMBRAL_KEYPOINT and conf[b] >= cfg.UMBRAL_KEYPOINT:
                cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])), color, 2, cv2.LINE_AA)
        for (x, y), c in zip(pts, conf):
            if c >= cfg.UMBRAL_KEYPOINT:
                cv2.circle(frame, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
    return frame


def dibujar_armamento(frame, detecciones: list):
    """detecciones: [(xyxy, nombre, confianza, tipo 'fuego'|'blanca')]."""
    for xyxy, nombre, confianza, tipo in detecciones:
        if tipo == "fuego":
            color, texto = cfg.COLOR_OBJ_ARMA_FUEGO, cfg.TEXTO_OBJ_ARMA_FUEGO
        else:
            color, texto = cfg.COLOR_OBJ_ARMA_BLANCA, cfg.TEXTO_OBJ_ARMA_BLANCA
        dibujar_caja(frame, xyxy, color, f"{nombre} {confianza * 100:.0f}%", texto)
    return frame


def dibujar_disparo(frame, aviso, tirador, latido=0.0):
    """Mientras dura el aviso de un disparo: borde rojo cuyo grosor late con `latido` (0 a 1) y cartel
    arriba al centro con la puntuación y el posible tirador. Sin aviso (None) no dibuja nada."""
    if aviso is None:
        return frame
    alto_frame, ancho_frame = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (ancho_frame - 1, alto_frame - 1), cfg.COLOR_DISPARO, 6 + round(10 * latido))
    linea1 = f"{cfg.TEXTO_DISPARO} {aviso * 100:.0f}%"
    linea2 = f"POSIBLE TIRADOR: ID {tirador}" if tirador is not None else cfg.TEXTO_SIN_TIRADOR
    (ancho1, alto1), _ = cv2.getTextSize(linea1, FUENTE, 1.1, 3)
    (ancho2, alto2), base2 = cv2.getTextSize(linea2, FUENTE, 0.8, 2)
    centro, mitad = ancho_frame // 2, max(ancho1, ancho2) // 2 + 14
    y1 = 80 + 14 + alto1  # Línea base de cada renglón; el cartel empieza en y = 80, bajo el panel técnico
    y2 = y1 + 16 + alto2
    cv2.rectangle(frame, (centro - mitad, 80), (centro + mitad, y2 + base2 + 10), cfg.COLOR_DISPARO, -1)
    cv2.putText(frame, linea1, (centro - ancho1 // 2, y1), FUENTE, 1.1, cfg.BLANCO, 3, cv2.LINE_AA)
    cv2.putText(frame, linea2, (centro - ancho2 // 2, y2), FUENTE, 0.8, cfg.BLANCO, 2, cv2.LINE_AA)
    return frame


def dibujar_panel(frame, fps_video: float, fps_ia: float, dispositivo: str, nivel=None):
    """Panel técnico arriba a la izquierda, sobre el video oscurecido: FPS y dispositivo y, si hay
    oído, su medidor de disparo (blanco; rojo al pasar el umbral, cuya marca se ve siempre)."""
    texto = f"VIDEO {fps_video:.0f} FPS | IA {fps_ia:.0f} FPS | {dispositivo}"
    (ancho, _), _ = cv2.getTextSize(texto, FUENTE, 0.6, 2)
    zona = frame[:38 if nivel is None else 66, :max(ancho, 330) + 20]
    zona[:] = cv2.convertScaleAbs(zona, alpha=cfg.OSCURECER_PANEL)
    cv2.putText(frame, texto, (10, 26), FUENTE, 0.6, cfg.BLANCO, 2, cv2.LINE_AA)
    if nivel is not None:
        nivel = nivel if math.isfinite(nivel) else 0.0  # Un audio corrupto (NaN) no debe tumbar la demo
        x, y, largo = 70, 42, 200
        color = cfg.ROJO if nivel >= cfg.UMBRAL_DISPARO else cfg.BLANCO
        cv2.putText(frame, "OIDO", (10, 56), FUENTE, 0.55, cfg.BLANCO, 1, cv2.LINE_AA)
        lleno = round(largo * min(max(nivel, 0.0), 1.0))
        if lleno:
            cv2.rectangle(frame, (x, y), (x + lleno, y + 14), color, -1)
        cv2.rectangle(frame, (x, y), (x + largo, y + 14), cfg.GRIS, 1)
        umbral = x + round(largo * cfg.UMBRAL_DISPARO)
        cv2.line(frame, (umbral, y - 4), (umbral, y + 18), cfg.BLANCO, 2)
        cv2.putText(frame, f"{nivel * 100:.0f}%", (x + largo + 10, 56), FUENTE, 0.55, color, 1, cv2.LINE_AA)
    return frame

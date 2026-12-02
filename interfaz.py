"""
interfaz.py - Todo el dibujado con OpenCV.

Solo dibuja: no ejecuta inferencia ni modifica el estado de amenazas. Recibe los
resultados ya procesados (IDs, posturas, detecciones) y consulta una MemoriaAmenazas en
modo lectura para pintar el semáforo de riesgo.
"""

import cv2

import config as cfg


def dibujar_caja(frame, caja, color, etiqueta, texto_alerta=None):
    """Caja + etiqueta de confianza y, opcionalmente, el texto de alerta encima."""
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


def dibujar_personas(frame, resultado, nombres: dict, ids: list, posturas: list, memoria):
    """Cajas de persona con semáforo (estado > postura > normal) y barras de evidencia."""
    for i, caja in enumerate(resultado.boxes):
        postura_alerta = i < len(posturas) and posturas[i]
        estado_actual = memoria.estado_de(ids[i])

        if estado_actual in cfg.ESTADOS_VISUALES:
            color = cfg.ESTADOS_VISUALES[estado_actual]["color"]
            texto = cfg.ESTADOS_VISUALES[estado_actual]["texto"]
        elif postura_alerta:
            color, texto = cfg.COLOR_ALERTA, cfg.TEXTO_POSTURA
        else:
            color, texto = cfg.COLOR_CAJA, None

        xyxy = tuple(map(int, caja.xyxy[0].tolist()))
        etiqueta = f"{nombres[int(caja.cls[0])]} {float(caja.conf[0]) * 100:.0f}%"
        dibujar_caja(frame, xyxy, color, etiqueta, texto)

        x1, y2 = xyxy[0], xyxy[3]
        for n, (tipo, valor) in enumerate(memoria.barras_evidencia(ids[i])):
            cv2.putText(frame, f"[Evidencia {tipo}: {valor * 100:.0f}%]", (x1, y2 + 20 + 22 * n),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, cfg.COLOR_EVIDENCIA, 2, cv2.LINE_AA)
    return frame


def dibujar_esqueletos(frame, resultado, ids: list, posturas: list, memoria):
    """Esqueleto de cada persona: color del estado de riesgo, o rojo si la postura alerta."""
    if resultado.keypoints is None or resultado.keypoints.xy.numel() == 0:
        return frame

    puntos = resultado.keypoints.xy.cpu().numpy()
    confianzas = resultado.keypoints.conf.cpu().numpy()

    for i, (pts, conf) in enumerate(zip(puntos, confianzas)):
        postura_alerta = i < len(posturas) and posturas[i]
        estado_actual = memoria.estado_de(ids[i])
        if estado_actual in cfg.ESTADOS_VISUALES:   # Estado de riesgo: prioridad sobre la postura
            color_hueso = color_punto = cfg.ESTADOS_VISUALES[estado_actual]["color"]
        else:
            color_hueso = cfg.COLOR_ALERTA if postura_alerta else cfg.COLOR_HUESO
            color_punto = cfg.COLOR_ALERTA if postura_alerta else cfg.COLOR_KEYPOINT

        for a, b in cfg.ESQUELETO:
            if conf[a] >= cfg.UMBRAL_KEYPOINT and conf[b] >= cfg.UMBRAL_KEYPOINT:
                cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])),
                         color_hueso, 2, cv2.LINE_AA)
        for (x, y), c in zip(pts, conf):
            if c >= cfg.UMBRAL_KEYPOINT:
                cv2.circle(frame, (int(x), int(y)), 4, color_punto, -1, cv2.LINE_AA)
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


def dibujar_oido(frame, nivel, aviso):
    """Nivel actual del oído bajo los FPS y, tras un disparo, un aviso rojo grande arriba al centro."""
    if nivel is not None:
        cv2.putText(frame, f"Oido: {nivel * 100:.0f}%", (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    if aviso is not None:
        texto = f"{cfg.TEXTO_DISPARO} {aviso * 100:.0f}%"
        (ancho, alto), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        x, y = max((frame.shape[1] - ancho) // 2, 12), 90 + alto
        cv2.rectangle(frame, (x - 12, y - alto - 12), (x + ancho + 12, y + base + 10), cfg.COLOR_DISPARO, -1)
        cv2.putText(frame, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    return frame


def dibujar_fps(frame, fps_video: float, fps_ia: float):
    """FPS del video y de la IA (promediados) en rojo, esquina superior izquierda."""
    cv2.putText(frame, f"Video {fps_video:.0f} FPS | IA {fps_ia:.0f} FPS", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    return frame

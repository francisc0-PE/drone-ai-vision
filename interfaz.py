"""
interfaz.py - Todo el dibujado con OpenCV.

Solo dibuja: no ejecuta inferencia ni modifica el estado de amenazas. Recibe los
resultados ya procesados (IDs, posturas, detecciones) y consulta estado.py en
modo lectura para pintar el semáforo de riesgo.
"""

import cv2

import config as cfg
import estado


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


def dibujar_personas(frame, resultado, nombres: dict, ids: list, posturas: list):
    """Cajas de persona con semáforo (estado > postura > normal) y barras de sospecha."""
    for i, caja in enumerate(resultado.boxes):
        postura_alerta = i < len(posturas) and posturas[i]
        estado_actual = estado.estado_de(ids[i])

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
        for n, (tipo, valor) in enumerate(estado.barras_sospecha(ids[i])):
            cv2.putText(frame, f"[Sospecha {tipo}: {valor * 100:.0f}%]", (x1, y2 + 20 + 22 * n),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, cfg.COLOR_SOSPECHA, 2, cv2.LINE_AA)
    return frame


def dibujar_esqueletos(frame, resultado, ids: list, posturas: list):
    """Esqueleto de cada persona: color del estado de riesgo, o rojo si la postura alerta."""
    if resultado.keypoints is None or resultado.keypoints.xy.numel() == 0:
        return frame

    puntos = resultado.keypoints.xy.cpu().numpy()
    confianzas = resultado.keypoints.conf.cpu().numpy()

    for i, (pts, conf) in enumerate(zip(puntos, confianzas)):
        postura_alerta = i < len(posturas) and posturas[i]
        estado_actual = estado.estado_de(ids[i])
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
    """detecciones: [(xyxy, nombre, confianza, tipo 'fuego'|'blanca', id_track)]."""
    for xyxy, nombre, confianza, tipo, id_track in detecciones:
        if tipo == "fuego":
            color, texto = cfg.COLOR_OBJ_ARMA_FUEGO, cfg.TEXTO_OBJ_ARMA_FUEGO
        else:
            color, texto = cfg.COLOR_OBJ_ARMA_BLANCA, cfg.TEXTO_OBJ_ARMA_BLANCA
        prefijo = f"[ID: {id_track}] " if id_track is not None else ""
        dibujar_caja(frame, xyxy, color, f"{prefijo}{nombre} {confianza * 100:.0f}%", texto)
    return frame


def dibujar_gorras(frame, detecciones: list):
    """detecciones: [(xyxy, nombre, confianza)]."""
    for xyxy, nombre, confianza in detecciones:
        dibujar_caja(frame, xyxy, cfg.COLOR_SOSPECHOSO, f"{nombre} {confianza * 100:.0f}%")
    return frame


def dibujar_fps(frame, fps: float):
    """FPS en rojo, esquina superior izquierda."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    return frame

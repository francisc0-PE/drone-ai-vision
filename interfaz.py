"""
interfaz.py - Todo el dibujado con OpenCV.

Solo dibuja: no ejecuta inferencia ni modifica el estado de amenazas. Recibe los
resultados ya procesados (IDs, posturas, detecciones) y consulta una MemoriaAmenazas en
modo lectura. El color indica la gravedad: verde normal, amarillo precaución, naranja arma
blanca, rojo arma de fuego y disparo. Los datos técnicos van en blanco sobre un panel oscuro.
"""

import cv2

import config as cfg

FUENTE = cv2.FONT_HERSHEY_SIMPLEX


def _rotulo(frame, texto, x, y, color, escala, grosor):
    """Texto sobre un rótulo de su color con el borde inferior en y; devuelve el borde superior.

    La letra es negra sobre colores claros y blanca sobre oscuros (luminancia BT.601).
    """
    (ancho, alto), base = cv2.getTextSize(texto, FUENTE, escala, grosor)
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


def _color_persona(id_persona, postura_alerta, memoria):
    """(color, texto) de una persona según su gravedad: estado de riesgo > manos alzadas > normal."""
    estado = memoria.estado_de(id_persona)
    if estado in cfg.ESTADOS_VISUALES:
        return cfg.ESTADOS_VISUALES[estado]["color"], cfg.ESTADOS_VISUALES[estado]["texto"]
    if postura_alerta:
        return cfg.COLOR_ALERTA, cfg.TEXTO_POSTURA
    return cfg.COLOR_CAJA, None


def dibujar_personas(frame, resultado, nombres: dict, ids: list, posturas: list, memoria):
    """Cajas de persona con el color de su gravedad y, debajo, la evidencia que se acumula."""
    for i, caja in enumerate(resultado.boxes):
        color, texto = _color_persona(ids[i], i < len(posturas) and posturas[i], memoria)
        xyxy = tuple(map(int, caja.xyxy[0].tolist()))
        etiqueta = f"{nombres[int(caja.cls[0])]} {float(caja.conf[0]) * 100:.0f}%"
        dibujar_caja(frame, xyxy, color, etiqueta, texto)

        x1, y2 = xyxy[0], xyxy[3]
        for n, (tipo, valor) in enumerate(memoria.barras_evidencia(ids[i])):
            _rotulo(frame, f"Evidencia {tipo}: {valor * 100:.0f}%", x1, y2 + 24 * (n + 1),
                    cfg.COLOR_EVIDENCIA, 0.5, 1)
    return frame


def dibujar_esqueletos(frame, resultado, ids: list, posturas: list, memoria):
    """Esqueleto de cada persona, del mismo color que su caja: una persona, un color."""
    if resultado.keypoints is None or resultado.keypoints.xy.numel() == 0:
        return frame

    puntos = resultado.keypoints.xy.cpu().numpy()
    confianzas = resultado.keypoints.conf.cpu().numpy()

    for i, (pts, conf) in enumerate(zip(puntos, confianzas)):
        color, _ = _color_persona(ids[i], i < len(posturas) and posturas[i], memoria)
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


def dibujar_oido(frame, aviso):
    """Tras un disparo, un aviso rojo grande arriba al centro (el nivel va en el panel técnico)."""
    if aviso is not None:
        texto = f"{cfg.TEXTO_DISPARO} {aviso * 100:.0f}%"
        (ancho, alto), base = cv2.getTextSize(texto, FUENTE, 1.1, 3)
        x, y = max((frame.shape[1] - ancho) // 2, 12), 90 + alto
        cv2.rectangle(frame, (x - 12, y - alto - 12), (x + ancho + 12, y + base + 10), cfg.COLOR_DISPARO, -1)
        cv2.putText(frame, texto, (x, y), FUENTE, 1.1, cfg.BLANCO, 3, cv2.LINE_AA)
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

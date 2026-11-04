"""
estado.py - Memoria de amenazas y Matriz de Escalada.

Guarda, por ID de tracking de persona:
  - amenazas_activas: estado de riesgo vigente (persiste aunque el objeto deje de verse).
  - acumuladores_*:   evidencia acumulada (suma de confianzas) por tipo de objeto.

Matriz de escalada (un estado solo lo sobrescribe otro de MAYOR prioridad):
    ARMA_FUEGO (3) > ARMA_BLANCA (2) > SOSPECHOSO (1)
Así, un cuchillo sube a alguien de SOSPECHOSO a ARMA_BLANCA, un arma de fuego
sobrescribe cualquiera, y una gorra nunca degrada un estado mayor.
"""

import config as cfg

amenazas_activas = {}          # {id_persona: ESTADO_*}
acumuladores_arma_fuego = {}   # {id_persona: suma de confianzas}
acumuladores_cuchillo = {}
acumuladores_gorra = {}

# Ronda en que cada persona recibió evidencia por última vez (clave por acumulador)
_ultima_evidencia = {
    id(acumuladores_arma_fuego): {},
    id(acumuladores_cuchillo): {},
    id(acumuladores_gorra): {},
}
_ronda = 0

# Memoria global de detecciones críticas, independiente del ID del tracker
alerta_global_activa = False
_ronda_ultima_arma = [0]   # Última ronda con cualquier arma en escena
_portando = {}             # {id_persona: (estado_por_arma, ronda)}: quién sostiene un arma ahora con señal del objeto que sostiene cada estado: {(id_persona, estado): ronda}
_ultima_senal = {}
_ACUMULADOR_DE_ESTADO = {
    cfg.ESTADO_ARMA_FUEGO: acumuladores_arma_fuego,
    cfg.ESTADO_ARMA_BLANCA: acumuladores_cuchillo,
    cfg.ESTADO_SOSPECHOSO: acumuladores_gorra,
}

# Estados rojos/azules confirmados por arma: permanentes, nunca se degradan ni se borran.
# SOSPECHOSO (gorra) no está aquí: sigue sujeto a amnistía por ser un indicio débil.
ESTADOS_PERMANENTES = frozenset({cfg.ESTADO_ARMA_FUEGO, cfg.ESTADO_ARMA_BLANCA})


def _amnistia() -> None:
    """Degrada estados NO permanentes (SOSPECHOSO) cuyo objeto lleva RONDAS_AMNISTIA sin verse."""
    for id_persona, estado_actual in list(amenazas_activas.items()):
        if estado_actual in ESTADOS_PERMANENTES:
            continue
        ultima = _ultima_senal.get((id_persona, estado_actual), _ronda)
        if _ronda - ultima > cfg.RONDAS_AMNISTIA:
            del amenazas_activas[id_persona]
            _ultima_senal.pop((id_persona, estado_actual), None)
            _ACUMULADOR_DE_ESTADO[estado_actual].pop(id_persona, None)
            _ultima_evidencia[id(_ACUMULADOR_DE_ESTADO[estado_actual])].pop(id_persona, None)


def avanzar_ronda() -> None:
    """Llamar una vez por inferencia auxiliar: decae evidencia no confirmada y aplica amnistía.

    - Los estados de arma de fuego/blanca confirmados son PERMANENTES: ni decaen ni se borran.
    - Los acumuladores de personas con estado permanente se congelan (no decaen).
    - El resto de evidencia pierde DECAIMIENTO_EVIDENCIA por ronda tras RONDAS_GRACIA_EVIDENCIA
      sin nuevas detecciones; SOSPECHOSO se degrada tras RONDAS_AMNISTIA.
    """
    global _ronda, alerta_global_activa
    _ronda += 1
    _amnistia()
    # Amnistía global lenta: sin ningún arma en escena durante RONDAS_AMNISTIA_GLOBAL, se apaga
    if alerta_global_activa and _ronda - _ronda_ultima_arma[0] > cfg.RONDAS_AMNISTIA_GLOBAL:
        alerta_global_activa = False
    for id_persona in [i for i, (_, r) in _portando.items() if _ronda - r > 1]:
        del _portando[id_persona]   # Ya no sostiene el arma: libera memoria
    for acumulador in (acumuladores_arma_fuego, acumuladores_cuchillo, acumuladores_gorra):
        vistas = _ultima_evidencia[id(acumulador)]
        for id_persona in list(acumulador):
            if amenazas_activas.get(id_persona) in ESTADOS_PERMANENTES:
                continue  # Amenaza confirmada: su evidencia queda congelada
            if _ronda - vistas.get(id_persona, _ronda) <= cfg.RONDAS_GRACIA_EVIDENCIA:
                continue
            acumulador[id_persona] -= cfg.DECAIMIENTO_EVIDENCIA
            if acumulador[id_persona] <= 0:
                del acumulador[id_persona]
                vistas.pop(id_persona, None)


def _acumular(acumulador: dict, id_persona: int, confianza: float) -> float:
    _ultima_evidencia[id(acumulador)][id_persona] = _ronda
    acumulador[id_persona] = acumulador.get(id_persona, 0.0) + confianza
    return acumulador[id_persona]


def _escalar(id_persona: int, nuevo_estado: str) -> None:
    """Aplica el nuevo estado solo si supera en prioridad al actual."""
    global alerta_global_activa
    actual = amenazas_activas.get(id_persona)
    if cfg.PRIORIDAD_ESTADOS[nuevo_estado] > cfg.PRIORIDAD_ESTADOS.get(actual, 0):
        amenazas_activas[id_persona] = nuevo_estado
    if nuevo_estado in ESTADOS_PERMANENTES:
        alerta_global_activa = True   # Independiente del ID: sobrevive a cortes de cámara
        _ronda_ultima_arma[0] = _ronda


def notificar_arma_en_escena() -> None:
    """Llamar por cada arma detectada (tenga dueño o no): mantiene viva la alerta global."""
    _ronda_ultima_arma[0] = _ronda


def _registrar(acumulador: dict, estado_objetivo: str, umbral: float,
               id_persona: int, confianza: float, incremento_min: float = 0.0,
               incremento_fijo: float = None) -> None:
    # La señal se anota con cada detección, incluso si el estado ya está confirmado:
    # mientras el objeto siga visible en sus manos, la amnistía no corre.
    _ultima_senal[(id_persona, estado_objetivo)] = _ronda
    if estado_objetivo in ESTADOS_PERMANENTES:
        _portando[id_persona] = (estado_objetivo, _ronda)   # Sostiene un arma ahora mismo
    if incremento_fijo is not None:
        # Incremento fijo, independiente de la confianza de YOLO, y como máximo una vez por
        # persona y ronda: detecciones duplicadas del mismo arma no aceleran la confirmación.
        if _ultima_evidencia[id(acumulador)].get(id_persona) == _ronda and id_persona in acumulador:
            return
        suma = _acumular(acumulador, id_persona, incremento_fijo)
    else:
        suma = _acumular(acumulador, id_persona, max(confianza, incremento_min))
    if suma >= umbral:
        _escalar(id_persona, estado_objetivo)


def registrar_arma_fuego(id_persona: int, confianza: float) -> None:
    _registrar(acumuladores_arma_fuego, cfg.ESTADO_ARMA_FUEGO,
               cfg.UMBRAL_ASOCIACION_ARMA, id_persona, confianza,
               incremento_fijo=cfg.INCREMENTO_FIJO_ARMA_FUEGO)


def registrar_cuchillo(id_persona: int, confianza: float) -> None:
    _registrar(acumuladores_cuchillo, cfg.ESTADO_ARMA_BLANCA,
               cfg.UMBRAL_ASOCIACION_CUCHILLO, id_persona, confianza,
               incremento_fijo=cfg.INCREMENTO_FIJO_ARMA_BLANCA)


def registrar_gorra(id_persona: int, confianza: float) -> None:
    _registrar(acumuladores_gorra, cfg.ESTADO_SOSPECHOSO,
               cfg.UMBRAL_ASOCIACION_GORRA, id_persona, confianza,
               incremento_min=cfg.INCREMENTO_MIN_GORRA)


def estado_de(id_persona):
    """Estado vigente de la persona, o None (también si el ID aún no existe).

    Fallback visual: si la alerta global está activa y esta persona sostiene un arma ahora
    mismo (asociación por muñecas) pero su acumulador aún no confirma (ID nuevo tras un corte
    de cámara), hereda el estado de su arma. No se guarda: es solo presentación.
    """
    propio = amenazas_activas.get(id_persona)
    if alerta_global_activa and id_persona in _portando:
        estado_arma, ronda = _portando[id_persona]
        if _ronda - ronda <= 1 and cfg.PRIORIDAD_ESTADOS[estado_arma] > cfg.PRIORIDAD_ESTADOS.get(propio, 0):
            return estado_arma
    return propio


def barras_sospecha(id_persona) -> list:
    """Barras [(tipo, valor)] aún pendientes: las que ya no pueden escalar el estado se ocultan."""
    estado = estado_de(id_persona)
    barras = []
    if estado != cfg.ESTADO_ARMA_FUEGO and id_persona in acumuladores_arma_fuego:
        barras.append(("arma", acumuladores_arma_fuego[id_persona]))
    if (estado not in (cfg.ESTADO_ARMA_FUEGO, cfg.ESTADO_ARMA_BLANCA)
            and id_persona in acumuladores_cuchillo):
        barras.append(("cuchillo", acumuladores_cuchillo[id_persona]))
    if estado is None and id_persona in acumuladores_gorra:
        barras.append(("gorra", acumuladores_gorra[id_persona]))
    return barras

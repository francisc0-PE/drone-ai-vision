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


def _acumular(acumulador: dict, id_persona: int, confianza: float) -> float:
    acumulador[id_persona] = acumulador.get(id_persona, 0.0) + confianza
    return acumulador[id_persona]


def _escalar(id_persona: int, nuevo_estado: str) -> None:
    """Aplica el nuevo estado solo si supera en prioridad al actual."""
    actual = amenazas_activas.get(id_persona)
    if cfg.PRIORIDAD_ESTADOS[nuevo_estado] > cfg.PRIORIDAD_ESTADOS.get(actual, 0):
        amenazas_activas[id_persona] = nuevo_estado


def registrar_arma_fuego(id_persona: int, confianza: float) -> None:
    if _acumular(acumuladores_arma_fuego, id_persona, confianza) >= cfg.UMBRAL_ASOCIACION_ARMA:
        _escalar(id_persona, cfg.ESTADO_ARMA_FUEGO)


def registrar_cuchillo(id_persona: int, confianza: float) -> None:
    if _acumular(acumuladores_cuchillo, id_persona, confianza) >= cfg.UMBRAL_ASOCIACION_CUCHILLO:
        _escalar(id_persona, cfg.ESTADO_ARMA_BLANCA)


def registrar_gorra(id_persona: int, confianza: float) -> None:
    if _acumular(acumuladores_gorra, id_persona, confianza) >= cfg.UMBRAL_ASOCIACION_GORRA:
        _escalar(id_persona, cfg.ESTADO_SOSPECHOSO)


def estado_de(id_persona):
    """Estado vigente de la persona, o None (también si el ID aún no existe)."""
    return amenazas_activas.get(id_persona)


def barras_sospecha(id_persona) -> list:
    """Barras [(tipo, valor)] aún pendientes: las que ya no pueden escalar el estado se ocultan."""
    estado = amenazas_activas.get(id_persona)
    barras = []
    if estado != cfg.ESTADO_ARMA_FUEGO and id_persona in acumuladores_arma_fuego:
        barras.append(("arma", acumuladores_arma_fuego[id_persona]))
    if (estado not in (cfg.ESTADO_ARMA_FUEGO, cfg.ESTADO_ARMA_BLANCA)
            and id_persona in acumuladores_cuchillo):
        barras.append(("cuchillo", acumuladores_cuchillo[id_persona]))
    if estado is None and id_persona in acumuladores_gorra:
        barras.append(("gorra", acumuladores_gorra[id_persona]))
    return barras

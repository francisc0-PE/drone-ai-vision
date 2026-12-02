"""
estado.py - Memoria de amenazas y Matriz de Escalada, encapsuladas en MemoriaAmenazas.

Toda la información vive en la instancia (no hay estado global de módulo):
  - estado confirmado por ID de persona hasta su descarte por el operador;
  - un ID descartado deja de acumular evidencia durante la sesión;
  - evidencia acumulada por tipo de arma, con periodo de gracia y decaimiento;
  - alerta global independiente del ID del tracker, con su propia amnistía lenta.

Matriz de escalada (un estado solo lo sobrescribe otro de MAYOR prioridad):
    ARMA_FUEGO (2) > ARMA_BLANCA (1)

Toda detección es un indicio para REVISIÓN HUMANA, no una conclusión sobre la persona.
"""

import config as cfg


class MemoriaAmenazas:
    """Memoria de amenazas por ID de tracking, con evidencia, decaimiento y alerta global."""

    def __init__(self) -> None:
        self._ronda = 0
        self._estados = {}  # {id_persona: ESTADO_*} confirmados
        self._eventos = []
        self._descartadas = set()
        # {estado: {id_persona: evidencia}} y la ronda de su última actualización
        self._evidencia = {estado: {} for estado in cfg.PARAMETROS_ESTADO}
        self._ultima_evidencia = {estado: {} for estado in cfg.PARAMETROS_ESTADO}
        self._portando = {}  # {id_persona: (estado_del_arma, ronda)}: quién sostiene un arma ahora
        self._alerta_global = False
        self._ronda_ultima_arma = 0

    # -------------------------------------------------------------- Consulta
    @property
    def alerta_global_activa(self) -> bool:
        return self._alerta_global

    def estado_de(self, id_persona):
        """Estado vigente de la persona, o None (también si el ID aún no existe).

        Fallback visual: con la alerta global activa, una persona que sostiene un arma ahora
        mismo (asociación por muñecas) pero cuya evidencia aún no confirma (ID nuevo tras un
        corte de cámara) hereda el estado de su arma. No se guarda: es solo presentación.
        """
        propio = self._estados.get(id_persona)
        if (self._alerta_global and id_persona in self._portando
                and id_persona not in self._descartadas):  # Un descarte se respeta toda la sesión
            estado_arma, ronda = self._portando[id_persona]
            if (self._ronda - ronda <= 1
                    and self._prioridad(estado_arma) > self._prioridad(propio)):
                return estado_arma
        return propio

    def barras_evidencia(self, id_persona) -> list:
        """Barras [(etiqueta, valor)] aún pendientes: las que ya no pueden escalar se ocultan."""
        estado = self.estado_de(id_persona)
        etiquetas = {cfg.ESTADO_ARMA_FUEGO: "arma de fuego", cfg.ESTADO_ARMA_BLANCA: "arma blanca"}
        barras = []
        for objetivo, etiqueta in etiquetas.items():
            if self._prioridad(estado) >= self._prioridad(objetivo):
                continue
            valor = self._evidencia[objetivo].get(id_persona)
            if valor is not None:
                barras.append((etiqueta, valor))
        return barras

    def probable_tirador(self, ids):
        """De las personas a la vista (ids), la de más señales de arma de fuego, o None si nadie tiene.

        Señal: estado ARMA_FUEGO confirmado > la sostiene ahora (asociación por muñecas) > evidencia
        acumulada, y cada criterio desempata al anterior: entre dos confirmadas gana la que tiene el
        arma en la mano. Solo es presentación: un disparo no cambia estados.
        """
        fuego = cfg.ESTADO_ARMA_FUEGO
        senales = {}
        for id_persona in ids:
            confirmada = self._estados.get(id_persona) == fuego
            sosteniendo = self._portando.get(id_persona, (None,))[0] == fuego
            evidencia = self._evidencia[fuego].get(id_persona, 0.0)
            if confirmada or sosteniendo or evidencia > 0:
                senales[id_persona] = (confirmada, sosteniendo, evidencia)
        return max(senales, key=senales.get) if senales else None

    # -------------------------------------------------------------- Ciclo de rondas
    def avanzar_ronda(self) -> None:
        """Llamar una vez por inferencia del modelo de armamento.

        Decae la evidencia no confirmada, libera portadores obsoletos y apaga la alerta global
        tras RONDAS_AMNISTIA_GLOBAL rondas sin armas en escena. Los estados confirmados son
        permanentes: no decaen ni se borran, y su evidencia queda congelada.
        """
        self._ronda += 1
        if (self._alerta_global
                and self._ronda - self._ronda_ultima_arma > cfg.RONDAS_AMNISTIA_GLOBAL):
            self._alerta_global = False
        for id_persona in [i for i, (_, r) in self._portando.items() if self._ronda - r > 1]:
            del self._portando[id_persona]
        for estado, acumulador in self._evidencia.items():
            vistas = self._ultima_evidencia[estado]
            for id_persona in list(acumulador):
                if id_persona in self._estados:
                    continue  # Confirmada: evidencia congelada
                if self._ronda - vistas.get(id_persona, self._ronda) <= cfg.RONDAS_GRACIA_EVIDENCIA:
                    continue
                acumulador[id_persona] -= cfg.DECAIMIENTO_EVIDENCIA
                if acumulador[id_persona] <= 0:
                    del acumulador[id_persona]
                    vistas.pop(id_persona, None)

    def notificar_arma_en_escena(self) -> None:
        """Llamar por cada arma detectada (tenga dueño o no): mantiene viva la alerta global."""
        self._ronda_ultima_arma = self._ronda

    # -------------------------------------------------------------- Registro de evidencia
    def registrar_arma(self, id_persona: int, estado_objetivo: str) -> None:
        """Suma el incremento fijo del arma si la muñeca de la persona la tiene en su radio.

        El incremento no usa la confianza de YOLO y se aplica como máximo una vez por persona,
        arma y ronda: detecciones duplicadas no aceleran la confirmación.
        """
        # Quién sostiene un arma se anota siempre: así un disparo señala al posible tirador aunque su
        # alerta se haya descartado ('d'); el descarte solo corta la evidencia y la escalada
        self._portando[id_persona] = (estado_objetivo, self._ronda)
        if id_persona in self._descartadas:
            return
        umbral, incremento = cfg.PARAMETROS_ESTADO[estado_objetivo]
        vistas = self._ultima_evidencia[estado_objetivo]
        acumulador = self._evidencia[estado_objetivo]
        if vistas.get(id_persona) == self._ronda and id_persona in acumulador:
            return
        vistas[id_persona] = self._ronda
        acumulador[id_persona] = acumulador.get(id_persona, 0.0) + incremento
        if acumulador[id_persona] >= umbral:
            self._escalar(id_persona, estado_objetivo)

    def sacar_eventos(self) -> list:
        """Entrega los cambios de estado pendientes una sola vez."""
        pendientes = self._eventos
        self._eventos = []
        return pendientes

    def descartar(self) -> list:
        """Descarta todas las alertas confirmadas y devuelve sus IDs y estados."""
        descartados = list(self._estados.items())
        for id_persona, _ in descartados:
            self._descartadas.add(id_persona)
            del self._estados[id_persona]
            for estado in self._evidencia:
                self._evidencia[estado].pop(id_persona, None)
                self._ultima_evidencia[estado].pop(id_persona, None)
            self._portando.pop(id_persona, None)
        self._alerta_global = False
        return descartados

    # -------------------------------------------------------------- Internos
    @staticmethod
    def _prioridad(estado) -> int:
        return cfg.PRIORIDAD_ESTADOS.get(estado, 0)

    def _escalar(self, id_persona: int, nuevo_estado: str) -> None:
        """Aplica el nuevo estado solo si supera en prioridad al actual y activa la alerta global."""
        if self._prioridad(nuevo_estado) > self._prioridad(self._estados.get(id_persona)):
            self._estados[id_persona] = nuevo_estado
            self._eventos.append({"id_persona": id_persona, "estado": nuevo_estado, "ronda": self._ronda})
        self._alerta_global = True  # Independiente del ID: sobrevive a cortes de cámara
        self._ronda_ultima_arma = self._ronda

"""Pruebas del motor de IA en paralelo y del medidor de FPS, sin modelos."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motor import MedidorFPS, MotorIA


def esperar(condicion, segundos=3.0):
    limite = time.monotonic() + segundos
    while not condicion():
        assert time.monotonic() < limite, "tiempo agotado"
        time.sleep(0.005)


def probar_ultimo_dato():
    vistos = []

    def procesar(dato):
        time.sleep(0.05)
        vistos.append(dato)
        return dato * 10

    motor = MotorIA(procesar)
    try:
        for i in range(10):
            motor.enviar(i)
            time.sleep(0.01)
        esperar(lambda: motor.resultado()[0] == 90)
        # Procesa siempre el más reciente: salta los intermedios y nunca vuelve atrás
        assert vistos[-1] == 9 and len(vistos) < 10 and vistos == sorted(vistos)
    finally:
        motor.cerrar()
    assert not motor._hilo.is_alive()


def probar_error():
    def procesar(_dato):
        raise ValueError("fallo")

    motor = MotorIA(procesar)
    motor.enviar(1)

    def fallo_visible():
        try:
            motor.resultado()
        except RuntimeError as error:
            return isinstance(error.__cause__, ValueError)
        return False

    try:
        esperar(fallo_visible)
    finally:
        motor.cerrar()


def probar_medidor():
    reloj = [0.0]
    medidor = MedidorFPS(reloj=lambda: reloj[0])
    assert medidor.fps == 0.0
    for k in range(31):
        reloj[0] = k / 30
        medidor.marcar()
    assert abs(medidor.fps - 30.0) < 1e-6


if __name__ == "__main__":
    probar_ultimo_dato()
    probar_error()
    probar_medidor()
    print("Pruebas del motor OK")

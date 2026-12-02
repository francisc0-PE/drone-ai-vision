"""Pruebas de muestreo y validación sin dependencias de pruebas."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "herramientas"))
from etiquetar import validar_etiqueta
from extraer_fotogramas import indices_uniformes


def probar_indices():
    assert indices_uniformes(100, 4) == [5, 35, 64, 94]
    assert indices_uniformes(100, 1) == [49]
    assert indices_uniformes(3, 5) == [0, 1, 2]
    assert indices_uniformes(0, 4) == []
    assert indices_uniformes(80, 0) == []
    for total in range(1, 110):
        margen = total // 20
        indices = indices_uniformes(total, 17)
        assert len(indices) == min(17, total - 2 * margen)
        assert indices == sorted(set(indices))
        assert margen <= indices[0] <= indices[-1] < total - margen


def probar_etiquetas():
    manifiesto = [{"archivo": "foto.jpg", "ancho": 100, "alto": 80}]
    caja = {"clase": "pistola", "xyxy": [0, 1, 100, 80]}
    dato = {"archivo": "foto.jpg", "estado": "con_arma", "cajas": [caja]}
    assert validar_etiqueta(dato, manifiesto) == {"estado": "con_arma", "cajas": [caja]}
    for estado in ("sin_arma", "dudoso", "descartado"):
        limpia = {"estado": estado, "cajas": []}
        assert validar_etiqueta(dato | limpia, manifiesto) == limpia
    cambios = [
        {"cajas": []}, {"estado": "otro"}, {"estado": "sin_arma"}, {"archivo": "otro.jpg"},
        {"cajas": [caja | {"clase": "otra"}]},
        {"cajas": [caja | {"xyxy": [1, 0, 101, 80]}]},
        {"cajas": [caja | {"xyxy": [5, 3, 1, 9]}]},
        {"cajas": [caja | {"xyxy": [False, 0, 4, 5]}]},
    ]
    for cambio in cambios:
        try:
            validar_etiqueta(dato | cambio, manifiesto)
        except ValueError:
            continue
        raise AssertionError(f"Se aceptó un dato inválido: {cambio}")


if __name__ == "__main__":
    probar_indices()
    probar_etiquetas()
    print("Pruebas de índices y etiquetas superadas.")

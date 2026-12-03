"""Escucha la banda sonora de un video con YAMNet y lista la puntuación de disparo cada 0,48 s.

Sirve para calibrar UMBRAL_DISPARO (config.py): en los videos sin disparos el máximo debe quedar por
debajo y cada disparo audible por encima. También muestra los confusores habituales (fuegos
artificiales, petardos, golpes). Las líneas que superan el umbral llevan "<<".
"""

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
# Clases de AudioSet: las de disparo (CLASES_DISPARO) y sus confusores más comunes
ETIQUETAS = {421: "disparo", 422: "metralleta", 423: "fusileria", 424: "artilleria",
             426: "fuegos", 427: "petardo", 428: "golpe/pop"}
MINIMO_A_MOSTRAR = 0.10  # Por debajo de esto el parche no se imprime (no hay nada que mirar)


def main(argv=None) -> int:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("video", help="archivo de video o de audio")
    args = argumentos.parse_args(argv)
    sys.path.insert(0, str(RAIZ))
    import config as cfg
    import oido
    import yamnet

    onda = oido.extraer_audio(args.video, yamnet.FRECUENCIA, 1)
    if onda is None:
        return 1
    if len(onda) < yamnet.MUESTRAS_VENTANA:
        print(f"El audio dura menos de {yamnet.MUESTRAS_VENTANA / yamnet.FRECUENCIA:.3f} s")
        return 1
    clases = list(ETIQUETAS)
    puntuaciones = yamnet.cargar(RAIZ / cfg.MODELO_OIDO, clases)(onda)
    disparo = puntuaciones[:, [clases.index(c) for c in cfg.CLASES_DISPARO]].max(axis=1)

    print("segundo  disparo  " + "  ".join(f"{ETIQUETAS[c]:>10s}" for c in clases))
    for i, fila in enumerate(puntuaciones):
        if fila.max() >= MINIMO_A_MOSTRAR:
            marca = "  <<" if disparo[i] >= cfg.UMBRAL_DISPARO else ""
            print(f"{0.48 * i:7.2f}  {disparo[i]:7.2f}  "
                  + "  ".join(f"{valor:10.2f}" for valor in fila) + marca)
    mejor = int(disparo.argmax())
    print(f"Máximo de disparo: {disparo[mejor]:.2f} a los {0.48 * mejor:.2f} s; "
          f"parches sobre el umbral {cfg.UMBRAL_DISPARO:.2f}: {int((disparo >= cfg.UMBRAL_DISPARO).sum())}"
          f" de {len(disparo)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

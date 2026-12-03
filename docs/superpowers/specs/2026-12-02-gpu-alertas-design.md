# Demo en GPU, colores por gravedad y alertas visuales del oído — diseño corto

**Fecha:** 2026-12-02 · **Estado:** aprobado por el usuario ("Sí, arranca")

## Intención

La demo para inversionistas correrá en una laptop gamer con GPU de 8 GB: hay que optimizar para GPU, ya no
para CPU. Además, ordenar los colores de alertas e indicadores (el usuario eligió la opción que consume menos
recursos), agregar alertas visuales del oído que indiquen cuándo y quién dispara, y poner el README al día.

## Hallazgos (RTX 3060 de 12 GB, Ryzen 5 5600, `robo.mp4`)

- En GPU, el oído dejaba 6 hilos de PyTorch girando en vacío: 5,05 núcleos de CPU, IA a 25,6 FPS y
  fotograma más lento de 80 ms. Con 1 hilo: 1,38 núcleos, IA a 28,8 FPS, video sin bajar de 30 FPS y peor
  fotograma de 47 ms. VRAM de la demo: ~350 MB. FP16 ya estaba activo.
- BoT-SORT gasta ~6 ms de CPU por fotograma más que ByteTrack, pero compensa el movimiento de la cámara.
- Hoy, aun sin alertas, la pantalla mezcla verde, magenta, amarillo y rojo; el rojo marca a la vez los FPS y
  el peligro; un cuchillo se marca en verde oscuro y "REVISIÓN" se dibuja como "REVISI??N".

## Enfoques

1. **PyTorch + CUDA en FP16, quitando el desperdicio de CPU (elegido):** sin dependencias nuevas, medido.
2. TensorRT: descartado por ahora. Hay que instalarlo y compilar los modelos en la misma laptop, Windows
   podría bloquear sus DLL y la GPU ya va al 13 %.
3. Oído en GPU: descartado. Con 1 hilo gasta 0,04 núcleos; en la GPU competiría con la visión.

Colores: "ordenar (color = gravedad)" frente a "festival"; el usuario eligió el que consume menos recursos.

## Diseño

1. **GPU:** 1 hilo de PyTorch en CPU cuando la IA va en GPU (hecho en `246b772`). Al arrancar se muestra el
   nombre de la GPU; sin CUDA, un aviso bien visible. El tracker sigue siendo BoT-SORT. La CPU queda de respaldo.
2. **Colores por gravedad:** verde = normal (caja, huesos y articulaciones del mismo color); amarillo =
   precaución (evidencia, arma vista sin confirmar, manos alzadas); naranja = arma blanca confirmada;
   rojo = arma de fuego confirmada y disparo. Panel técnico arriba a la izquierda, sobre el video oscurecido y en
   blanco: `VIDEO 30 FPS | IA 29 FPS | GPU` y el medidor del oído (blanco, rojo al pasar el umbral, con la
   marca del umbral). Todo texto en pantalla, sin tildes. Las etiquetas de alerta van sobre fondo de su color.
3. **Disparo (mientras dura el aviso, 3 s):** borde rojo cuyo grosor late a 1,5 Hz (sin destellos de pantalla
   completa); cartel arriba al centro con la puntuación y `POSIBLE TIRADOR: ID n` o `TIRADOR NO IDENTIFICADO`;
   la persona atribuida, caja y esqueleto en rojo, caja que late y `POSIBLE TIRADOR - REVISION HUMANA`.
   Atribución: de las personas a la vista, la de más señales de arma de fuego (estado confirmado > la sostiene
   ahora > evidencia acumulada; a igualdad, más evidencia). Es solo presentación: el disparo no cambia estados.
   El registro de alertas guarda su ID (o `null`).
4. **Documentación:** README (4 idiomas) y `docs/GUIA.md`: GPU primero, consejos para la laptop, código de
   colores y alertas del oído.

## No-objetivos

TensorRT, oído en GPU, que el audio confirme estados, tipos de disparo (ráfaga), contar disparos.

## Decisiones del constructor

- `TIRADOR NO IDENTIFICADO` en lugar de "tirador no visible": el sistema no puede saber si está fuera de cámara.
- El esqueleto del posible tirador también en rojo: una persona, un color.

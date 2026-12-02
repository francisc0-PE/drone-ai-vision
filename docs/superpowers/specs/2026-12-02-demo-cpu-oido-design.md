# Demo para inversionistas: 30 FPS estables en CPU + oído de disparos (YAMNet)

Fecha: 2026-12-02 · Estado: borrador para aprobación

## 1. Intención

Preparar una demo para inversionistas que corra **solo con CPU** y se vea como la cámara del dron: **720p a 30 FPS
estables**, a velocidad real y con su sonido. Además, dar al dron **oídos**: detectar disparos en el audio con YAMNet
(Google). Lo demás (precisión del detector de armas, entrenamiento, despliegue en el dron) queda para después.

La demo usará videos de robos **con sonido** que aporta el usuario. El dron real tendrá micrófono y cámara 720p a 30 FPS.

## 2. Objetivos

1. El video se muestra a FPS fijos (los del archivo, con tope de 30), a velocidad real, sin cámara lenta ni tirones,
   aunque la IA vaya más lenta.
2. La IA (postura + armas + memoria de amenazas) corre en paralelo sobre el fotograma más reciente; cada fotograma
   mostrado lleva los últimos resultados.
3. Con un archivo, se oye la banda sonora sincronizada con la imagen.
4. El oído analiza la banda sonora (archivo) o el micrófono (webcam) y, al oír un disparo, muestra un aviso en pantalla
   y lo guarda en `alertas/alertas.jsonl` con su captura.
5. Las fuentes de más de 720p se reducen a 720p, como la cámara del dron.
6. En pantalla: FPS del video y FPS de la IA (promediados), para que la estabilidad se vea.
7. Siguen funcionando la GPU (`--device 0`), `--sin-ventana`, las teclas `q`/`d` y las pruebas actuales.

## 3. Fuera de alcance (paso 2)

- **Destilación real de YAMNet** (entrenar un modelo alumno mini). Requiere grabaciones de disparos con licencia
  comercial (UrbanSound8K, por ejemplo, es no comercial) y ruido de hélices del dron para que funcione en vuelo. En la
  demo se usa YAMNet **especializado**; en la presentación conviene llamarlo así, no "destilado".
- Audio de streams de red (RTSP del dron).
- Fusión audio-visión en la matriz de amenazas: un disparo oído no cambia la evidencia de ninguna persona.
- Exportar a ONNX/OpenVINO: medido, ONNX no gana en este Ryzen; OpenVINO solo si la laptop de la demo es Intel.

## 4. Anti-objetivos

- Video en cámara lenta, entrecortado o con el audio desfasado.
- Romper el modo GPU o las pruebas existentes.
- Instalar TensorFlow (pesado y con riesgo de chocar con numpy 2.5).
- Presentar un aviso como conclusión sobre una persona: sigue siendo para revisión humana.

## 5. Restricciones y datos medidos

- Equipo: Ryzen 5 5600 (6 núcleos / 12 hilos), 16 GB, RTX 3060 (no se usa en la demo). Python 3.13, torch 2.6,
  ultralytics 8.4.198, numpy 2.5.4, OpenCV 5.0, ffmpeg 9.0.2 en el PATH.
- Medido en CPU con `robo.mp4` (2 personas, solo inferencia): postura 41 ms a 640 px; armas 40 ms (2 recortes a 480 px).
  Con ONNX Runtime: 38 y 39 ms, sin mejora real.
- Pesos de YAMNet: `https://storage.googleapis.com/audioset/yamnet.h5` (15 296 092 bytes, Apache-2.0, compatible con
  AGPL-3.0).
- Clases de YAMNet para disparos: 421 *Gunshot, gunfire*, 422 *Machine gun*, 423 *Fusillade*, 424 *Artillery fire*.
  A decidir al calibrar: 425 *Cap gun*. Confusores conocidos: 426 *Fireworks*, 427 *Firecracker*, 428 *Burst, pop*.
- Los videos actuales con armas de fuego (`SWAT.mp4`, `asalto.mp4`) no tienen audio; `robo.mp4` sí.

## 6. Enfoques considerados

| Enfoque | Ventaja | Coste | Decisión |
|---|---|---|---|
| 1. Video e IA desacoplados | 30 FPS estables en cualquier equipo; audio sincronizado | Cajas 2–3 fotogramas por detrás en movimientos rápidos; más código (hilo + candado) | **Elegido por el usuario** |
| 2. Bucle único a tiempo real | Cambio pequeño; cajas exactas | ~14–16 FPS aquí, variable según el número de personas | Descartado |
| 3. IA más ligera en serie | Simple | Pierde personas y armas pequeñas (vista de dron) | Descartado |

Oído: YAMNet portado a PyTorch con los pesos oficiales (elegido) frente a TensorFlow + TF Hub (≈0,5 GB, riesgo con
numpy) y TFLite (en Windows necesita TensorFlow completo). Banda sonora: ffmpeg por línea de comandos (ya instalado)
frente a PyAV (dependencia nueva). Reproducción y micrófono: `sounddevice`.

## 7. Diseño

### 7.1 Hilos

```
Hilo principal: video a ritmo fijo           Hilo IA: lo que permita la CPU
  lee el fotograma que toca (archivo) o        toma el fotograma más reciente (copia limpia)
  el último de la cámara (LectorReciente)      postura con .track() en cada iteración
  reduce a 720p ──────── copia ──────────────► armas cada SALTO_FOTOGRAMAS iteraciones
  dibuja los últimos resultados + oído         actualiza MemoriaAmenazas (con candado)
  muestra, teclas, registra alertas ◄───────── publica el último resultado y su FPS

Hilo oído: cada 0,25 s toma los últimos 0,975 s de audio → YAMNet → puntuación de disparo
Reproducción: sounddevice reproduce la banda sonora desde t0 (mismo reloj que el video)
```

### 7.2 Video (`main.py`)

- Archivo: reloj común `t0`. En cada tick (FPS del archivo, tope `FPS_MAXIMOS`) se calcula qué fotograma toca según el
  tiempo transcurrido y se leen y descartan los intermedios. Si el bucle se atrasa, salta fotogramas: nunca cámara
  lenta. Fin del archivo = fin de la demo.
- Cámara o stream: `LectorReciente` (ya existe) entrega el último fotograma; se muestra cada fotograma nuevo.
- Los fotogramas mayores de 1280×720 (o 720×1280 en vertical) se reducen con `INTER_AREA`.
- El dibujado modifica la imagen en sitio: la IA recibe una **copia** hecha antes de dibujar.
- Calentamiento: una inferencia de cada modelo antes de `t0`, para que el arranque no dé tirones.
- `--sin-ventana`: mismo ritmo, sin `imshow`; el latido imprime los FPS de video e IA.

### 7.3 IA en paralelo

- Un hilo dedicado posee los modelos y el tracker. Recibe el último fotograma (si llegan varios, procesa solo el más
  reciente) y publica `(resultado_pose, ids, posturas, armamento)`.
- Una "ronda" de `MemoriaAmenazas` sigue siendo una inferencia de armas (cada `SALTO_FOTOGRAMAS` iteraciones del hilo).
- `MemoriaAmenazas` se protege con un candado: el hilo IA escribe; el principal lee al dibujar, saca eventos y descarta
  con `d`.
- Los hilos de inferencia se limitan para dejar núcleos al video y al audio (el número exacto se mide).
- Si el hilo IA falla, el error llega al hilo principal y se muestra; no muere en silencio.

### 7.4 Oído

- `yamnet.py`: YAMNet en PyTorch. Espectrograma log-mel en numpy idéntico al original (16 kHz, ventana de 25 ms, paso
  de 10 ms, 64 bandas mel de 125 a 7500 Hz, log(x + 0,001), parche de 96×64); MobileNet-v1 con el padding "same" de
  TensorFlow, BatchNorm sin escala (eps 1e-4) y salida sigmoide. Lee `yamnet.h5` con h5py.
- Especialización: solo se calculan las salidas de las clases de disparo (sus filas de la capa final); la puntuación es
  la máxima.
- `oido.py`: un hilo que cada 0,25 s analiza la ventana de 0,975 s que termina en el instante actual.
  - Archivo: ffmpeg extrae la banda sonora una vez al inicio (16 kHz mono para el oído; 48 kHz estéreo para los
    altavoces). La ventana se toma en el tiempo del reloj del video.
  - Webcam: `sounddevice` abre el micrófono por defecto a 16 kHz mono, con un búfer circular.
  - Stream de red, archivo sin audio, sin micrófono, sin ffmpeg o sin altavoces: aviso y el resto sigue.
- Decisión: puntuación ≥ `UMBRAL_DISPARO` (0,30 de partida; se calibra con los videos del usuario) → evento "disparo".
  Tras un evento hay 3 s sin eventos nuevos, para que una ráfaga no llene el registro.
- Pesos: si falta `modelos/yamnet.h5`, se descarga de la URL oficial y se comprueba su SHA-256 (como hace Ultralytics
  con sus pesos).

### 7.5 Pantalla y registro

- Aviso grande "DISPARO DETECTADO (audio) 87 %" durante 3 s tras cada evento, y una línea pequeña con el nivel actual
  del oído.
- "Video 30 FPS · IA 14 FPS" en lugar del FPS instantáneo.
- `alertas.jsonl`: nuevo evento `disparo` (`id_persona` nulo, `estado` "DISPARO") con captura del fotograma mostrado.
  La tecla `d` también apaga el aviso de disparo.

### 7.6 Archivos

| Archivo | Cambio |
|---|---|
| `main.py` | bucle de video a ritmo fijo, hilo IA, arranque del audio |
| `yamnet.py` (nuevo) | modelo y espectrograma |
| `oido.py` (nuevo) | fuentes de audio, hilo de escucha, decisión, reproducción |
| `config.py` | constantes de video 720p, oído y textos |
| `interfaz.py` | aviso de disparo y FPS doble |
| `alertas.py` | evento `disparo` |
| `requirements.txt`, `docs/GUIA.md`, `README.md` | sounddevice, h5py y ffmpeg; cómo correr la demo; aviso de que el oído es YAMNet especializado |
| `tests/` | ritmo del video, decisión del oído, evento `disparo`; YAMNet con silencio, ruido y seno (se salta si faltan los pesos) |

## 8. Verificación

- Pruebas: `python tests\correr_todo.py`.
- YAMNet: silencio → *Silence*, ruido blanco → *White noise*, seno de 440 Hz → *Sine wave*, entre las 10 primeras
  clases (las mismas comprobaciones que la prueba oficial de Google). No hay comparación numérica con TensorFlow.
- Demo con `--device cpu`: FPS de video mínimo y medio en todo el clip (objetivo ≥ 29 con un video de 30 FPS), FPS de
  la IA, sincronía del audio a oído, y calibración del umbral con los videos con disparos del usuario.
- Regresión GPU: `--device 0` sigue funcionando.

## 9. Riesgos

- Sin TensorFlow no hay comparación numérica exacta con el YAMNet original; la cubren las pruebas de cordura y los
  disparos reales.
- Efectos de sonido de película o clips muy comprimidos pueden dar puntuaciones bajas: por eso se calibra con los videos
  reales de la demo.
- En modo micrófono, un parlante de celular pierde graves. No afecta a la demo con archivos: el oído lee el audio
  digital, no lo que suena por los altavoces.
- ffmpeg debe estar en el PATH del equipo de la demo (`winget install Gyan.FFmpeg`).

## 10. Decisiones tomadas sin consultar (para revisar)

- 720p como resolución de trabajo, reduciendo las fuentes mayores.
- `SALTO_FOTOGRAMAS` = 2 se mantiene (armas cada 2 iteraciones de la IA).
- Con `--sin-ventana`, los archivos también van a tiempo real.
- El micrófono solo se usa con webcam; con streams de red el oído queda apagado por ahora.
- Umbral inicial 0,30 y 3 s entre eventos; *Cap gun* se decide al calibrar.
- Sin opciones nuevas en la línea de comandos: si no hay audio, se avisa y la demo sigue.

## 11. Lo que queda al implementador

- Número exacto de hilos de inferencia, estilo y posición del aviso, y umbral final tras calibrar.

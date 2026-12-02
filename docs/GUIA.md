# Guía técnica

Todo lo de esta guía se comprobó en Windows 11 con Python 3.13, una RTX 3060 (12 GB) y CUDA 12.4. La demo
(sección 9) se midió en ese mismo equipo (Ryzen 5 5600), en GPU y en CPU. Linux y macOS no se han probado.

## 1. Instalación

Requisitos: **Python 3.12 o superior** (numpy 2.5 no se instala en versiones anteriores). La demo está
pensada para una GPU NVIDIA (una laptop gamer con 8 GB de VRAM sobra); en CPU también funciona, con la IA más lenta.

```powershell
python -m venv venv
venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests\correr_todo.py
```

Sin GPU, cambia `cu124` por `cpu`. En Windows, un simple `pip install torch` instala la versión solo CPU: para la GPU usa el comando de arriba. En un equipo sin pantalla puede usarse `opencv-python-headless` en lugar de
`opencv-python` (con `--sin-ventana`).

El oído necesita además **ffmpeg** en el PATH (extrae la banda sonora de los videos): `winget install Gyan.FFmpeg`.

## 2. Qué archivos aportas tú

Git ignora los pesos, los videos y los datos de entrenamiento (`.gitignore`).

| Archivo | De dónde sale |
|---|---|
| `yolov8n-pose.pt` | Ultralytics lo descarga solo la primera vez (necesita internet). |
| `yolov8n.pt` | Pesos base para entrenar; también se descargan solos. |
| `modelos/yamnet.h5` | Pesos oficiales de YAMNet (Google, 15 MB). Se descargan solos la primera vez y se comprueba su SHA-256. |
| `modelos/armas_granada_v1.pt` | **Lo generas tú** (sección 5). Sin él, la detección de armas se desactiva con un aviso y el resto funciona. |
| Videos | Los tuyos. No se distribuyen (pueden tener copyright o mostrar personas). |

Si tu carpeta `modelos/` tiene `armas.pt` o `gorras.pt`, son restos de pruebas anteriores y el proyecto no los usa.
`armas.pt` coincide byte a byte con el modelo público `Subh775/Firearm_Detection_Yolov8n` (AGPL-3.0). `gorras.pt`
es de procedencia desconocida; además, clasificar por la ropa sería perfilar por apariencia.

## 3. Uso

```powershell
python main.py                                   # webcam
python main.py --video clip.mp4                  # archivo local (en GPU si hay CUDA)
python main.py --video clip.mp4 --device cpu     # archivo local, forzando CPU
python main.py --video rtsp://usuario:clave@192.168.1.50:554/stream --sin-ventana --device 0
```

- Con ventana: `q` sale y `d` descarta las alertas actuales (falsa alarma). Sin ventana: Ctrl+C sale y no hay `d`.
- Un archivo de video se lee a tiempo real, como una cámara: si el equipo no llega, se saltan fotogramas
  (nunca va en cámara lenta). Una cámara o URL de red pasa por un hilo que
  entrega siempre el fotograma más reciente y reconecta solo si se corta la señal.
- Si el archivo no existe, el programa termina con un error que nombra tu ruta (no hay video de respaldo).

## 4. Alertas

Al confirmarse un arma sobre una persona se añade una línea a `alertas/alertas.jsonl` y se guarda una captura en
`alertas/capturas/`. Campos: `fecha` (ISO 8601 con zona horaria), `evento` (`confirmada`, `descartada` o `disparo`),
`id_persona` (en un `disparo`, el posible tirador o `null`), `estado`, `fuente`, `fotograma`, `captura`. Las credenciales de una URL se reemplazan por `***`
(no se ocultan tokens en `?token=...`).

- Las capturas muestran personas: son datos sensibles. Se guardan solo en local (`alertas/` está en `.gitignore`).
  Define cuánto tiempo se conservan y quién accede, según la ley de protección de datos de tu país.
- `d` descarta por **ID de seguimiento**: si el tracker asigna un ID nuevo a la misma persona, puede volver a alertar.
- Hay un solo canal de salida (el archivo). No hay notificaciones por Telegram, correo o webhook.

## 5. Entrenar el detector de armas

El detector se entrena con el dataset público de la Universidad de Granada (pistolas y cuchillos). Sus armas son
grandes (mediana del 27 % de la imagen en pistolas), así que el entrenamiento usa 960 px y un zoom de 0,1×–1,9× con
mosaicos, que fabrican armas pequeñas.

```powershell
mkdir dataset_entrenamiento
cd dataset_entrenamiento
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/ari-dasci/OD-WeaponDetection.git granada
cd granada
git sparse-checkout set --cone "Pistol detection" "Knife_detection"
git checkout
cd ..\..
python herramientas\preparar_granada.py
python herramientas\entrenar.py --nombre granada_v1 --epochs 60
copy runs\granada_v1\weights\best.pt modelos\armas_granada_v1.pt
```

Son unos 0,9 GB de datos. `preparar_granada.py` convierte las anotaciones a formato YOLO y reparte 90 % / 10 %
entre entrenamiento y validación. Las métricas de validación del propio entrenamiento **no sirven** para tu caso
(usan fotos de internet parecidas a las de entrenamiento): mide con la sección 6.

## 6. Evaluar con tus propios fotogramas

```powershell
python herramientas\extraer_fotogramas.py
python herramientas\etiquetar.py                     # abre http://127.0.0.1:8765
python herramientas\evaluar.py --modelo modelos\armas_granada_v1.pt --imgsz 960
```

`extraer_fotogramas.py` saca 42 fotogramas de `videos/armas`, `videos/peleas` y `videos/multitud`. En el
etiquetador dibujas una caja sobre cada arma visible (`P` pistola, `C` cuchillo, `S` sin arma, `D` dudoso,
`X` descartar). Tus etiquetas quedan en `dataset/etiquetas.json` (versionado); los fotogramas no.

`evaluar.py` simula una cámara de 1280×720 y muestra, por umbral de confianza, precisión y recall por fotograma y por
caja, con el recall separado por **tamaño de arma** (pequeña < 0,5 %, mediana 0,5–3 %, grande > 3 % del fotograma).
Mira siempre el tamaño: un detector que solo ve armas grandes parece bueno en el promedio y no sirve para un dron.

Esos fotogramas son solo de **prueba**: nunca los uses para entrenar. Con pocas cajas, la evaluación es una señal,
no una métrica definitiva.

## 7. Pruebas

```powershell
python tests\correr_todo.py
```

Cubren la lógica de estado y alertas, el lector de video en vivo (con cámaras falsas), el lector a tiempo real, la IA
en paralelo, YAMNet, el oído, la conversión del dataset, las herramientas de etiquetado y el script de evaluación. No
cargan los modelos YOLO ni necesitan GPU; las de YAMNet usan `modelos/yamnet.h5` si existe y las de audio, ffmpeg si
está instalado (si falta, esas partes se saltan con un aviso).

## 8. Licencias y datos

- El proyecto es AGPL-3.0 porque usa Ultralytics (AGPL-3.0). Un producto cerrado necesitaría una licencia Enterprise
  de Ultralytics.
- **Dataset de Granada** (`ari-dasci/OD-WeaponDetection`, Universidad de Granada): su README declara CC BY-SA 4.0 y los
  metadatos de GitHub dicen CC BY 4.0. Exige atribución. No está claro cómo afecta "SA" (compartir igual) a un modelo
  entrenado con él: consúltalo con los autores si vas a comercializar.
- El dataset USRT de la Universidad de Sevilla es CC BY-NC (no comercial) y **no se usa**.
- **YAMNet** (Google): código y pesos con licencia Apache-2.0, compatible con AGPL-3.0.
- Esto no es asesoría legal.

## 9. Demo con oído (GPU o CPU)

La demo se ve como la cámara del dron: 720p a 30 FPS estables, a velocidad real y con sonido. Está pensada para una
GPU NVIDIA; en CPU también corre, con la IA más lenta.

```powershell
python main.py --video videos\armas\robo.mp4               # GPU si hay CUDA
python main.py --video videos\armas\robo.mp4 --device cpu  # forzando CPU
```

- Al arrancar se imprime dónde corre la IA (`[INFO] Dispositivo: GPU 0 (NVIDIA GeForce RTX 3060)`). Sin GPU CUDA
  aparece un aviso grande y la IA corre en CPU.
- El video avanza a ritmo fijo y la IA corre en paralelo sobre el fotograma más reciente. Arriba a la izquierda, en
  blanco sobre un panel oscuro, se ven los FPS del video y de la IA y el dispositivo (`VIDEO 30 FPS | IA 29 FPS | GPU`):
  el primero debe quedarse en 30; el segundo depende del equipo y del número de personas. Medido con una RTX 3060:
  IA a unos 29 FPS, ~1,4 núcleos de CPU y ~350 MB de VRAM; solo con CPU (Ryzen 5 5600), IA entre 12 y 20 FPS. Las
  cajas van un fotograma por detrás de alguien que se mueve rápido en GPU (dos o tres en CPU).
- **Colores por gravedad**, iguales en toda la pantalla: verde normal (caja, esqueleto y articulaciones del mismo
  color), amarillo precaución (evidencia en curso, cajas de armas —la confirmación se ve en la persona que la
  sostiene—, manos alzadas), naranja arma blanca
  confirmada y rojo arma de fuego confirmada o disparo. Se cambian en `config.py` (`VERDE`, `AMARILLO`, `NARANJA`,
  `ROJO`). Los textos en pantalla van sin tildes: las fuentes de OpenCV no las dibujan.
- Los videos de más de 720p se reducen a 720p, como la cámara del dron. Un archivo nunca va en cámara lenta: si el
  equipo no llega, se saltan fotogramas.
- Con un archivo, su banda sonora suena sincronizada con la imagen y el **oído** la analiza cada 0,25 s; el panel
  muestra su medidor (`OIDO`) con la marca del umbral. Si supera `UMBRAL_DISPARO`, durante 3 s: borde rojo que late,
  cartel `DISPARO DETECTADO (audio)` con la puntuación y `POSIBLE TIRADOR: ID n` o `TIRADOR NO IDENTIFICADO`. El
  posible tirador es la persona a la vista con más señales de arma de fuego (confirmada > la sostiene ahora >
  evidencia acumulada): su caja y su esqueleto pasan a rojo. Se registra un evento `disparo` con ese ID en
  `alertas/alertas.jsonl` y su captura. `d` apaga el aviso. El tirador sale de la visión, no del sonido: un solo
  micrófono no ubica de dónde vino el disparo, y un disparo nunca confirma una amenaza por sí solo.
- Con la webcam (`python main.py`), el oído escucha el micrófono por defecto. Con un stream RTSP, el audio aún no se usa.
- Si el video no tiene audio, falta ffmpeg o no hay altavoces ni micrófono, se avisa y la demo sigue sin esa parte.

### En la laptop de la demo

- Instala PyTorch con CUDA (sección 1) y comprueba que al arrancar diga `Dispositivo: GPU 0 (...)`.
- Deja el cargador conectado y pon Windows en *Máximo rendimiento*: con batería, las laptops frenan la GPU.
- Copia `modelos/` (YAMNet y el detector de armas, que git no guarda) e instala ffmpeg.
- Con GPU, PyTorch usa un solo hilo de CPU (`HILOS_CPU_CON_GPU` en `config.py`): ahí solo corre el oído, y con más
  hilos estos quedaban girando en vacío y gastaban unos 4 núcleos que frenaban a la IA y al video.

### El oído

Es YAMNet de Google portado a PyTorch (sin TensorFlow) y **especializado** en cuatro clases de AudioSet: *Gunshot,
gunfire*, *Machine gun*, *Fusillade* y *Artillery fire*. No está destilado: eso queda como siguiente paso, porque
necesita grabaciones de disparos con licencia comercial y ruido de las hélices del dron. Siempre corre en CPU; con la IA en
GPU usa un solo hilo: unos 8 ms cada 0,25 s (0,04 núcleos).

Para calibrar el umbral con un video nuevo:

```powershell
python herramientas\escuchar.py videos\armas\robo.mp4
```

Lista cada 0,48 s la puntuación de disparo y la de sus confusores (fuegos artificiales, petardos, golpes) y marca con
`<<` lo que supera el umbral. En los 9 videos locales con audio, ninguno con disparos, el máximo fue 0,02 frente a un
umbral de 0,30. Con videos con disparos, cada disparo audible debería superarlo; si no, baja `UMBRAL_DISPARO` en
`config.py`.

### Smart App Control

Windows 11 con Smart App Control activo bloquea DLL nuevas sin reputación: bloqueó `h5py` y `numcodecs`. Por eso los
pesos de YAMNet se leen con `pyfive==0.4.0`, que es Python puro (sus versiones nuevas dependen de numcodecs). Si una
librería nueva falla con "An Application Control policy has blocked this file", la causa es esa.

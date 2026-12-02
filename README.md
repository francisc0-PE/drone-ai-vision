<div align="center">

# 🚁 Drone AI Vision 👁️ 🛡️

**Real-time multi-model threat detection for low-cost edge drones**

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YAMNet](https://img.shields.io/badge/Audio-YAMNet-4285F4?style=for-the-badge&logo=google&logoColor=white)
![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue?style=for-the-badge)

![Demo YOLOv8-Pose](assets/demo_drone.gif)

[🇬🇧 English](#english) · [🇪🇸 Español](#español) · [🇫🇷 Français](#français) · [🇨🇳 中文](#中文)

</div>

---

<a id="english"></a>

## 🇬🇧 English

Edge-oriented surveillance prototype for low-cost drones. It reads a webcam, a network stream (RTSP) or a local video, runs **two YOLO models** (pose, then weapons inside each person's crop) in parallel to a steady 720p/30 FPS video, **listens for gunshots** with YAMNet, and flags weapons held by a person using spatial heuristics and accumulated evidence. It is tuned for an NVIDIA GPU (a gaming laptop with 8 GB of VRAM is plenty: the demo uses about 350 MB of VRAM) and still runs on a plain CPU as a fallback. Every alert is meant for **human review**; the system does not profile people by clothing or appearance.

📘 **Full technical guide (in Spanish): [docs/GUIA.md](docs/GUIA.md)** — installation, training, evaluation, alerts, licenses.

### 🧠 Architecture

| Module | Responsibility |
|---|---|
| 🛠️ `config.py` | All constants: models, thresholds, class sets, colors, escalation rules |
| 👁️ `vision.py` | Loads the 2 YOLO models; pose with `.track()` (FP16 on GPU), weapons on person crops |
| ⚙️ `motor.py` | AI thread running in parallel to the video (always on the latest frame) and FPS meter |
| 👂 `yamnet.py` | Google's YAMNet in PyTorch with its official weights (no TensorFlow) |
| 🔊 `oido.py` | Ears: soundtrack or microphone, synced demo audio, gunshot detection |
| 🧾 `estado.py` | `MemoriaAmenazas` class: threat memory, evidence, decay, escalation matrix, global alert, operator dismissal, possible shooter of a gunshot |
| 🚨 `alertas.py` | Local alert log (`alertas/alertas.jsonl` + annotated snapshots), including gunshots heard with the possible shooter's ID |
| 📡 `captura.py` | Video input: latest frame from cameras/streams with auto-reconnect, files in real time, downscale to 720p |
| 🎨 `interfaz.py` | All OpenCV drawing: severity colors, technical panel (FPS, device, ear meter), gunshot alert with the possible shooter |
| 🎛️ `main.py` | Orchestrator: CLI arguments, spatial matching, video loop, audio start-up |
| 🧰 `herramientas/` | Frame extraction, labeling web tool, evaluation, dataset conversion, training, audio calibration (`escuchar.py`) |

⚡ **Two rhythms:** the video plays at the camera's pace (720p, up to 30 FPS; files in real time, never in slow motion) while the AI runs in a parallel thread on the most recent frame: pose on every iteration and, every `SALTO_FOTOGRAMAS` iterations, the weapon model inside each person's crop. Each displayed frame carries the latest AI results. The ears analyze the last 0.975 s of audio every 0.25 s.

### 🎨 What you see on screen

| Color | Meaning |
|---|---|
| 🟩 Green | Person without alerts (box, skeleton and joints share one color) |
| 🟨 Yellow | Caution: evidence building up, weapon boxes (the confirmation shows on the person holding it), hands raised |
| 🟧 Orange | Bladed weapon confirmed |
| 🟥 Red | Firearm confirmed, gunshot heard, possible shooter |

Technical data sits in white on a dark panel in the top-left corner: video FPS, AI FPS, `GPU`/`CPU` and the ears' gunshot meter with its threshold mark (it turns red past the threshold). When a gunshot is heard, for 3 s: a pulsing red border, a banner with the score and, in red, **POSIBLE TIRADOR** (possible shooter): the visible person with the strongest firearm signals (confirmed > holding one now > accumulated evidence). If nobody visible has them, the banner reads **TIRADOR NO IDENTIFICADO** (shooter not identified). The ID goes into the alert log. A gunshot never confirms a threat by itself: it is a hint for human review.

### 🛡️ How it handles occlusion and struggles

- 🤲 **Wrist-based ownership:** a weapon is assigned to a person only if one of their wrists (COCO keypoints 9 and 10) is within `DISTANCIA_MAX_MUNECA_ARMA` (a fraction of the person's height) of the weapon box. Overlapping person boxes during a struggle no longer decide ownership. **One weapon, one owner.**
- ➕ **Fixed evidence increment:** each round of contact adds a fixed amount (`INCREMENTO_FIJO_ARMA_*`), independent of YOLO confidence, so a brief brush does not confirm a threat. Unconfirmed evidence decays over time (**selective amnesty**).
- 🚦 **Escalation matrix:** **firearm** > **bladed weapon**. A confirmed state stays for that tracker ID until the operator dismisses it (`d` key).
- 🌐 **Global alert:** because the tracker assigns new IDs after camera cuts or occlusion, a confirmed weapon turns on a **global alert**; a new ID seen holding a weapon inherits that weapon's alert color (red for a firearm, orange for a knife). The alert switches off after `RONDAS_AMNISTIA_GLOBAL` rounds with no weapon in the scene.

### ⚠️ Limitations

> **Responsible use:** This is a prototype without validated accuracy. There is a risk of algorithmic false positives. Any deployment must consider local privacy law (e.g. Law 29733 in Peru) and current civil aviation regulations for drone operations. Alert snapshots show people: store them only locally and define a retention policy.

- **The weapon detector is not included: you train it** (see the guide). Without it, weapon detection is off and only pose runs.
- Accuracy has only been measured on a small hand-labeled set (42 frames from local videos), never on real drone footage. Earlier public detectors failed on small weapons.
- A person who briefly holds the weapon's position while the global alert is active is shown in the weapon's alert color until contact ends. Dismissal is per tracker ID, so a new ID for the same person can alert again.
- Wrist detection can fail when hands are hidden; the weapon then has no owner.
- Measured on one desktop only (Ryzen 5 5600 + RTX 3060 12 GB). On the GPU: steady 30 FPS 720p video, AI at about 29 FPS, about 1.4 CPU cores and 350 MB of VRAM. CPU only: 30 FPS video with the AI at 12–20 FPS. The demo laptop has not been benchmarked yet. Boxes can trail a fast-moving person by about one frame on the GPU (two or three on the CPU).
- The possible shooter is inferred from vision (who holds a firearm), not from where the sound came from: a single microphone cannot locate a gunshot.
- The ears use YAMNet **specialized** in gunshot classes (not distilled). They have not been tested with drone rotor noise, and their sensitivity has not yet been confirmed with real gunshot footage (no false alarms in 9 local videos without gunshots). Audio is analyzed in memory and never stored.
- Live microphone only with the webcam; audio from network streams (RTSP) is pending.
- The "hands raised" posture rule is a **demo** heuristic, not a reliable threat indicator.

### 🚀 Quick Start

Python **3.12+** is required.

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests/correr_todo.py
```

📦 Provide your own files (they are git-ignored): a video file (or use your webcam), and the weapon detector `modelos/armas_granada_v1.pt` generated as explained in [docs/GUIA.md](docs/GUIA.md). `yolov8n-pose.pt` is downloaded automatically by Ultralytics.

🔊 For the ears, also install **ffmpeg** (`winget install Gyan.FFmpeg`). The official YAMNet weights (`modelos/yamnet.h5`, 15 MB) are downloaded on first use and checked against their SHA-256.

```bash
python main.py                                  # webcam, device auto-detected
python main.py --video clip.mp4                 # local video with its sound and the ears (demo; GPU if available)
python main.py --video clip.mp4 --device cpu    # the same on the CPU (fallback, slower AI)
python main.py --video rtsp://user:pass@192.168.1.50:554/stream --sin-ventana --device 0
```

The device defaults to GPU 0 when CUDA is available, otherwise CPU. At start-up it prints where the AI runs (e.g. `[INFO] Dispositivo: GPU 0 (NVIDIA GeForce RTX 3060)`) and shows a large warning if there is no CUDA GPU. With a window, press `q` to quit and `d` to dismiss the current alerts (including the gunshot banner); with `--sin-ventana` (no display) use Ctrl+C. A missing weapon model is disabled with a warning.

💻 **Demo laptop:** install PyTorch with CUDA as shown above (on Windows, a plain `pip install torch` installs the CPU-only build), keep the charger plugged in and set Windows to *Best performance*: on battery, laptops throttle the GPU.

### 🚧 Roadmap

Future updates will focus on **multimodal perception and assisted reasoning**:

- 👂 **Ears (audio perception):** ✅ first version: gunshot detection with YAMNet specialized in gunshot classes, cross-referenced with vision to point out the possible shooter. Next: **distill** it into a tiny model trained with drone rotor noise and add **screams**.
- 🧠 **Brain (LLM / AI reasoning):** integrate an LLM for **context analysis**, **conversational memory** and **decision support with human-in-the-loop supervision**.

### 📄 License

AGPL-3.0 (required by Ultralytics) — see [LICENSE](LICENSE). Training data licenses are described in [docs/GUIA.md](docs/GUIA.md). YAMNet (code and weights) is Apache-2.0 (Google).

---

<a id="español"></a>

## 🇪🇸 Español

Prototipo de vigilancia orientado a edge computing para drones de bajo costo. Lee la webcam, un stream de red (RTSP) o un video local, ejecuta **dos modelos YOLO** (postura y, después, armamento dentro del recorte de cada persona) en paralelo a un video estable de 720p a 30 FPS, **escucha disparos** con YAMNet y señala armas sostenidas por una persona mediante heurísticas espaciales y acumulación de evidencia. Está afinado para una GPU NVIDIA (una laptop gamer con 8 GB de VRAM sobra: la demo usa unos 350 MB de VRAM) y sigue funcionando con una CPU normal como respaldo. Toda alerta está pensada para **revisión humana**; el sistema no perfila a las personas por su ropa o apariencia.

📘 **Guía técnica completa: [docs/GUIA.md](docs/GUIA.md)** — instalación, entrenamiento, evaluación, alertas y licencias.

### 🧠 Arquitectura

| Módulo | Responsabilidad |
|---|---|
| 🛠️ `config.py` | Todas las constantes: modelos, umbrales, clases, colores, reglas de escalada |
| 👁️ `vision.py` | Carga los 2 modelos YOLO; postura con `.track()` (FP16 en GPU), armamento sobre recortes de persona |
| ⚙️ `motor.py` | Hilo de IA en paralelo al video (siempre sobre el fotograma más reciente) y medidor de FPS |
| 👂 `yamnet.py` | YAMNet de Google en PyTorch con sus pesos oficiales (sin TensorFlow) |
| 🔊 `oido.py` | Oídos: banda sonora o micrófono, sonido sincronizado de la demo y detección de disparos |
| 🧾 `estado.py` | Clase `MemoriaAmenazas`: memoria de amenazas, evidencia, decaimiento, matriz de escalada, alerta global, descarte del operador, posible tirador de un disparo |
| 🚨 `alertas.py` | Registro local de alertas (`alertas/alertas.jsonl` + capturas anotadas), también de los disparos oídos con el ID del posible tirador |
| 📡 `captura.py` | Entrada de video: último fotograma de cámaras y streams con reconexión, archivos a tiempo real y reducción a 720p |
| 🎨 `interfaz.py` | Todo el dibujado con OpenCV: colores por gravedad, panel técnico (FPS, dispositivo, medidor del oído), aviso de disparo con el posible tirador |
| 🎛️ `main.py` | Orquestador: argumentos CLI, cruce espacial, bucle de video y arranque del audio |
| 🧰 `herramientas/` | Extracción de fotogramas, etiquetador web, evaluación, conversión del dataset, entrenamiento y calibración del oído (`escuchar.py`) |

⚡ **Dos ritmos:** el video avanza al ritmo de la cámara (720p, hasta 30 FPS; los archivos a tiempo real, nunca en cámara lenta) mientras la IA corre en un hilo paralelo sobre el fotograma más reciente: postura en cada iteración y, cada `SALTO_FOTOGRAMAS` iteraciones, armamento dentro del recorte de cada persona. Cada fotograma mostrado lleva los últimos resultados de la IA. El oído analiza cada 0,25 s los últimos 0,975 s de audio.

### 🎨 Qué se ve en pantalla

| Color | Significado |
|---|---|
| 🟩 Verde | Persona sin alertas (caja, esqueleto y articulaciones del mismo color) |
| 🟨 Amarillo | Precaución: evidencia en curso, cajas de armas (la confirmación se ve en la persona que la sostiene), manos alzadas |
| 🟧 Naranja | Arma blanca confirmada |
| 🟥 Rojo | Arma de fuego confirmada, disparo oído, posible tirador |

Los datos técnicos van en blanco sobre un panel oscuro arriba a la izquierda: FPS del video, FPS de la IA, `GPU`/`CPU` y el medidor de disparos del oído con la marca del umbral (se pone rojo al pasarlo). Al oír un disparo, durante 3 s: borde rojo que late, cartel con la puntuación y, en rojo, **POSIBLE TIRADOR**: la persona a la vista con más señales de arma de fuego (confirmada > la sostiene ahora > evidencia acumulada). Si nadie a la vista las tiene, el cartel dice **TIRADOR NO IDENTIFICADO**. Su ID queda en el registro de alertas. Un disparo nunca confirma una amenaza por sí solo: es un indicio para revisión humana.

### 🛡️ Cómo resuelve la oclusión y los forcejeos

- 🤲 **Asociación por Muñecas:** un arma se asigna a una persona solo si una de sus muñecas (keypoints COCO 9 y 10) está a menos de `DISTANCIA_MAX_MUNECA_ARMA` (fracción de la altura de la persona) de la caja del arma. El solape de cajas de personas en un forcejeo ya no decide la propiedad. **Un arma, un dueño.**
- ➕ **Incremento fijo de evidencia:** cada ronda de contacto suma una cantidad fija (`INCREMENTO_FIJO_ARMA_*`), independiente de la confianza de YOLO, así un roce breve no confirma una amenaza. La evidencia no confirmada decae con el tiempo (**Amnistía Selectiva**).
- 🚦 **Matriz de escalada:** **arma de fuego** > **arma blanca**. Un estado confirmado se mantiene para ese ID del tracker hasta que el operador lo descarta (tecla `d`).
- 🌐 **Alerta global:** como el tracker asigna IDs nuevos tras cortes de cámara u oclusiones, un arma confirmada activa una **alerta global**; un ID nuevo visto sosteniendo un arma hereda el color de alerta de esa arma (rojo si es de fuego, naranja si es blanca). La alerta se apaga tras `RONDAS_AMNISTIA_GLOBAL` rondas sin armas en escena.

### ⚠️ Limitaciones

> **Uso responsable:** Este es un prototipo sin precisión validada. Existe riesgo de falsos positivos algorítmicos. Su despliegue debe contemplar el marco legal local sobre privacidad (ej. Ley 29733 en Perú) y las regulaciones vigentes de aviación civil para operaciones de drones. Las capturas de las alertas muestran personas: guárdalas solo en local y define cuánto tiempo se conservan.

- **El detector de armas no se incluye: lo entrenas tú** (ver la guía). Sin él, la detección de armas queda desactivada y solo funciona la postura.
- La precisión solo se ha medido en un conjunto pequeño etiquetado a mano (42 fotogramas de videos locales), nunca con video real de un dron. Los detectores públicos anteriores fallaban con armas pequeñas.
- Una persona cuyas muñecas queden junto al arma mientras la alerta global está activa se muestra con el color de alerta del arma hasta que cese el contacto. El descarte es por ID del tracker: un ID nuevo para la misma persona puede volver a alertar.
- La detección de muñecas puede fallar con las manos ocultas; entonces el arma queda sin dueño.
- Medido solo en un equipo de escritorio (Ryzen 5 5600 + RTX 3060 de 12 GB). En GPU: video estable de 720p a 30 FPS, IA a unos 29 FPS, ~1,4 núcleos de CPU y ~350 MB de VRAM. Solo con CPU: video a 30 FPS con la IA a 12–20 FPS. Aún no se ha medido en la laptop de la demo. Las cajas pueden ir un fotograma por detrás de alguien que se mueve rápido en GPU (dos o tres en CPU).
- El posible tirador sale de la visión (quién sostiene un arma de fuego), no de dónde vino el sonido: con un solo micrófono no se puede ubicar un disparo.
- El oído usa YAMNet **especializado** en las clases de disparo (no destilado). No se ha probado con el ruido de las hélices del dron y su sensibilidad aún no se ha confirmado con disparos reales (cero falsas alarmas en 9 videos locales sin disparos). El audio se analiza en memoria y nunca se guarda.
- Micrófono en vivo solo con la webcam; el audio de los streams de red (RTSP) está pendiente.
- La regla de postura "manos alzadas" es una heurística de **demostración**, no un indicador fiable de amenaza.

### 🚀 Inicio rápido

Se necesita Python **3.12 o superior**.

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests/correr_todo.py
```

📦 Aporta tus propios archivos (están en `.gitignore`): un archivo de video (o usa tu webcam) y el detector de armas `modelos/armas_granada_v1.pt`, que se genera como explica [docs/GUIA.md](docs/GUIA.md). `yolov8n-pose.pt` lo descarga Ultralytics solo.

🔊 Para el oído, instala también **ffmpeg** (`winget install Gyan.FFmpeg`). Los pesos oficiales de YAMNet (`modelos/yamnet.h5`, 15 MB) se descargan solos la primera vez y se comprueba su SHA-256.

```bash
python main.py                                  # webcam, dispositivo autodetectado
python main.py --video clip.mp4                 # video local con su sonido y el oído (demo; GPU si hay)
python main.py --video clip.mp4 --device cpu    # lo mismo en CPU (respaldo, IA más lenta)
python main.py --video rtsp://usuario:clave@192.168.1.50:554/stream --sin-ventana --device 0
```

El dispositivo es la GPU 0 si hay CUDA disponible y la CPU en caso contrario. Al arrancar se imprime dónde corre la IA (p. ej. `[INFO] Dispositivo: GPU 0 (NVIDIA GeForce RTX 3060)`) y, si no hay GPU CUDA, un aviso bien visible. Con ventana, `q` sale y `d` descarta las alertas actuales (también el aviso de disparo); con `--sin-ventana` (equipo sin pantalla) se sale con Ctrl+C. Si falta el modelo de armas, se desactiva con un aviso.

💻 **Laptop de la demo:** instala PyTorch con CUDA como arriba (en Windows, un simple `pip install torch` instala la versión solo CPU), deja el cargador conectado y pon Windows en *Máximo rendimiento*: con batería, las laptops frenan la GPU.

### 🚧 Hoja de ruta

Las futuras actualizaciones se centrarán en la **percepción multimodal y el razonamiento asistido**:

- 👂 **Oídos (percepción de audio):** ✅ primera versión: detección de disparos con YAMNet especializado en las clases de disparo, cruzada con la visión para señalar al posible tirador. Siguiente: **destilarlo** en un modelo mínimo entrenado con el ruido de las hélices del dron y añadir **gritos**.
- 🧠 **Cerebro (LLM / IA):** integrar un LLM para el **análisis de contexto**, la **memoria conversacional** y el **apoyo a la toma de decisiones con supervisión humana en el circuito**.

### 📄 Licencia

AGPL-3.0 (requerida por Ultralytics) — ver [LICENSE](LICENSE). Las licencias de los datos de entrenamiento están en [docs/GUIA.md](docs/GUIA.md). YAMNet (código y pesos) es Apache-2.0 (Google).

---

<a id="français"></a>

## 🇫🇷 Français

Prototype de surveillance orienté edge computing pour drones à bas coût. Il lit la webcam, un flux réseau (RTSP) ou une vidéo locale, exécute **deux modèles YOLO** (pose, puis armes à l'intérieur du recadrage de chaque personne) en parallèle d'une vidéo stable en 720p à 30 FPS, **écoute les coups de feu** avec YAMNet et signale les armes tenues par une personne grâce à des heuristiques spatiales et à l'accumulation de preuves. Il est optimisé pour un GPU NVIDIA (un portable gamer avec 8 Go de VRAM suffit largement : la démo utilise environ 350 Mo de VRAM) et fonctionne toujours sur un simple CPU en secours. Chaque alerte est destinée à une **vérification humaine** ; le système ne profile pas les personnes selon leurs vêtements ou leur apparence.

📘 **Guide technique complet (en espagnol) : [docs/GUIA.md](docs/GUIA.md)** — installation, entraînement, évaluation, alertes et licences.

### 🧠 Architecture

| Module | Rôle |
|---|---|
| 🛠️ `config.py` | Toutes les constantes : modèles, seuils, classes, couleurs, règles d'escalade |
| 👁️ `vision.py` | Charge les 2 modèles YOLO ; pose avec `.track()` (FP16 sur GPU), armes sur les recadrages de personnes |
| ⚙️ `motor.py` | Thread d'IA en parallèle de la vidéo (toujours sur l'image la plus récente) et mesure des FPS |
| 👂 `yamnet.py` | YAMNet de Google en PyTorch avec ses poids officiels (sans TensorFlow) |
| 🔊 `oido.py` | Oreilles : bande son ou microphone, son synchronisé de la démo, détection des coups de feu |
| 🧾 `estado.py` | Classe `MemoriaAmenazas` : mémoire des menaces, preuves, décroissance, matrice d'escalade, alerte globale, rejet par l'opérateur, tireur possible d'un coup de feu |
| 🚨 `alertas.py` | Journal local des alertes (`alertas/alertas.jsonl` + captures annotées), y compris les coups de feu entendus avec l'ID du tireur possible |
| 📡 `captura.py` | Entrée vidéo : dernière image des caméras et flux avec reconnexion, fichiers en temps réel, réduction en 720p |
| 🎨 `interfaz.py` | Tout le dessin OpenCV : couleurs par gravité, panneau technique (FPS, périphérique, jauge des oreilles), alerte de coup de feu avec le tireur possible |
| 🎛️ `main.py` | Orchestrateur : arguments CLI, association spatiale, boucle vidéo, démarrage de l'audio |
| 🧰 `herramientas/` | Extraction d'images, outil web d'étiquetage, évaluation, conversion du jeu de données, entraînement, calibrage de l'audio (`escuchar.py`) |

⚡ **Deux rythmes :** la vidéo avance au rythme de la caméra (720p, jusqu'à 30 FPS ; les fichiers en temps réel, jamais au ralenti) pendant que l'IA tourne dans un thread parallèle sur l'image la plus récente : la pose à chaque itération et, toutes les `SALTO_FOTOGRAMAS` itérations, le modèle d'armes dans le recadrage de chaque personne. Chaque image affichée porte les derniers résultats de l'IA. Les oreilles analysent les 0,975 dernières secondes d'audio toutes les 0,25 s.

### 🎨 Ce que l'on voit à l'écran

| Couleur | Signification |
|---|---|
| 🟩 Vert | Personne sans alerte (boîte, squelette et articulations de la même couleur) |
| 🟨 Jaune | Prudence : preuves en cours, boîtes d'armes (la confirmation s'affiche sur la personne qui la tient), mains levées |
| 🟧 Orange | Arme blanche confirmée |
| 🟥 Rouge | Arme à feu confirmée, coup de feu entendu, tireur possible |

Les données techniques s'affichent en blanc sur un panneau sombre en haut à gauche : FPS de la vidéo, FPS de l'IA, `GPU`/`CPU` et la jauge de coups de feu des oreilles avec la marque du seuil (elle passe au rouge au-delà). Quand un coup de feu est entendu, pendant 3 s : bordure rouge qui pulse, bandeau avec le score et, en rouge, **POSIBLE TIRADOR** (tireur possible) : la personne visible avec le plus de signaux d'arme à feu (confirmée > la tient en ce moment > preuves accumulées). Si personne de visible n'en a, le bandeau indique **TIRADOR NO IDENTIFICADO** (tireur non identifié). Son ID est inscrit au journal des alertes. Un coup de feu ne confirme jamais une menace à lui seul : c'est un indice pour la vérification humaine.

### 🛡️ Gestion de l'occlusion et des bousculades

- 🤲 **Propriété par les poignets :** une arme n'est attribuée à une personne que si l'un de ses poignets (points clés COCO 9 et 10) se trouve à moins de `DISTANCIA_MAX_MUNECA_ARMA` (fraction de la taille de la personne) de la boîte de l'arme. Le chevauchement des boîtes lors d'une bousculade ne décide plus de la propriété. **Une arme, un seul propriétaire.**
- ➕ **Incrément de preuve fixe :** chaque tour de contact ajoute une valeur fixe (`INCREMENTO_FIJO_ARMA_*`), indépendante de la confiance de YOLO ; un simple frôlement ne confirme donc pas une menace. Les preuves non confirmées s'estompent avec le temps (**amnistie sélective**).
- 🚦 **Matrice d'escalade :** **arme à feu** > **arme blanche**. Un état confirmé reste associé à cet ID du tracker jusqu'à ce que l'opérateur le rejette (touche `d`).
- 🌐 **Alerte globale :** le tracker attribuant de nouveaux ID après une coupure de caméra ou une occlusion, une arme confirmée active une **alerte globale** ; un nouvel ID vu tenant une arme hérite de la couleur d'alerte de cette arme (rouge pour une arme à feu, orange pour une arme blanche). L'alerte s'éteint après `RONDAS_AMNISTIA_GLOBAL` tours sans arme dans la scène.

### ⚠️ Limites connues

> **Usage responsable :** Ceci est un prototype sans précision validée. Il existe un risque de faux positifs algorithmiques. Son déploiement doit tenir compte du cadre juridique local sur la vie privée (p. ex. la loi 29733 au Pérou) et de la réglementation en vigueur de l'aviation civile pour l'exploitation de drones. Les captures d'alerte montrent des personnes : conservez-les uniquement en local et définissez une durée de conservation.

- **Le détecteur d'armes n'est pas fourni : vous l'entraînez** (voir le guide). Sans lui, la détection d'armes est désactivée et seule la pose fonctionne.
- La précision n'a été mesurée que sur un petit jeu étiqueté à la main (42 images de vidéos locales), jamais sur de vraies images de drone. Les détecteurs publics testés auparavant échouaient sur les petites armes.
- Une personne dont les poignets se trouvent près de l'arme pendant l'alerte globale s'affiche dans la couleur d'alerte de l'arme jusqu'à la fin du contact. Le rejet se fait par ID du tracker : un nouvel ID pour la même personne peut déclencher une nouvelle alerte.
- La détection des poignets peut échouer si les mains sont cachées ; l'arme n'a alors pas de propriétaire.
- Mesuré sur un seul ordinateur de bureau (Ryzen 5 5600 + RTX 3060 12 Go). Sur GPU : vidéo 720p stable à 30 FPS, IA à environ 29 FPS, environ 1,4 cœur de CPU et 350 Mo de VRAM. CPU seul : vidéo à 30 FPS avec l'IA à 12–20 FPS. Le portable de la démo n'a pas encore été mesuré. Les boîtes peuvent avoir environ une image de retard sur une personne qui bouge vite sur GPU (deux ou trois sur CPU).
- Le tireur possible est déduit de la vision (qui tient une arme à feu), pas de l'origine du son : un seul microphone ne peut pas localiser un coup de feu.
- Les oreilles utilisent YAMNet **spécialisé** dans les classes de coups de feu (pas distillé). Elles n'ont pas été testées avec le bruit des hélices du drone et leur sensibilité n'a pas encore été confirmée avec de vrais coups de feu (aucune fausse alerte sur 9 vidéos locales sans coups de feu). L'audio est analysé en mémoire et n'est jamais enregistré.
- Microphone en direct uniquement avec la webcam ; l'audio des flux réseau (RTSP) est à venir.
- La règle de posture « mains levées » est une heuristique de **démonstration**, pas un indicateur fiable de menace.

### 🚀 Démarrage rapide

Python **3.12 ou supérieur** est requis.

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS : source venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests/correr_todo.py
```

📦 Fournissez vos propres fichiers (ignorés par git) : un fichier vidéo (ou utilisez votre webcam) et le détecteur d'armes `modelos/armas_granada_v1.pt`, généré comme expliqué dans [docs/GUIA.md](docs/GUIA.md). `yolov8n-pose.pt` est téléchargé automatiquement par Ultralytics.

🔊 Pour les oreilles, installez aussi **ffmpeg** (`winget install Gyan.FFmpeg`). Les poids officiels de YAMNet (`modelos/yamnet.h5`, 15 Mo) sont téléchargés au premier lancement et vérifiés par leur SHA-256.

```bash
python main.py                                  # webcam, périphérique autodétecté
python main.py --video clip.mp4                 # vidéo locale avec son et oreilles (démo ; GPU si disponible)
python main.py --video clip.mp4 --device cpu    # la même chose sur CPU (secours, IA plus lente)
python main.py --video rtsp://utilisateur:mdp@192.168.1.50:554/stream --sin-ventana --device 0
```

Le périphérique est le GPU 0 si CUDA est disponible, sinon le CPU. Au démarrage, il affiche où tourne l'IA (p. ex. `[INFO] Dispositivo: GPU 0 (NVIDIA GeForce RTX 3060)`) et un avertissement bien visible s'il n'y a pas de GPU CUDA. Avec fenêtre, `q` quitte et `d` rejette les alertes en cours (y compris l'alerte de coup de feu) ; avec `--sin-ventana` (sans écran), quittez avec Ctrl+C. Un modèle d'armes manquant est désactivé avec un avertissement.

💻 **Portable de la démo :** installez PyTorch avec CUDA comme ci-dessus (sous Windows, un simple `pip install torch` installe la version CPU uniquement), laissez le chargeur branché et réglez Windows sur *Performances optimales* : sur batterie, les portables brident le GPU.

### 🚧 Feuille de route

Les prochaines mises à jour se concentreront sur la **perception multimodale et le raisonnement assisté** :

- 👂 **Oreilles (perception audio) :** ✅ première version : détection des coups de feu avec YAMNet spécialisé dans les classes de coups de feu, croisée avec la vision pour désigner le tireur possible. Ensuite : le **distiller** en un modèle minuscule entraîné avec le bruit des hélices du drone et ajouter les **cris**.
- 🧠 **Cerveau (LLM / IA) :** intégrer un LLM pour l'**analyse du contexte**, la **mémoire conversationnelle** et l'**aide à la décision avec supervision humaine dans la boucle**.

### 📄 Licence

AGPL-3.0 (exigée par Ultralytics) — voir [LICENSE](LICENSE). Les licences des données d'entraînement figurent dans [docs/GUIA.md](docs/GUIA.md). YAMNet (code et poids) est sous Apache-2.0 (Google).

---

<a id="中文"></a>

## 🇨🇳 中文

面向低成本无人机的边缘计算监控原型。系统读取摄像头、网络流（RTSP）或本地视频，在稳定的 720p/30 FPS 视频之外并行运行**两个 YOLO 模型**（先姿态，再在每个人的裁剪区域内检测武器），用 YAMNet **监听枪声**，并通过空间启发式规则和证据累积，标记持有武器的人员。针对 NVIDIA GPU 优化（8 GB 显存的游戏笔记本绰绰有余：演示约占 350 MB 显存），普通 CPU 仍可作为备用方案运行。所有警报均供**人工复核**；系统不会根据衣着或外貌对人进行画像。

📘 **完整技术指南（西班牙语）：[docs/GUIA.md](docs/GUIA.md)** — 安装、训练、评估、警报与许可证。

### 🧠 架构

| 模块 | 职责 |
|---|---|
| 🛠️ `config.py` | 所有常量：模型、阈值、类别集合、颜色、升级规则 |
| 👁️ `vision.py` | 加载 2 个 YOLO 模型；姿态使用 `.track()`（GPU 上 FP16），武器在人物裁剪区域内检测 |
| ⚙️ `motor.py` | 与视频并行的 AI 线程（始终处理最新一帧）及 FPS 统计 |
| 👂 `yamnet.py` | Google 的 YAMNet（PyTorch 实现，使用官方权重，无需 TensorFlow） |
| 🔊 `oido.py` | 耳朵：视频音轨或麦克风、演示音频同步播放、枪声检测 |
| 🧾 `estado.py` | `MemoriaAmenazas` 类：威胁记忆、证据、衰减、升级矩阵、全局警报、操作员解除、枪声的可能开枪者 |
| 🚨 `alertas.py` | 本地警报日志（`alertas/alertas.jsonl` + 带标注的截图），包括听到的枪声及可能开枪者的 ID |
| 📡 `captura.py` | 视频输入：摄像头/视频流取最新帧并自动重连，本地文件按真实时间播放，缩放到 720p |
| 🎨 `interfaz.py` | 全部 OpenCV 绘制：按严重程度配色、技术面板（FPS、设备、耳朵电平条）、带可能开枪者的枪声警报 |
| 🎛️ `main.py` | 调度器：命令行参数、空间匹配、视频主循环、音频启动 |
| 🧰 `herramientas/` | 抽帧、网页标注工具、评估、数据集转换、训练、音频校准（`escuchar.py`） |

⚡ **两种节奏：** 视频按摄像头节奏播放（720p，最高 30 FPS；本地文件按真实时间播放，不会变成慢动作），AI 在并行线程中处理最新一帧：每次迭代运行姿态模型，每隔 `SALTO_FOTOGRAMAS` 次迭代在每个人的裁剪区域内运行武器模型。每一帧显示的都是 AI 的最新结果。耳朵每 0.25 秒分析最近 0.975 秒的音频。

### 🎨 屏幕上显示的内容

| 颜色 | 含义 |
|---|---|
| 🟩 绿色 | 无警报的人员（边框、骨架和关节使用同一颜色） |
| 🟨 黄色 | 注意：证据累积中、武器框（确认结果显示在持有者身上）、举手 |
| 🟧 橙色 | 已确认刀具 |
| 🟥 红色 | 已确认枪械、听到枪声、可能的开枪者 |

技术数据以白字显示在左上角的深色面板上：视频 FPS、AI FPS、`GPU`/`CPU`，以及耳朵的枪声电平条和阈值标记（超过阈值时变红）。听到枪声后的 3 秒内：红色边框闪动，横幅显示得分，并以红色标出 **POSIBLE TIRADOR**（可能的开枪者）：画面中持枪信号最强的人（已确认 > 正持有枪械 > 累积证据）。若画面中无人具备这些信号，横幅显示 **TIRADOR NO IDENTIFICADO**（未识别开枪者）。其 ID 会写入警报日志。枪声本身从不确认威胁：它只是供人工复核的线索。

### 🛡️ 如何处理遮挡与扭打

- 🤲 **基于手腕的归属：** 只有当某人的手腕（COCO 关键点 9 和 10）与武器框的距离小于 `DISTANCIA_MAX_MUNECA_ARMA`（相对于该人身高的比例）时，武器才归属于这个人。扭打时人物框的重叠不再决定归属。**一把武器只有一个持有者。**
- ➕ **固定证据增量：** 每一轮接触累加固定数值（`INCREMENTO_FIJO_ARMA_*`），与 YOLO 置信度无关，因此短暂擦碰不会确认威胁。未确认的证据会随时间衰减（**选择性赦免**）。
- 🚦 **升级矩阵：** **枪械** > **刀具**。已确认的状态会一直保留给该跟踪器 ID，直到操作员解除（按 `d` 键）。
- 🌐 **全局警报：** 镜头切换或遮挡后跟踪器会分配新 ID，因此一旦确认武器就会开启**全局警报**；持有武器的新 ID 会在显示上继承该武器的警报颜色（枪械为红色，刀具为橙色）。场景中连续 `RONDAS_AMNISTIA_GLOBAL` 轮没有武器时警报关闭。

### ⚠️ 已知限制

> **负责任使用：** 这是一个尚未验证准确率的原型，存在算法误报的风险。任何部署都必须考虑当地的隐私法律框架（例如秘鲁第 29733 号法律）以及现行的无人机民用航空法规。警报截图包含人物影像：请仅在本地保存，并制定保存期限。

- **武器检测器不包含在仓库中，需要自行训练**（见指南）。没有它时，武器检测关闭，仅运行姿态检测。
- 准确率只在一个手工标注的小数据集（来自本地视频的 42 帧）上测量过，从未使用真实无人机画面。此前测试的公开检测器无法识别小型武器。
- 全局警报开启期间，手腕靠近武器的人会以该武器的警报颜色显示，直到接触结束。解除按跟踪器 ID 进行，同一个人获得新 ID 后可能再次报警。
- 手部被遮挡时手腕检测可能失败，此时武器没有持有者。
- 仅在一台台式机（Ryzen 5 5600 + RTX 3060 12 GB）上测量。GPU 上：720p 视频稳定在 30 FPS，AI 约 29 FPS，约占 1.4 个 CPU 核心和 350 MB 显存。仅用 CPU：视频 30 FPS，AI 为 12–20 FPS。尚未在演示用笔记本上测量。人员快速移动时，GPU 上边框约落后一帧（CPU 上两到三帧）。
- 可能的开枪者由视觉推断（谁持有枪械），而非声音来源：单个麦克风无法定位枪声。
- 耳朵使用针对枪声类别**特化**的 YAMNet（尚未蒸馏）。尚未在无人机旋翼噪声下测试，灵敏度也尚未用真实枪声确认（在 9 段不含枪声的本地视频中零误报）。音频只在内存中分析，从不保存。
- 实时麦克风仅支持配合摄像头使用；网络流（RTSP）的音频尚待实现。
- “举手”姿态规则仅为**演示**用启发式，并非可靠的威胁指标。

### 🚀 快速开始

需要 Python **3.12 或更高版本**。

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests/correr_todo.py
```

📦 请自行准备以下文件（已被 git 忽略）：一个视频文件（或使用摄像头），以及按 [docs/GUIA.md](docs/GUIA.md) 说明生成的武器检测器 `modelos/armas_granada_v1.pt`。`yolov8n-pose.pt` 会由 Ultralytics 自动下载。

🔊 耳朵功能还需安装 **ffmpeg**（`winget install Gyan.FFmpeg`）。YAMNet 官方权重（`modelos/yamnet.h5`，15 MB）会在首次运行时自动下载，并校验其 SHA-256。

```bash
python main.py                                  # 摄像头，自动检测设备
python main.py --video clip.mp4                 # 本地视频，带声音和耳朵（演示；有 GPU 时使用 GPU）
python main.py --video clip.mp4 --device cpu    # 同上，使用 CPU（备用，AI 较慢）
python main.py --video rtsp://用户:密码@192.168.1.50:554/stream --sin-ventana --device 0
```

若 CUDA 可用，默认使用 GPU 0，否则使用 CPU。启动时会打印 AI 运行在哪里（例如 `[INFO] Dispositivo: GPU 0 (NVIDIA GeForce RTX 3060)`），若没有 CUDA GPU 会显示醒目的警告。有窗口时，按 `q` 退出，按 `d` 解除当前警报（包括枪声提示）；使用 `--sin-ventana`（无显示器）时用 Ctrl+C 退出。缺少武器模型时会被禁用并给出警告。

💻 **演示用笔记本：** 按上文安装带 CUDA 的 PyTorch（在 Windows 上，直接 `pip install torch` 只会安装 CPU 版本），保持充电器连接，并将 Windows 设为“最佳性能”：使用电池时笔记本会限制 GPU。

### 🚧 路线图

项目后续更新将聚焦于**多模态感知与辅助推理**：

- 👂 **耳朵（音频感知）：** ✅ 第一版：使用针对枪声类别特化的 YAMNet 检测枪声，并与视觉交叉验证以指出可能的开枪者。下一步：将其**蒸馏**为使用无人机旋翼噪声训练的小模型，并增加**尖叫**检测。
- 🧠 **大脑（LLM / AI）：** 集成大语言模型，用于**上下文分析**、**对话记忆**和**有人类监督介入的决策支持**。

### 📄 许可证

AGPL-3.0（Ultralytics 要求）— 见 [LICENSE](LICENSE)。训练数据的许可证见 [docs/GUIA.md](docs/GUIA.md)。YAMNet（代码和权重）采用 Apache-2.0（Google）。

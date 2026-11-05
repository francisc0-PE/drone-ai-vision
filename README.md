<div align="center">

# 🚁 Drone AI Vision 👁️ 🛡️

**Real-time multi-model threat detection for low-cost edge drones**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue?style=for-the-badge)

![Demo YOLOv8-Pose](assets/demo_drone.gif)

[🇬🇧 English](#english) · [🇪🇸 Español](#español) · [🇫🇷 Français](#français) · [🇨🇳 中文](#中文)

</div>

---

<a id="english"></a>

## 🇬🇧 English

Edge-oriented surveillance prototype for low-cost drones. It reads a webcam or a local video, runs **two YOLO models concurrently** (pose, weapons) and flags weapons held by a person using spatial heuristics and accumulated evidence. Every alert is meant for **human review**; the system does not profile people by clothing or appearance.

### 🧠 Architecture

| Module | Responsibility |
|---|---|
| 🛠️ `config.py` | All constants: models, thresholds, class sets, colors, escalation rules |
| 👁️ `vision.py` | Loads the 2 YOLO models and runs `.track()` (FP16 on GPU, `persist=True`) |
| 🧾 `estado.py` | `MemoriaAmenazas` class: threat memory, evidence, decay, escalation matrix, global alert |
| 🎨 `interfaz.py` | All OpenCV drawing (boxes, skeletons, traffic-light colors, FPS) |
| 🎛️ `main.py` | Orchestrator: CLI arguments, capture, `ThreadPoolExecutor(2)`, spatial matching, main loop |

⚡ **Per frame:** the pose model runs on every frame; the weapon model runs every `SALTO_FOTOGRAMAS` frames (**frame skipping**) and its last detections are redrawn in between.

### 🛡️ How it handles occlusion and struggles

- 🤲 **Wrist-based ownership:** a weapon is assigned to a person only if one of their wrists (COCO keypoints 9 and 10) is within `DISTANCIA_MAX_MUNECA_ARMA` (a fraction of the person's height) of the weapon box. Overlapping person boxes during a struggle no longer decide ownership. **One weapon, one owner.**
- ➕ **Fixed evidence increment:** each round of contact adds a fixed amount (`INCREMENTO_FIJO_ARMA_*`), independent of YOLO confidence, so a brief brush does not confirm a threat. Unconfirmed evidence decays over time (**selective amnesty**).
- 🚦 **Escalation matrix:** **firearm** > **bladed weapon**. Confirmed weapon states are **permanent** for that tracker ID.
- 🌐 **Global alert:** because the tracker assigns new IDs after camera cuts or occlusion, a confirmed weapon turns on a **global alert**; a new ID seen holding a weapon inherits the red state visually. The alert switches off after `RONDAS_AMNISTIA_GLOBAL` rounds with no weapon in the scene.

### ⚠️ Limitations

> **Responsible use:** This is a prototype without formal accuracy metrics. There is a risk of algorithmic false positives. Any deployment must consider local privacy law (e.g. Law 29733 in Peru) and current civil aviation regulations for drone operations.

- A person who briefly holds the weapon's position while the global alert is active is shown red until contact ends.
- Wrist detection can fail when hands are hidden; the weapon then has no owner.
- Performance depends on the GPU and has not been benchmarked across hardware.
- The weapon model is **not included** (see below).
- The "hands raised" posture rule is a **demo** heuristic, not a reliable threat indicator.

### 🚀 Quick Start

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 Provide your own files (they are git-ignored):

- `yolov8n-pose.pt` (downloaded automatically by Ultralytics)
- `modelos/cuchillos.pt` (firearm + bladed-weapon detector, optional)
- a video file, or use your webcam (the default)

```bash
python main.py                                  # webcam, device auto-detected
python main.py --video test.mp4 --device cpu    # local video, force CPU
python main.py --video 0 --device 0             # webcam 0, GPU 0
```

The device defaults to GPU 0 when CUDA is available, otherwise CPU. Press `q` to quit. A missing optional model is disabled with a warning.

### 🚧 Roadmap

Future updates will focus on **multimodal perception and assisted reasoning**:

- 👂 **Ears (audio perception):** integrate audio processing to detect sound anomalies such as **gunshots or screams**, and cross-reference them with the visual detections.
- 🧠 **Brain (LLM / AI reasoning):** integrate an LLM for **context analysis**, **conversational memory** and **decision support with human-in-the-loop supervision**.

### 📄 License

AGPL-3.0 (required by Ultralytics) — see [LICENSE](LICENSE).

---

<a id="español"></a>

## 🇪🇸 Español

Prototipo de vigilancia orientado a edge computing para drones de bajo costo. Lee la webcam o un video local, ejecuta **dos modelos YOLO en paralelo** (postura, armamento) y señala armas sostenidas por una persona mediante heurísticas espaciales y acumulación de evidencia. Toda alerta está pensada para **revisión humana**; el sistema no perfila a las personas por su ropa o apariencia.

### 🧠 Arquitectura

| Módulo | Responsabilidad |
|---|---|
| 🛠️ `config.py` | Todas las constantes: modelos, umbrales, clases, colores, reglas de escalada |
| 👁️ `vision.py` | Carga los 2 modelos YOLO y ejecuta `.track()` (FP16 en GPU, `persist=True`) |
| 🧾 `estado.py` | Clase `MemoriaAmenazas`: memoria de amenazas, evidencia, decaimiento, matriz de escalada, alerta global |
| 🎨 `interfaz.py` | Todo el dibujado con OpenCV (cajas, esqueletos, semáforo, FPS) |
| 🎛️ `main.py` | Orquestador: argumentos CLI, captura, `ThreadPoolExecutor(2)`, cruce espacial, bucle principal |

⚡ **Por fotograma:** el modelo de postura corre en todos; el de armamento corre cada `SALTO_FOTOGRAMAS` fotogramas (**salto de fotogramas**) y se reutilizan sus últimas detecciones entre medias.

### 🛡️ Cómo resuelve la oclusión y los forcejeos

- 🤲 **Asociación por Muñecas:** un arma se asigna a una persona solo si una de sus muñecas (keypoints COCO 9 y 10) está a menos de `DISTANCIA_MAX_MUNECA_ARMA` (fracción de la altura de la persona) de la caja del arma. El solape de cajas de personas en un forcejeo ya no decide la propiedad. **Un arma, un dueño.**
- ➕ **Incremento fijo de evidencia:** cada ronda de contacto suma una cantidad fija (`INCREMENTO_FIJO_ARMA_*`), independiente de la confianza de YOLO, así un roce breve no confirma una amenaza. La evidencia no confirmada decae con el tiempo (**Amnistía Selectiva**).
- 🚦 **Matriz de escalada:** **arma de fuego** > **arma blanca**. Los estados confirmados por arma son **permanentes** para ese ID del tracker.
- 🌐 **Alerta global:** como el tracker asigna IDs nuevos tras cortes de cámara u oclusiones, un arma confirmada activa una **alerta global**; un ID nuevo visto sosteniendo un arma hereda visualmente el estado rojo. La alerta se apaga tras `RONDAS_AMNISTIA_GLOBAL` rondas sin armas en escena.

### ⚠️ Limitaciones

> **Uso responsable:** Este es un prototipo sin métricas formales de precisión. Existe riesgo de falsos positivos algorítmicos. Su despliegue debe contemplar el marco legal local sobre privacidad (ej. Ley 29733 en Perú) y las regulaciones vigentes de aviación civil para operaciones de drones.

- Una persona cuyas muñecas queden junto al arma mientras la alerta global está activa se muestra en rojo hasta que cese el contacto.
- La detección de muñecas puede fallar con las manos ocultas; entonces el arma queda sin dueño.
- El rendimiento depende de la GPU y no se ha medido en distintos equipos.
- El modelo de armamento **no se incluye** (ver abajo).
- La regla de postura "manos alzadas" es una heurística de **demostración**, no un indicador fiable de amenaza.

### 🚀 Inicio rápido

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 Aporta tus propios archivos (están en `.gitignore`):

- `yolov8n-pose.pt` (Ultralytics lo descarga solo)
- `modelos/cuchillos.pt` (detector de armas de fuego y blancas, opcional)
- un archivo de video, o usa tu webcam (opción por defecto)

```bash
python main.py                                  # webcam, dispositivo autodetectado
python main.py --video test.mp4 --device cpu    # video local, forzar CPU
python main.py --video 0 --device 0             # webcam 0, GPU 0
```

El dispositivo es la GPU 0 si hay CUDA disponible y la CPU en caso contrario. Pulsa `q` para salir. Si falta un modelo opcional, se desactiva con un aviso.

### 🚧 Hoja de ruta

Las futuras actualizaciones se centrarán en la **percepción multimodal y el razonamiento asistido**:

- 👂 **Oídos (percepción de audio):** integrar procesamiento de audio para detectar anomalías sonoras como **disparos o gritos**, y cruzarlas con las detecciones visuales.
- 🧠 **Cerebro (LLM / IA):** integrar un LLM para el **análisis de contexto**, la **memoria conversacional** y el **apoyo a la toma de decisiones con supervisión humana en el circuito**.

### 📄 Licencia

AGPL-3.0 (requerida por Ultralytics) — ver [LICENSE](LICENSE).

---

<a id="français"></a>

## 🇫🇷 Français

Prototype de surveillance orienté edge computing pour drones à bas coût. Il lit la webcam ou une vidéo locale, exécute **deux modèles YOLO en parallèle** (pose, armes) et signale les armes tenues par une personne grâce à des heuristiques spatiales et à l'accumulation de preuves. Chaque alerte est destinée à une **vérification humaine** ; le système ne profile pas les personnes selon leurs vêtements ou leur apparence.

### 🧠 Architecture

| Module | Rôle |
|---|---|
| 🛠️ `config.py` | Toutes les constantes : modèles, seuils, classes, couleurs, règles d'escalade |
| 👁️ `vision.py` | Charge les 2 modèles YOLO et exécute `.track()` (FP16 sur GPU, `persist=True`) |
| 🧾 `estado.py` | Classe `MemoriaAmenazas` : mémoire des menaces, preuves, décroissance, matrice d'escalade, alerte globale |
| 🎨 `interfaz.py` | Tout le dessin OpenCV (boîtes, squelettes, code couleur, FPS) |
| 🎛️ `main.py` | Orchestrateur : arguments CLI, capture, `ThreadPoolExecutor(2)`, association spatiale, boucle principale |

⚡ **Par image :** le modèle de pose tourne sur chaque image ; celui des armes tourne toutes les `SALTO_FOTOGRAMAS` images (**saut d'images**), et ses dernières détections sont réaffichées entre-temps.

### 🛡️ Gestion de l'occlusion et des bousculades

- 🤲 **Propriété par les poignets :** une arme n'est attribuée à une personne que si l'un de ses poignets (points clés COCO 9 et 10) se trouve à moins de `DISTANCIA_MAX_MUNECA_ARMA` (fraction de la taille de la personne) de la boîte de l'arme. Le chevauchement des boîtes lors d'une bousculade ne décide plus de la propriété. **Une arme, un seul propriétaire.**
- ➕ **Incrément de preuve fixe :** chaque tour de contact ajoute une valeur fixe (`INCREMENTO_FIJO_ARMA_*`), indépendante de la confiance de YOLO ; un simple frôlement ne confirme donc pas une menace. Les preuves non confirmées s'estompent avec le temps (**amnistie sélective**).
- 🚦 **Matrice d'escalade :** **arme à feu** > **arme blanche**. Les états confirmés par arme sont **permanents** pour cet ID du tracker.
- 🌐 **Alerte globale :** le tracker attribuant de nouveaux ID après une coupure de caméra ou une occlusion, une arme confirmée active une **alerte globale** ; un nouvel ID vu tenant une arme hérite visuellement de l'état rouge. L'alerte s'éteint après `RONDAS_AMNISTIA_GLOBAL` tours sans arme dans la scène.

### ⚠️ Limites connues

> **Usage responsable :** Ceci est un prototype sans métriques formelles de précision. Il existe un risque de faux positifs algorithmiques. Son déploiement doit tenir compte du cadre juridique local sur la vie privée (p. ex. la loi 29733 au Pérou) et de la réglementation en vigueur de l'aviation civile pour l'exploitation de drones.

- Une personne dont les poignets se trouvent près de l'arme pendant l'alerte globale s'affiche en rouge jusqu'à la fin du contact.
- La détection des poignets peut échouer si les mains sont cachées ; l'arme n'a alors pas de propriétaire.
- Les performances dépendent du GPU et n'ont pas été mesurées sur plusieurs machines.
- Le modèle d'armes **n'est pas fourni** (voir ci-dessous).
- La règle de posture « mains levées » est une heuristique de **démonstration**, pas un indicateur fiable de menace.

### 🚀 Démarrage rapide

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS : source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 Fournissez vos propres fichiers (ignorés par git) :

- `yolov8n-pose.pt` (téléchargé automatiquement par Ultralytics)
- `modelos/cuchillos.pt` (détecteur d'armes à feu et d'armes blanches, optionnel)
- un fichier vidéo, ou utilisez votre webcam (option par défaut)

```bash
python main.py                                  # webcam, périphérique autodétecté
python main.py --video test.mp4 --device cpu    # vidéo locale, forcer le CPU
python main.py --video 0 --device 0             # webcam 0, GPU 0
```

Le périphérique est le GPU 0 si CUDA est disponible, sinon le CPU. Appuyez sur `q` pour quitter. Un modèle optionnel manquant est désactivé avec un avertissement.

### 🚧 Feuille de route

Les prochaines mises à jour se concentreront sur la **perception multimodale et le raisonnement assisté** :

- 👂 **Oreilles (perception audio) :** intégrer le traitement audio pour détecter des anomalies sonores comme des **coups de feu ou des cris**, et les croiser avec les détections visuelles.
- 🧠 **Cerveau (LLM / IA) :** intégrer un LLM pour l'**analyse du contexte**, la **mémoire conversationnelle** et l'**aide à la décision avec supervision humaine dans la boucle**.

### 📄 Licence

AGPL-3.0 (exigée par Ultralytics) — voir [LICENSE](LICENSE).

---

<a id="中文"></a>

## 🇨🇳 中文

面向低成本无人机的边缘计算监控原型。系统读取摄像头或本地视频，**并行运行两个 YOLO 模型**（姿态、武器），并通过空间启发式规则和证据累积，标记持有武器的人员。所有警报均供**人工复核**；系统不会根据衣着或外貌对人进行画像。

### 🧠 架构

| 模块 | 职责 |
|---|---|
| 🛠️ `config.py` | 所有常量：模型、阈值、类别集合、颜色、升级规则 |
| 👁️ `vision.py` | 加载 2 个 YOLO 模型并执行 `.track()`（GPU 上 FP16，`persist=True`） |
| 🧾 `estado.py` | `MemoriaAmenazas` 类：威胁记忆、证据、衰减、升级矩阵、全局警报 |
| 🎨 `interfaz.py` | 全部 OpenCV 绘制（边框、骨架、红绿灯配色、FPS） |
| 🎛️ `main.py` | 调度器：命令行参数、采集、`ThreadPoolExecutor(2)`、空间匹配、主循环 |

⚡ **每帧处理：** 姿态模型逐帧运行；武器模型每隔 `SALTO_FOTOGRAMAS` 帧运行一次（**跳帧**），中间帧复用上一次的检测结果。

### 🛡️ 如何处理遮挡与扭打

- 🤲 **基于手腕的归属：** 只有当某人的手腕（COCO 关键点 9 和 10）与武器框的距离小于 `DISTANCIA_MAX_MUNECA_ARMA`（相对于该人身高的比例）时，武器才归属于这个人。扭打时人物框的重叠不再决定归属。**一把武器只有一个持有者。**
- ➕ **固定证据增量：** 每一轮接触累加固定数值（`INCREMENTO_FIJO_ARMA_*`），与 YOLO 置信度无关，因此短暂擦碰不会确认威胁。未确认的证据会随时间衰减（**选择性赦免**）。
- 🚦 **升级矩阵：** **枪械** > **刀具**。由武器确认的状态对该跟踪器 ID **永久有效**。
- 🌐 **全局警报：** 镜头切换或遮挡后跟踪器会分配新 ID，因此一旦确认武器就会开启**全局警报**；持有武器的新 ID 会在显示上继承红色状态。场景中连续 `RONDAS_AMNISTIA_GLOBAL` 轮没有武器时警报关闭。

### ⚠️ 已知限制

> **负责任使用：** 这是一个没有正式准确率指标的原型，存在算法误报的风险。任何部署都必须考虑当地的隐私法律框架（例如秘鲁第 29733 号法律）以及现行的无人机民用航空法规。

- 全局警报开启期间，手腕靠近武器的人会显示为红色，直到接触结束。
- 手部被遮挡时手腕检测可能失败，此时武器没有持有者。
- 性能取决于 GPU，尚未在多种硬件上进行基准测试。
- 武器模型**不包含在仓库中**（见下文）。
- “举手”姿态规则仅为**演示**用启发式，并非可靠的威胁指标。

### 🚀 快速开始

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 请自行准备以下文件（已被 git 忽略）：

- `yolov8n-pose.pt`（Ultralytics 会自动下载）
- `modelos/cuchillos.pt`（枪械与刀具检测器，可选）
- 一个视频文件，或使用摄像头（默认）

```bash
python main.py                                  # 摄像头，自动检测设备
python main.py --video test.mp4 --device cpu    # 本地视频，强制使用 CPU
python main.py --video 0 --device 0             # 摄像头 0，GPU 0
```

若 CUDA 可用，默认使用 GPU 0，否则使用 CPU。按 `q` 退出。缺少的可选模型会被禁用并给出警告。

### 🚧 路线图

项目后续更新将聚焦于**多模态感知与辅助推理**：

- 👂 **耳朵（音频感知）：** 集成音频处理，检测**枪声、尖叫**等异常声音，并与视觉检测结果交叉验证。
- 🧠 **大脑（LLM / AI）：** 集成大语言模型，用于**上下文分析**、**对话记忆**和**有人类监督介入的决策支持**。

### 📄 许可证

AGPL-3.0（Ultralytics 要求）— 见 [LICENSE](LICENSE)。

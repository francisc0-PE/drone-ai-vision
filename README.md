<div align="center">

# 🚁 Drone AI Vision 👁️ 🛡️

**Real-time multi-model threat detection for low-cost edge drones**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

[🇬🇧 English](#english) · [🇪🇸 Español](#español) · [🇫🇷 Français](#français) · [🇨🇳 中文](#中文)

</div>

---

<a id="english"></a>

## 🇬🇧 English

Edge-oriented surveillance prototype for low-cost drones. It reads a local video, runs **three YOLO models concurrently** (pose, caps, weapons) and escalates a per-person threat state using spatial heuristics and accumulated evidence.

### 🧠 Architecture

| Module | Responsibility |
|---|---|
| 🛠️ `config.py` | All constants: models, thresholds, class sets, colors, escalation rules |
| 👁️ `vision.py` | Loads the 3 YOLO models and runs `.track()` (FP16, `persist=True`) |
| 🧾 `estado.py` | Threat memory, evidence accumulators, escalation matrix, global alert |
| 🎨 `interfaz.py` | All OpenCV drawing (boxes, skeletons, traffic-light colors, FPS) |
| 🎛️ `main.py` | Orchestrator: video capture, `ThreadPoolExecutor(3)`, spatial matching, main loop |

⚡ **Per frame:** the pose model runs on every frame; cap and weapon models run every `SALTO_FOTOGRAMAS` frames (**frame skipping**) and their last detections are redrawn in between.

### 🛡️ How it handles occlusion and struggles

- 🤲 **Wrist-based ownership:** a weapon is assigned to a person only if one of their wrists (COCO keypoints 9 and 10) is within `DISTANCIA_MAX_MUNECA_ARMA` (a fraction of the person's height) of the weapon box. Overlapping person boxes during a struggle no longer decide ownership. **One weapon, one owner.**
- ➕ **Fixed evidence increment:** each round of contact adds a fixed amount (`INCREMENTO_FIJO_ARMA_*`), independent of YOLO confidence, so a brief brush does not confirm a threat. Unconfirmed evidence decays over time (**selective amnesty**).
- 🚦 **Escalation matrix:** **firearm** > **bladed weapon** > **cap (suspect)**. Confirmed weapon states are **permanent** for that tracker ID.
- 🌐 **Global alert:** because the tracker assigns new IDs after camera cuts or occlusion, a confirmed weapon turns on a **global alert**; a new ID seen holding a weapon inherits the red state visually. The alert switches off after `RONDAS_AMNISTIA_GLOBAL` rounds with no weapon in the scene.

### ⚠️ Limitations

- A person who briefly holds the weapon's position while the global alert is active is shown red until contact ends.
- Wrist detection can fail when hands are hidden; the weapon then has no owner.
- Performance depends on the GPU and has not been benchmarked across hardware.
- Cap/weapon models are **not included** (see below).

### 🚀 Quick Start

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 Provide your own files (they are git-ignored):

- `yolov8n-pose.pt` (downloaded automatically by Ultralytics)
- `modelos/gorras.pt` (cap detector, optional)
- `modelos/cuchillos.pt` (firearm + bladed-weapon detector, optional)
- a video at `RUTA_VIDEO` in `config.py` (falls back to `test.mp4`)

```bash
python main.py
```

Press `q` to quit. Optional models that are missing are disabled with a warning.

### 🚧 Roadmap

Future updates will focus on **multimodal perception and autonomous reasoning**:

- 👂 **Ears (audio perception):** integrate audio processing to detect sound anomalies such as **gunshots or screams**, and cross-reference them with the visual detections.
- 🧠 **Brain (LLM / AI reasoning):** integrate an LLM for **context analysis**, **conversational memory** and **real-time tactical decision-making**.

### 📄 License

MIT — see [LICENSE](LICENSE).

---

<a id="español"></a>

## 🇪🇸 Español

Prototipo de vigilancia orientado a edge computing para drones de bajo costo. Lee un video local, ejecuta **tres modelos YOLO en paralelo** (postura, gorras, armamento) y escala un estado de amenaza por persona mediante heurísticas espaciales y acumulación de evidencia.

### 🧠 Arquitectura

| Módulo | Responsabilidad |
|---|---|
| 🛠️ `config.py` | Todas las constantes: modelos, umbrales, clases, colores, reglas de escalada |
| 👁️ `vision.py` | Carga los 3 modelos YOLO y ejecuta `.track()` (FP16, `persist=True`) |
| 🧾 `estado.py` | Memoria de amenazas, acumuladores de evidencia, matriz de escalada, alerta global |
| 🎨 `interfaz.py` | Todo el dibujado con OpenCV (cajas, esqueletos, semáforo, FPS) |
| 🎛️ `main.py` | Orquestador: captura, `ThreadPoolExecutor(3)`, cruce espacial, bucle principal |

⚡ **Por fotograma:** el modelo de postura corre en todos; los de gorras y armamento corren cada `SALTO_FOTOGRAMAS` fotogramas (**salto de fotogramas**) y se reutilizan sus últimas detecciones entre medias.

### 🛡️ Cómo resuelve la oclusión y los forcejeos

- 🤲 **Asociación por Muñecas:** un arma se asigna a una persona solo si una de sus muñecas (keypoints COCO 9 y 10) está a menos de `DISTANCIA_MAX_MUNECA_ARMA` (fracción de la altura de la persona) de la caja del arma. El solape de cajas de personas en un forcejeo ya no decide la propiedad. **Un arma, un dueño.**
- ➕ **Incremento fijo de evidencia:** cada ronda de contacto suma una cantidad fija (`INCREMENTO_FIJO_ARMA_*`), independiente de la confianza de YOLO, así un roce breve no confirma una amenaza. La evidencia no confirmada decae con el tiempo (**Amnistía Selectiva**).
- 🚦 **Matriz de escalada:** **arma de fuego** > **arma blanca** > **gorra (sospechoso)**. Los estados confirmados por arma son **permanentes** para ese ID del tracker.
- 🌐 **Alerta global:** como el tracker asigna IDs nuevos tras cortes de cámara u oclusiones, un arma confirmada activa una **alerta global**; un ID nuevo visto sosteniendo un arma hereda visualmente el estado rojo. La alerta se apaga tras `RONDAS_AMNISTIA_GLOBAL` rondas sin armas en escena.

### ⚠️ Limitaciones

- Una persona cuyas muñecas queden junto al arma mientras la alerta global está activa se muestra en rojo hasta que cese el contacto.
- La detección de muñecas puede fallar con las manos ocultas; entonces el arma queda sin dueño.
- El rendimiento depende de la GPU y no se ha medido en distintos equipos.
- Los modelos de gorras y armamento **no se incluyen** (ver abajo).

### 🚀 Inicio rápido

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 Aporta tus propios archivos (están en `.gitignore`):

- `yolov8n-pose.pt` (Ultralytics lo descarga solo)
- `modelos/gorras.pt` (detector de gorras, opcional)
- `modelos/cuchillos.pt` (detector de armas de fuego y blancas, opcional)
- un video en `RUTA_VIDEO` de `config.py` (si no existe usa `test.mp4`)

```bash
python main.py
```

Pulsa `q` para salir. Si falta un modelo opcional, se desactiva con un aviso.

### 🚧 Hoja de ruta

Las futuras actualizaciones se centrarán en la **percepción multimodal y el razonamiento autónomo**:

- 👂 **Oídos (percepción de audio):** integrar procesamiento de audio para detectar anomalías sonoras como **disparos o gritos**, y cruzarlas con las detecciones visuales.
- 🧠 **Cerebro (LLM / IA):** integrar un LLM para el **análisis de contexto**, la **memoria conversacional** y la **toma de decisiones tácticas en tiempo real**.

### 📄 Licencia

MIT — ver [LICENSE](LICENSE).

---

<a id="français"></a>

## 🇫🇷 Français

Prototype de surveillance orienté edge computing pour drones à bas coût. Il lit une vidéo locale, exécute **trois modèles YOLO en parallèle** (pose, casquettes, armes) et fait évoluer un état de menace par personne grâce à des heuristiques spatiales et à l'accumulation de preuves.

### 🧠 Architecture

| Module | Rôle |
|---|---|
| 🛠️ `config.py` | Toutes les constantes : modèles, seuils, classes, couleurs, règles d'escalade |
| 👁️ `vision.py` | Charge les 3 modèles YOLO et exécute `.track()` (FP16, `persist=True`) |
| 🧾 `estado.py` | Mémoire des menaces, accumulateurs de preuves, matrice d'escalade, alerte globale |
| 🎨 `interfaz.py` | Tout le dessin OpenCV (boîtes, squelettes, code couleur, FPS) |
| 🎛️ `main.py` | Orchestrateur : capture vidéo, `ThreadPoolExecutor(3)`, association spatiale, boucle principale |

⚡ **Par image :** le modèle de pose tourne sur chaque image ; ceux des casquettes et des armes tournent toutes les `SALTO_FOTOGRAMAS` images (**saut d'images**), et leurs dernières détections sont réaffichées entre-temps.

### 🛡️ Gestion de l'occlusion et des bousculades

- 🤲 **Propriété par les poignets :** une arme n'est attribuée à une personne que si l'un de ses poignets (points clés COCO 9 et 10) se trouve à moins de `DISTANCIA_MAX_MUNECA_ARMA` (fraction de la taille de la personne) de la boîte de l'arme. Le chevauchement des boîtes lors d'une bousculade ne décide plus de la propriété. **Une arme, un seul propriétaire.**
- ➕ **Incrément de preuve fixe :** chaque tour de contact ajoute une valeur fixe (`INCREMENTO_FIJO_ARMA_*`), indépendante de la confiance de YOLO ; un simple frôlement ne confirme donc pas une menace. Les preuves non confirmées s'estompent avec le temps (**amnistie sélective**).
- 🚦 **Matrice d'escalade :** **arme à feu** > **arme blanche** > **casquette (suspect)**. Les états confirmés par arme sont **permanents** pour cet ID du tracker.
- 🌐 **Alerte globale :** le tracker attribuant de nouveaux ID après une coupure de caméra ou une occlusion, une arme confirmée active une **alerte globale** ; un nouvel ID vu tenant une arme hérite visuellement de l'état rouge. L'alerte s'éteint après `RONDAS_AMNISTIA_GLOBAL` tours sans arme dans la scène.

### ⚠️ Limites connues

- Une personne dont les poignets se trouvent près de l'arme pendant l'alerte globale s'affiche en rouge jusqu'à la fin du contact.
- La détection des poignets peut échouer si les mains sont cachées ; l'arme n'a alors pas de propriétaire.
- Les performances dépendent du GPU et n'ont pas été mesurées sur plusieurs machines.
- Les modèles casquettes et armes **ne sont pas fournis** (voir ci-dessous).

### 🚀 Démarrage rapide

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS : source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 Fournissez vos propres fichiers (ignorés par git) :

- `yolov8n-pose.pt` (téléchargé automatiquement par Ultralytics)
- `modelos/gorras.pt` (détecteur de casquettes, optionnel)
- `modelos/cuchillos.pt` (détecteur d'armes à feu et d'armes blanches, optionnel)
- une vidéo à l'emplacement `RUTA_VIDEO` de `config.py` (sinon `test.mp4`)

```bash
python main.py
```

Appuyez sur `q` pour quitter. Un modèle optionnel manquant est désactivé avec un avertissement.

### 🚧 Feuille de route

Les prochaines mises à jour se concentreront sur la **perception multimodale et le raisonnement autonome** :

- 👂 **Oreilles (perception audio) :** intégrer le traitement audio pour détecter des anomalies sonores comme des **coups de feu ou des cris**, et les croiser avec les détections visuelles.
- 🧠 **Cerveau (LLM / IA) :** intégrer un LLM pour l'**analyse du contexte**, la **mémoire conversationnelle** et la **prise de décisions tactiques en temps réel**.

### 📄 Licence

MIT — voir [LICENSE](LICENSE).

---

<a id="中文"></a>

## 🇨🇳 中文

面向低成本无人机的边缘计算监控原型。系统读取本地视频，**并行运行三个 YOLO 模型**（姿态、帽子、武器），并通过空间启发式规则和证据累积，逐人升级威胁状态。

### 🧠 架构

| 模块 | 职责 |
|---|---|
| 🛠️ `config.py` | 所有常量：模型、阈值、类别集合、颜色、升级规则 |
| 👁️ `vision.py` | 加载 3 个 YOLO 模型并执行 `.track()`（FP16，`persist=True`） |
| 🧾 `estado.py` | 威胁记忆、证据累加器、升级矩阵、全局警报 |
| 🎨 `interfaz.py` | 全部 OpenCV 绘制（边框、骨架、红绿灯配色、FPS） |
| 🎛️ `main.py` | 调度器：视频采集、`ThreadPoolExecutor(3)`、空间匹配、主循环 |

⚡ **每帧处理：** 姿态模型逐帧运行；帽子和武器模型每隔 `SALTO_FOTOGRAMAS` 帧运行一次（**跳帧**），中间帧复用上一次的检测结果。

### 🛡️ 如何处理遮挡与扭打

- 🤲 **基于手腕的归属：** 只有当某人的手腕（COCO 关键点 9 和 10）与武器框的距离小于 `DISTANCIA_MAX_MUNECA_ARMA`（相对于该人身高的比例）时，武器才归属于这个人。扭打时人物框的重叠不再决定归属。**一把武器只有一个持有者。**
- ➕ **固定证据增量：** 每一轮接触累加固定数值（`INCREMENTO_FIJO_ARMA_*`），与 YOLO 置信度无关，因此短暂擦碰不会确认威胁。未确认的证据会随时间衰减（**选择性赦免**）。
- 🚦 **升级矩阵：** **枪械** > **刀具** > **帽子（可疑）**。由武器确认的状态对该跟踪器 ID **永久有效**。
- 🌐 **全局警报：** 镜头切换或遮挡后跟踪器会分配新 ID，因此一旦确认武器就会开启**全局警报**；持有武器的新 ID 会在显示上继承红色状态。场景中连续 `RONDAS_AMNISTIA_GLOBAL` 轮没有武器时警报关闭。

### ⚠️ 已知限制

- 全局警报开启期间，手腕靠近武器的人会显示为红色，直到接触结束。
- 手部被遮挡时手腕检测可能失败，此时武器没有持有者。
- 性能取决于 GPU，尚未在多种硬件上进行基准测试。
- 帽子和武器模型**不包含在仓库中**（见下文）。

### 🚀 快速开始

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

📦 请自行准备以下文件（已被 git 忽略）：

- `yolov8n-pose.pt`（Ultralytics 会自动下载）
- `modelos/gorras.pt`（帽子检测器，可选）
- `modelos/cuchillos.pt`（枪械与刀具检测器，可选）
- `config.py` 中 `RUTA_VIDEO` 指向的视频（不存在时使用 `test.mp4`）

```bash
python main.py
```

按 `q` 退出。缺少的可选模型会被禁用并给出警告。

### 🚧 路线图

项目后续更新将聚焦于**多模态感知与自主推理**：

- 👂 **耳朵（音频感知）：** 集成音频处理，检测**枪声、尖叫**等异常声音，并与视觉检测结果交叉验证。
- 🧠 **大脑（LLM / AI）：** 集成大语言模型，用于**上下文分析**、**对话记忆**和**实时战术决策**。

### 📄 许可证

MIT — 见 [LICENSE](LICENSE)。

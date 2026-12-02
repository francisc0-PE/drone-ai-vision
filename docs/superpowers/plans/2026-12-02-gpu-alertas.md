# Demo en GPU, colores por gravedad y alertas del oído — Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Que la demo aproveche la GPU sin desperdiciar CPU, con colores que indiquen la gravedad y alertas visuales del oído que señalen al posible tirador.

**Architecture:** Sin cambios de arquitectura: `main.py` atribuye cada disparo con `MemoriaAmenazas.probable_tirador` y `interfaz.py` dibuja panel, colores y avisos. Ya hecho: 1 hilo de PyTorch con GPU (`246b772`).

**Tech Stack:** Python 3.13, torch 2.6 + CUDA 12.4, ultralytics 8.4.198, OpenCV 5.0, numpy 2.5.4.

**Spec:** `docs/superpowers/specs/2026-12-02-gpu-alertas-design.md`

## Global Constraints

- Ejecutar Python desde PowerShell: `.\venv\Scripts\python.exe ...`. Suite: `.\venv\Scripts\python.exe tests\correr_todo.py`.
- Pruebas: scripts `tests/test_*.py` con funciones `probar_*` y `assert`, llamadas en `__main__`.
- Texto dibujado con OpenCV: solo ASCII (sin tildes ni eñes).
- Colores BGR: `VERDE (80, 200, 80)`, `AMARILLO (0, 215, 255)`, `NARANJA (0, 140, 255)`, `ROJO (0, 0, 255)`, `BLANCO (255, 255, 255)`.
- Latido del aviso de disparo: 1,5 Hz; nada de destellos de pantalla completa.
- Commits en la rama `demo-cpu-oido`, con `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Video sin pista de audio: sin oído, el panel no muestra medidor y no hay avisos de disparo → Task 2, `probar_panel`.
2. Disparo sin nadie armado a la vista: cartel `TIRADOR NO IDENTIFICADO` y `id_persona` nulo → Task 3, `probar_tirador`.
3. Un cuchillo no convierte a nadie en tirador → Task 3, `probar_tirador`.
4. Tecla `d` durante el aviso: se apagan borde, cartel y tirador → Task 3 (cableado; se comprueba al medir).
5. Fotogramas más chicos que el panel o el cartel (videos de 640×360): nada falla → Task 2, `probar_panel`.

---

### Task 1: Dispositivo al arrancar

**Files:**
- Modify: `main.py` (nueva `describir_dispositivo`; línea `[INFO] Dispositivo`; aviso sin CUDA)
- Test: `tests/test_main.py`

**Interfaces:**
- Produces: `describir_dispositivo(dispositivo) -> str`: `"CPU"` o `"GPU 0 (<nombre de torch.cuda.get_device_name(0)>)"`.

- [ ] **Step 1: prueba que falla** en `tests/test_main.py`:

```python
def probar_dispositivo():
    assert main.describir_dispositivo("cpu") == "CPU"
    if torch.cuda.is_available():
        assert main.describir_dispositivo(0) == f"GPU 0 ({torch.cuda.get_device_name(0)})"
```

- [ ] **Step 2:** `.\venv\Scripts\python.exe tests\test_main.py` → Expected: `AttributeError ... describir_dispositivo`.
- [ ] **Step 3:** implementar; `main()` imprime `[INFO] Dispositivo: <describir_dispositivo>` y, si `not torch.cuda.is_available()`, un aviso de varias líneas en stderr: sin GPU CUDA la IA corre en CPU, mucho más lenta; instalar PyTorch con CUDA (ver `requirements.txt`).
- [ ] **Step 4:** `.\venv\Scripts\python.exe tests\test_main.py` → Expected: `Pruebas de main OK`.
- [ ] **Step 5:** commit `feat: mostrar la GPU al arrancar y avisar si no hay CUDA`.

### Task 2: Colores por gravedad, textos ASCII y panel técnico

**Files:**
- Modify: `config.py` (paleta y colores semánticos; `TEXTO_ALERTA_ARMA` sin tilde; `OSCURECER_PANEL = 0.45`; se quitan `COLOR_HUESO` y `COLOR_KEYPOINT`)
- Modify: `interfaz.py` (`_color_persona`; etiquetas de alerta con fondo; `dibujar_panel` reemplaza a `dibujar_fps` y al texto `Oido:` de `dibujar_oido`)
- Modify: `main.py` (llama a `dibujar_panel` con `"GPU"`/`"CPU"` y `escucha.nivel`)
- Test: `tests/test_interfaz.py` (nuevo)

**Interfaces:**
- Produces: `config.VERDE, AMARILLO, NARANJA, ROJO, BLANCO`; `interfaz.dibujar_panel(frame, fps_video, fps_ia, dispositivo: str, nivel=None) -> frame`. `nivel=None` = sin oído: solo la línea de FPS.

- [ ] **Step 1: pruebas que fallan** en `tests/test_interfaz.py` (con un `resultado_falso(cajas)` que imita `boxes[i].xyxy/cls/conf` y `keypoints=None`, y `hay_color(zona, color)`):

```python
def probar_textos_ascii():
    textos = {k: v for k, v in vars(cfg).items() if k.startswith("TEXTO_")}
    assert textos and all(v.isascii() for v in textos.values()), textos

def probar_colores_por_gravedad():   # 1 normal, 2 arma de fuego confirmada, 3 manos alzadas
    ...dibujar_personas(frame, resultado_falso([caja1, caja2, caja3]), {0: "person"}, [1, 2, 3], [False, False, True], memoria)
    assert hay_color(borde_izquierdo(caja1), cfg.VERDE)
    assert hay_color(borde_izquierdo(caja2), cfg.ROJO)
    assert hay_color(borde_izquierdo(caja3), cfg.AMARILLO)

def probar_panel():
    frame = np.full((720, 1280, 3), 200, np.uint8)
    interfaz.dibujar_panel(frame, 30.0, 29.0, "GPU", nivel=0.1)
    assert frame[:60, :300].mean() < 200 and not hay_color(frame[:80, :500], cfg.ROJO)
    interfaz.dibujar_panel(frame, 30.0, 29.0, "GPU", nivel=0.9)
    assert hay_color(frame[:80, :500], cfg.ROJO) and (frame[200:] == 200).all()
    interfaz.dibujar_panel(np.zeros((40, 64, 3), np.uint8), 30.0, 29.0, "CPU", nivel=None)  # no falla
```

- [ ] **Step 2:** `.\venv\Scripts\python.exe tests\test_interfaz.py` → Expected: falla (`AssertionError` por la tilde o `AttributeError: VERDE`).
- [ ] **Step 3:** implementar según el spec (una persona = un color; precaución en amarillo también para las cajas de objetos).
- [ ] **Step 4:** `.\venv\Scripts\python.exe tests\test_interfaz.py` → Expected: `Pruebas de interfaz OK`; suite completa verde.
- [ ] **Step 5:** commit `feat: colores por gravedad y panel tecnico con medidor del oido`.

### Task 3: Posible tirador y alertas de disparo

**Files:**
- Modify: `estado.py` (`probable_tirador`)
- Modify: `config.py` (`TEXTO_TIRADOR = "POSIBLE TIRADOR - REVISION HUMANA"`, `TEXTO_SIN_TIRADOR = "TIRADOR NO IDENTIFICADO"`, `FRECUENCIA_LATIDO = 1.5`)
- Modify: `interfaz.py` (`latido`, `dibujar_disparo` reemplaza a `dibujar_oido`; `tirador`/`latido` en `dibujar_personas` y `tirador` en `dibujar_esqueletos`)
- Modify: `main.py` (atribuye con cada evento de disparo, dibuja, registra el ID)
- Test: `tests/test_alertas.py`, `tests/test_interfaz.py`

**Interfaces:**
- Produces: `MemoriaAmenazas.probable_tirador(ids) -> int | None`; `interfaz.latido(instante: float) -> float` = `0.5 + 0.5·sin(2π·FRECUENCIA_LATIDO·instante)`; `interfaz.dibujar_disparo(frame, aviso, tirador, latido=0.0) -> frame` (no dibuja nada si `aviso is None`); `dibujar_personas(..., memoria, tirador=None, latido=0.0)`; `dibujar_esqueletos(..., memoria, tirador=None)`.

- [ ] **Step 1: pruebas que fallan.** En `tests/test_alertas.py`:

```python
def probar_tirador():
    memoria, fuego = MemoriaAmenazas(), cfg.ESTADO_ARMA_FUEGO
    memoria.avanzar_ronda()
    memoria.registrar_arma(1, cfg.ESTADO_ARMA_BLANCA)
    assert memoria.probable_tirador([1, 2]) is None          # Un cuchillo no dispara
    memoria.registrar_arma(2, fuego)
    assert memoria.probable_tirador([1, 2]) == 2             # La sostiene ahora
    assert memoria.probable_tirador([1, None]) is None       # Quien la sostiene no está a la vista
    for _ in range(3):
        memoria.avanzar_ronda()                              # La suelta: le queda la evidencia
    memoria.registrar_arma(3, fuego)
    assert memoria.probable_tirador([2, 3]) == 3             # Sostenerla pesa más que la evidencia
    assert memoria.probable_tirador([2]) == 2                # Solo con evidencia también cuenta
    for _ in range(6):
        memoria.avanzar_ronda()
        memoria.registrar_arma(4, fuego)
    memoria.registrar_arma(3, fuego)
    assert memoria.estado_de(4) == fuego and memoria.probable_tirador([3, 4]) == 4  # Confirmada gana
```

En `tests/test_interfaz.py`:

```python
def probar_alerta_de_disparo():
    frame = np.zeros((720, 1280, 3), np.uint8)
    interfaz.dibujar_disparo(frame, None, None)
    assert not frame.any()
    interfaz.dibujar_disparo(frame, 0.87, None, latido=1.0)
    assert hay_color(frame[:, :3], cfg.ROJO) and hay_color(frame[-3:], cfg.ROJO)
    frame = np.zeros((720, 1280, 3), np.uint8)
    interfaz.dibujar_personas(frame, resultado_falso([caja]), {0: "person"}, [5], [False], MemoriaAmenazas(), tirador=5, latido=1.0)
    assert hay_color(borde_izquierdo(caja), cfg.ROJO)  # Sin estado confirmado, pero es el posible tirador
    assert {round(interfaz.latido(t), 6) for t in (0, 1 / (4 * cfg.FRECUENCIA_LATIDO))} == {0.5, 1.0}
```

- [ ] **Step 2:** correr ambos archivos → Expected: `AttributeError` (`probable_tirador`, `dibujar_disparo`).
- [ ] **Step 3:** implementar. En `main.py`: `tirador = None` antes del bucle; por vuelta, `disparos = escucha.sacar_eventos()`, después `aviso = escucha.aviso()`; con disparos, `tirador = memoria.probable_tirador(ids)` (bajo el candado, con los `ids` del último resultado o `[]`); sin disparos y con `aviso is None`, `tirador = None`. Se dibuja con `tirador` y `interfaz.latido(time.monotonic())`; cada disparo se registra con `id_persona=tirador` e imprime `posible tirador ID n` o `tirador no identificado`.
- [ ] **Step 4:** ambos archivos OK; suite verde.
- [ ] **Step 5:** commit `feat: alertas visuales del oido y posible tirador`.

### Task 4: README y guía

**Files:**
- Modify: `README.md` (EN/ES/FR/ZH), `docs/GUIA.md`

- [ ] **Step 1:** GPU primero: comando de la demo sin `--device cpu`; medido en RTX 3060 (video 30 FPS estables, IA ~29 FPS, ~1,4 núcleos de CPU, ~350 MB de VRAM; en CPU, IA 12–20 FPS); consejos para la laptop (cargador conectado, modo de máximo rendimiento de Windows, PyTorch con CUDA). Código de colores. Alertas del oído (medidor, borde, cartel, posible tirador, registro con ID). Hoja de ruta: cruce audio-visión ✅ primera versión.
- [ ] **Step 2:** verificación: `Select-String -Path README.md -Pattern "device cpu"` solo en la línea del modo CPU de respaldo; la suite sigue verde.
- [ ] **Step 3:** commit `docs: demo en GPU, codigo de colores y alertas del oido`.

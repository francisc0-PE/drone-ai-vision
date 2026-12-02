# Demo CPU a 30 FPS estables + oído de disparos — Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Que la demo corra solo con CPU a 720p y 30 FPS estables, con la IA en paralelo, y que el dron "oiga" disparos con YAMNet especializado.

**Architecture:** El hilo principal muestra el video al ritmo del reloj (archivo) o de la cámara, reducido a 720p, y dibuja los últimos resultados. Un hilo (`MotorIA`) corre postura + armas sobre el fotograma más reciente. Otro hilo (`Oido`) analiza cada 0,25 s los últimos 0,975 s de audio (banda sonora o micrófono) con YAMNet portado a PyTorch.

**Tech Stack:** Python 3.13, torch 2.6 (CPU), ultralytics 8.4.198, OpenCV 5.0, numpy 2.5.4, sounddevice 0.5.6, pyfive 0.4.0, ffmpeg (programa en el PATH).

**Spec:** `docs/superpowers/specs/2026-12-02-demo-cpu-oido-design.md`

## Global Constraints

- Smart App Control está activo en este equipo: bloquea DLL nuevas (`h5py` y `numcodecs` ya fallaron). Solo se añaden paquetes en Python puro o ya permitidos: `sounddevice==0.5.6`, `pyfive==0.4.0` (no `>=0.5`: depende de numcodecs).
- Ejecutar Python desde PowerShell: `.\venv\Scripts\python.exe ...` (lanzado desde Git Bash, Smart App Control bloquea DLL de torch).
- Sin TensorFlow.
- Sin commits: el árbol tiene trabajo del usuario sin commitear. Cada "punto de control" es correr la suite; se commitea solo si el usuario lo pide.
- Código y comentarios en español, como el resto del proyecto. El texto dibujado con OpenCV va sin tildes (las fuentes Hershey no las dibujan).
- Pruebas: scripts `tests/test_*.py` con funciones `probar_*` y `assert`, llamadas desde `if __name__ == "__main__":` (sin pytest). Suite: `.\venv\Scripts\python.exe tests\correr_todo.py`.
- Valores del spec: 720p máximo (1280×720, o 720×1280 en vertical); `FPS_MAXIMOS = 30`; `SALTO_FOTOGRAMAS = 2`; ventana de audio 15 600 muestras a 16 kHz (0,975 s); escucha cada 0,25 s; `UMBRAL_DISPARO = 0.30`; 3 s entre eventos; clases 421 *Gunshot, gunfire*, 422 *Machine gun*, 423 *Fusillade*, 424 *Artillery fire*.
- Pesos: `https://storage.googleapis.com/audioset/yamnet.h5`, SHA-256 `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`, en `modelos/yamnet.h5` (ya descargado).
- Registro: evento `"disparo"`, `id_persona` `None`, `estado` `"DISPARO"`.

## Review Focus

1. Video sin pista de audio (`SWAT.mp4`, `asalto.mp4`): la demo corre igual, avisa y el oído queda apagado → Tarea 5, `probar_extraer_audio`.
2. Equipo sin micrófono o sin altavoces (PortAudio falla o sounddevice no carga): avisa y sigue → Tarea 5, `probar_sin_dispositivos`.
3. Sin internet y sin `modelos/yamnet.h5`: el oído se apaga con un aviso y el video sigue → Tarea 5, `probar_sin_pesos`.
4. Videos a 25 o 29,97 FPS: velocidad real, sin repetir ni saltar fotogramas de más → Tarea 1, `probar_fps_distintos`.
5. Pulsar `d` con un aviso de disparo activo: se apaga, y un disparo nuevo vuelve a avisar sin esperar los 3 s → Tarea 5, `probar_decision`.

---

### Task 1: Lector a tiempo real y reducción a 720p

**Files:**
- Modify: `captura.py` (añadir `import time`, `import numpy as np` solo si hace falta, `reducir`, `LectorTiempoReal`)
- Test: `tests/test_captura.py`

**Interfaces:**
- Produces:
  - `reducir(frame: np.ndarray, ancho: int = 1280, alto: int = 720) -> np.ndarray`: escala = `min(1, ancho / lado_largo, alto / lado_corto)`; si es 1 devuelve **el mismo objeto**; si no, `cv2.resize(..., interpolation=cv2.INTER_AREA)` con tamaños redondeados.
  - `class LectorTiempoReal(captura, fps_maximos: float = 30, reloj=time.perf_counter, dormir=time.sleep)`:
    - `fps: float`: ritmo de muestra, `min(fps del archivo, fps_maximos)`; si `CAP_PROP_FPS` da 0, se usa 30.
    - `indice: int`: índice del último fotograma devuelto (−1 al principio).
    - `iniciar(desfase: float = 0.0) -> None`: `t0 = reloj() + desfase`. `read()` lo llama solo si nadie lo hizo.
    - `segundos() -> float`: `reloj() − t0` (negativo durante el desfase).
    - `read() -> tuple[bool, ndarray | None]` y `release() -> None` (libera la captura).

- [ ] **Paso 1: Escribir las pruebas que fallan** en `tests/test_captura.py` (y llamarlas en `__main__`):

```python
class ArchivoFalso:                      # imita cv2.VideoCapture: fotogramas = enteros 0..n-1
    def __init__(self, n, fps): self.n, self.fps, self.pos, self.liberado = n, fps, 0, False
    def get(self, _prop): return self.fps
    def read(self):
        if self.pos >= self.n: return False, None
        self.pos += 1
        return True, self.pos - 1
    def release(self): self.liberado = True

class RelojFalso:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def dormir(self, s): self.t += s

def lector(n, fps, reloj): return LectorTiempoReal(ArchivoFalso(n, fps), 30, reloj, reloj.dormir)

def probar_tiempo_real():
    reloj = RelojFalso(); l = lector(300, 30, reloj)
    assert [l.read()[1] for _ in range(5)] == [0, 1, 2, 3, 4] and abs(reloj.t - 4 / 30) < 1e-9
    reloj.t += 0.5                                   # el bucle se atrasó medio segundo
    assert l.read() == (True, 19) and l.indice == 19  # salta, nunca cámara lenta
    assert l.read()[1] == 20

def probar_fps_distintos():
    for fps, esperado, ritmo in ((60, [0, 2, 4], 30), (25, [0, 1, 2], 25), (29.97, [0, 1, 2], 29.97), (0, [0, 1, 2], 30)):
        reloj = RelojFalso(); l = lector(100, fps, reloj)
        assert [l.read()[1] for _ in range(3)] == esperado and l.fps == ritmo

def probar_fin_y_desfase():
    reloj = RelojFalso(); archivo = ArchivoFalso(2, 30)
    l = LectorTiempoReal(archivo, 30, reloj, reloj.dormir); l.iniciar(desfase=0.1)
    assert l.read() == (True, 0) and abs(reloj.t - 0.1) < 1e-9
    assert l.read() == (True, 1) and l.read() == (False, None)
    l.release(); assert archivo.liberado

def probar_reducir():
    for alto, ancho, esperado in ((1080, 1920, (720, 1280)), (2160, 3840, (720, 1280)),
                                  (1080, 1440, (720, 960)), (1920, 1080, (1280, 720))):
        assert reducir(np.zeros((alto, ancho, 3), np.uint8)).shape[:2] == esperado
    for forma in ((720, 1280, 3), (1280, 720, 3), (1024, 576, 3)):
        f = np.zeros(forma, np.uint8); assert reducir(f) is f
```

- [ ] **Paso 2: Comprobar que fallan.** Run: `.\venv\Scripts\python.exe tests\test_captura.py` → Expected: `ImportError` (no existe `LectorTiempoReal`).

- [ ] **Paso 3: Implementar `reducir` y `LectorTiempoReal` en `captura.py`.** Algoritmo de `read()` (lo que las pruebas fijan):

```python
siguiente = self._tick / self.fps                 # tiempo de video del próximo tick
espera = siguiente - self.segundos()
if espera > 0: self._dormir(espera)
t = max(self.segundos(), siguiente)               # si vamos tarde, manda el reloj
objetivo = int(t * self._fps_fuente + 1e-6)
while self.indice < objetivo:                     # lee y descarta los atrasados
    ok, frame = self._captura.read()
    if not ok: return False, None
    self.indice += 1; self._frame = frame
self._tick = int(t * self.fps + 1e-6) + 1
return True, self._frame
```

- [ ] **Paso 4: Comprobar que pasan.** Run: `.\venv\Scripts\python.exe tests\test_captura.py` → Expected: `Pruebas de captura OK`.

- [ ] **Paso 5: Punto de control.** Run: `.\venv\Scripts\python.exe tests\correr_todo.py` → Expected: `Todas las pruebas pasan.`

---

### Task 2: Motor de IA en paralelo y medidor de FPS

**Files:**
- Create: `motor.py`
- Test: `tests/test_motor.py`

**Interfaces:**
- Produces:
  - `class MotorIA(procesar: Callable[[Any], Any])`: arranca un hilo daemon en `__init__` (como `LectorReciente`).
    - `enviar(dato) -> None`: deja `dato` como pendiente y sustituye al anterior sin procesar.
    - `resultado() -> tuple[Any | None, float]`: último resultado y FPS de la IA. Si `procesar` lanzó una excepción, lanza `RuntimeError("El hilo de IA falló")` con `__cause__` = la excepción original.
    - `cerrar() -> None`: detiene el hilo y lo espera con `join(timeout=2.0)`.
  - `class MedidorFPS(ventana: float = 1.0, reloj=time.perf_counter)`: `marcar() -> None`; propiedad `fps -> float` = (marcas − 1) / (última − primera) dentro de la ventana; 0.0 con menos de 2 marcas.

- [ ] **Paso 1: Escribir las pruebas que fallan** en `tests/test_motor.py`:

```python
def esperar(condicion, segundos=3.0):
    limite = time.monotonic() + segundos
    while not condicion():
        assert time.monotonic() < limite, "tiempo agotado"
        time.sleep(0.005)

def probar_ultimo_dato():
    vistos = []
    def procesar(x): time.sleep(0.05); vistos.append(x); return x * 10
    motor = MotorIA(procesar)
    try:
        for i in range(10): motor.enviar(i); time.sleep(0.01)
        esperar(lambda: motor.resultado()[0] == 90)
        assert vistos[-1] == 9 and len(vistos) < 10 and vistos == sorted(vistos)
    finally:
        motor.cerrar()
    assert not motor._hilo.is_alive()

def probar_error():
    def procesar(_): raise ValueError("fallo")
    motor = MotorIA(procesar); motor.enviar(1)
    def fallo():
        try: motor.resultado(); return False
        except RuntimeError as error: return isinstance(error.__cause__, ValueError)
    esperar(fallo); motor.cerrar()

def probar_medidor():
    reloj = [0.0]; medidor = MedidorFPS(reloj=lambda: reloj[0])
    assert medidor.fps == 0.0
    for k in range(31): reloj[0] = k / 30; medidor.marcar()
    assert abs(medidor.fps - 30.0) < 1e-6
```

- [ ] **Paso 2: Comprobar que fallan.** Run: `.\venv\Scripts\python.exe tests\test_motor.py` → Expected: `ModuleNotFoundError: motor`.

- [ ] **Paso 3: Implementar `motor.py`.** Un `threading.Condition` protege el pendiente; el hilo espera un dato nuevo, lo procesa fuera del candado, publica `(resultado, fps)` y marca un `MedidorFPS` propio. Las excepciones de `procesar` se guardan y terminan el hilo.

- [ ] **Paso 4: Comprobar que pasan.** Run: `.\venv\Scripts\python.exe tests\test_motor.py` → Expected: `Pruebas del motor OK`.

- [ ] **Paso 5: Punto de control.** Run: `.\venv\Scripts\python.exe tests\correr_todo.py` → Expected: `Todas las pruebas pasan.`

---

### Task 3: Video a ritmo fijo con la IA en paralelo (`main.py`)

**Files:**
- Modify: `main.py` (bucle principal, nueva `crear_analizador`)
- Modify: `vision.py` (nueva `calentar`)
- Modify: `interfaz.py` (`dibujar_fps` con dos cifras)
- Modify: `config.py` (`RESOLUCION_MAXIMA = (1280, 720)`, `HILOS_IA = 4`; comentario de `FPS_MAXIMOS`: "tope de FPS del video mostrado")

**Interfaces:**
- Consumes: `LectorTiempoReal`, `reducir` (Tarea 1); `MotorIA`, `MedidorFPS` (Tarea 2).
- Produces:
  - `main.crear_analizador(modelo_postura, modelo_armamento, memoria, candado, dispositivo) -> Callable[[ndarray], tuple]`: devuelve `(resultado_pose, ids, posturas, armamento)`. Postura en cada llamada. Cada `SALTO_FOTOGRAMAS` llamadas, `vision.detectar_armamento(...)` corre **fuera** del candado (es lo lento); después, dentro de `with candado`: `memoria.avanzar_ronda()` y, si hay modelo de armas, `procesar_armamento(...)`. Entre medias devuelve el último `armamento`.
  - `vision.calentar(modelo_postura, modelo_armamento, dispositivo) -> None`: `detectar_postura` sobre un fotograma negro de 720×1280 y `modelo_armamento.predict` sobre uno negro de 480×480, con `imgsz=cfg.TAMANO_IMAGEN_AUX`, `quantize=_precision(dispositivo)` y `verbose=False`.
  - `interfaz.dibujar_fps(frame, fps_video: float, fps_ia: float)`: dibuja `"Video 30 FPS | IA 14 FPS"` (`:.0f`) donde estaba el FPS.

- [ ] **Paso 1: Reescribir `main()`** en este orden:
  1. Con `args.device == "cpu"`: `torch.set_num_threads(cfg.HILOS_IA)`.
  2. Captura: en vivo, `LectorReciente` como ahora; archivo, `LectorTiempoReal(abrir_video(fuente), cfg.FPS_MAXIMOS)`.
  3. `memoria = MemoriaAmenazas()`, `candado = threading.Lock()`, `analizar = crear_analizador(...)`, `vision.calentar(...)` y `motor = MotorIA(analizar)`.
  4. En cada vuelta: `read()` → `frame = reducir(frame, *cfg.RESOLUCION_MAXIMA)` → `motor.enviar(frame.copy())`. La copia va **antes** de dibujar, porque el dibujo modifica la imagen.
  5. `resultado, fps_ia = motor.resultado()`. Si no es `None`, dentro de `with candado`: `dibujar_armamento`, `dibujar_personas`, `dibujar_esqueletos` y `eventos = memoria.sacar_eventos()`. Fuera del candado se registran los eventos como ahora, con `numero = frame_count if en_vivo else captura.indice`.
  6. `medidor.marcar()` y `interfaz.dibujar_fps(frame, medidor.fps, fps_ia)`. El latido sin ventana imprime `"[INFO] video {fps:.1f} fps (min {minimo:.1f}), IA {fps_ia:.1f} fps, fotograma {n}"`, donde `minimo` es el menor `medidor.fps` desde el latido anterior.
  7. Tecla `d`: `with candado: memoria.descartar()`.
  8. En `finally`: `motor.cerrar()` antes de `captura.release()`.
  9. El limitador de FPS actual se queda tal cual.

- [ ] **Paso 2: Comprobar en CPU sin ventana.** Run: `.\venv\Scripts\python.exe main.py --video videos\armas\robo.mp4 --sin-ventana --device cpu`, dejarlo unos 40 s y cortar con Ctrl+C → Expected: latidos con `video` ≥ 29 de media, `min` ≥ 25 e `IA` > 5. Anotar las cifras para la Tarea 7.

- [ ] **Paso 3: Comprobar con ventana.** Run: `.\venv\Scripts\python.exe main.py --video videos\armas\robo.mp4 --device cpu` → Expected: video fluido a velocidad real, cajas y esqueletos encima, `Video ~30 FPS | IA n FPS`; `q` sale y `d` descarta.

- [ ] **Paso 4: Regresión GPU.** Run: `.\venv\Scripts\python.exe main.py --video videos\armas\robo.mp4 --sin-ventana --device 0` unos 15 s → Expected: sin errores, `IA` mayor que en CPU.

- [ ] **Paso 5: Punto de control.** Run: `.\venv\Scripts\python.exe tests\correr_todo.py` → Expected: `Todas las pruebas pasan.`

---

### Task 4: YAMNet en PyTorch con los pesos oficiales

**Files:**
- Create: `yamnet.py` (no importa `config`: es el modelo, sin lógica del proyecto)
- Test: `tests/test_yamnet.py`
- Modify: `requirements.txt` (`pyfive==0.4.0` con el comentario sobre Smart App Control), `.gitignore` (`*.h5` en "Pesos de modelos")

**Interfaces:**
- Produces:
  - Constantes `FRECUENCIA = 16000`, `MUESTRAS_VENTANA = 15600`, `URL` y `SHA256` (los de Global Constraints).
  - `espectrograma(onda: np.ndarray) -> np.ndarray`: parches `(n, 96, 64)` en float32. Requiere `len(onda) >= 15600`.
  - `class YAMNet(pesos: dict[str, np.ndarray], clases: Sequence[int] | None = None)`. Su `__call__(onda: np.ndarray) -> np.ndarray` devuelve probabilidades `(n_parches, len(clases) o 521)` y corre en `torch.inference_mode()`.
  - `cargar(ruta: str | Path, clases: Sequence[int] | None = None) -> YAMNet`:
    - Si falta el archivo, lo descarga de `URL` a `ruta.with_suffix(".descarga")` y luego hace `replace`. `URL` se lee del módulo en cada llamada, no como valor por defecto, para que la prueba pueda sustituirla.
    - Comprueba **siempre** el SHA-256. Si no coincide, lanza `RuntimeError("SHA-256 ...")`, y si la descarga era nueva la borra.
    - Lee con pyfive y construye el modelo.

**Algoritmo (no lo fijan las firmas):**

```python
def _matriz_mel():                                   # = tf.signal.linear_to_mel_weight_matrix(64, 257, 16000, 125, 7500)
    mel = lambda hz: 1127.0 * np.log1p(hz / 700.0)
    bins = mel(np.linspace(0.0, 8000.0, 257))[1:, None]          # TF descarta el bin DC
    bordes = np.linspace(mel(125.0), mel(7500.0), 66)
    inf, centro, sup = bordes[:-2], bordes[1:-1], bordes[2:]
    pesos = np.maximum(0.0, np.minimum((bins - inf) / (centro - inf), (sup - bins) / (sup - centro)))
    return np.vstack([np.zeros((1, 64)), pesos])                  # (257, 64)

def espectrograma(onda):                             # STFT 400/160, FFT 512, Hann periódica, log(mel + 0.001)
    n = 1 + (len(onda) - 400) // 160
    tramas = onda[np.arange(400) + 160 * np.arange(n)[:, None]] * np.hanning(401)[:-1]
    log_mel = np.log(np.abs(np.fft.rfft(tramas, 512)) @ _MEL + 0.001)
    m = 1 + (n - 96) // 48
    return np.stack([log_mel[48 * i:48 * i + 96] for i in range(m)]).astype(np.float32)
```

- Red (entrada `(n, 1, 96, 64)`). Capas: `layer1` es una conv 3×3 con stride 2 y 32 filtros. De `layer2` a `layer14` son separables con estos (stride, filtros): (1,64) (2,128) (1,128) (2,256) (1,256) (2,512), cinco veces (1,512), (2,1024) y (1,1024). Separable = depthwise 3×3 → BN → ReLU → pointwise 1×1 → BN → ReLU. Al final: media en (H, W) → `logits` (1024→521) → sigmoide.
- Pesos con pyfive: diccionario con la ruta HDF5 completa, sin la barra inicial. Para un grupo `g` las claves son `f"{g}/{g}/<nombre>:0"`. Grupos: `layerN/conv`, `layerN/depthwise_conv`, `layerN/pointwise_conv`, cada uno con su `.../bn` (`beta`, `moving_mean`, `moving_variance`), y `logits` (`kernel` 1024×521, `bias` 521). Son 110 tensores.
- Transposiciones: kernel de conv y pointwise `(kh, kw, in, out)` → `.transpose(3, 2, 0, 1)`; depthwise `(kh, kw, C, 1)` → `.transpose(2, 3, 0, 1)` con `groups=C`; `logits` → `.T`.
- BatchNorm (eps 1e-4, sin gamma) plegado en la conv: `s = 1 / sqrt(var + 1e-4)`, `w *= s` por canal de salida y `b = beta − mean·s`.
- Padding "same" de TF, solo en las 3×3. Por cada dimensión `n` con stride `s`: `total = max((ceil(n/s) − 1)·s + 3 − n, 0)`, `antes = total // 2`, `después = total − antes`. Se aplica con `F.pad(x, (izq, der, arriba, abajo))`.
- Especialización: `logits` usa solo las columnas de `clases`.

- [ ] **Paso 1: Escribir las pruebas que fallan** en `tests/test_yamnet.py` (las que usan los pesos se saltan con un aviso si no existe `modelos/yamnet.h5`):

```python
RUTA = RAIZ / "modelos" / "yamnet.h5"

def probar_espectrograma():
    p = yamnet.espectrograma(np.zeros(15600, np.float32))
    assert p.shape == (1, 96, 64) and np.allclose(p, np.log(0.001))
    assert yamnet.espectrograma(np.zeros(48000, np.float32)).shape == (5, 96, 64)

def probar_sha_incorrecto():                       # en un TemporaryDirectory (con el parche de os.mkdir de test_alertas)
    falso = Path(temporal) / "yamnet.h5"; falso.write_bytes(b"no es yamnet")
    try: yamnet.cargar(falso)
    except RuntimeError as error: assert "SHA-256" in str(error)
    else: raise AssertionError("aceptó pesos alterados")

def probar_clases_conocidas():                     # mismas comprobaciones que yamnet_test.py de Google
    modelo = yamnet.cargar(RUTA)
    t = np.arange(48000) / 16000
    casos = ((np.zeros(48000), 494),                                                   # Silence
             (np.random.default_rng(51773).uniform(-1, 1, 48000), 514),                # White noise
             (np.sin(2 * np.pi * 440 * t), 495))                                       # Sine wave
    for onda, clase in casos:
        assert clase in np.argsort(modelo(onda.astype(np.float32)).mean(axis=0))[-10:]

def probar_especializado():
    onda = np.random.default_rng(1).uniform(-1, 1, 32000).astype(np.float32)
    completo, disparos = yamnet.cargar(RUTA), yamnet.cargar(RUTA, [421, 422, 423, 424])
    assert np.allclose(disparos(onda), completo(onda)[:, [421, 422, 423, 424]], atol=1e-6)
```

- [ ] **Paso 2: Comprobar que fallan.** Run: `.\venv\Scripts\python.exe tests\test_yamnet.py` → Expected: `ModuleNotFoundError: yamnet`.

- [ ] **Paso 3: Implementar `yamnet.py`** con el algoritmo de arriba (`urllib.request` + `hashlib` para la descarga y su comprobación).

- [ ] **Paso 4: Comprobar que pasan.** Run: `.\venv\Scripts\python.exe tests\test_yamnet.py` → Expected: `Pruebas de YAMNet OK`. Si `probar_clases_conocidas` falla, revisar primero el padding y las transposiciones.

- [ ] **Paso 5: Punto de control.** Run: `.\venv\Scripts\python.exe tests\correr_todo.py` → Expected: `Todas las pruebas pasan.`

---

### Task 5: Oído: audio del video, micrófono, reproducción y decisión

**Files:**
- Create: `oido.py`
- Test: `tests/test_oido.py`
- Modify: `config.py`: `MODELO_OIDO = "modelos/yamnet.h5"`, `CLASES_DISPARO = {421: "Gunshot, gunfire", 422: "Machine gun", 423: "Fusillade", 424: "Artillery fire"}`, `UMBRAL_DISPARO = 0.30`, `SEGUNDOS_ENTRE_ESCUCHAS = 0.25`, `SEGUNDOS_AVISO_DISPARO = 3.0`.
- Modify: `requirements.txt` (`sounddevice==0.5.6`)

**Interfaces:**
- Consumes: `yamnet.cargar`, `yamnet.FRECUENCIA`, `yamnet.MUESTRAS_VENTANA`, `yamnet.URL` (Tarea 4).
- Produces (en `oido.py`, con `sounddevice` importado dentro de `try/except (ImportError, OSError)`; si no carga, `sd = None`):
  - `cargar_modelo(ruta=cfg.MODELO_OIDO) -> yamnet.YAMNet | None`: usa `clases=list(cfg.CLASES_DISPARO)`. Con `OSError` o `RuntimeError` (las de red son `OSError`) imprime `[AVISO]` y devuelve `None`.
  - `extraer_audio(ruta, frecuencia: int, canales: int) -> np.ndarray | None`:
    - Llama a ffmpeg sin shell: `["ffmpeg", "-v", "error", "-nostdin", "-i", str(Path(ruta).resolve()), "-vn", "-ac", canales, "-ar", frecuencia, "-f", "f32le", "-"]`. La ruta absoluta evita que un nombre que empiece por "-" se lea como opción.
    - Devuelve float32 con forma `(n,)` si hay 1 canal y `(n, canales)` si hay más.
    - Sin ffmpeg, sin pista de audio o con salida vacía: imprime `[AVISO]` y devuelve `None`.
  - `ventana_en(onda: np.ndarray, segundos: float) -> np.ndarray`: las `MUESTRAS_VENTANA` muestras que terminan en `segundos`. El final se limita a `[0, len(onda)]` y se rellena con ceros al principio.
  - `abrir_microfono() -> Microfono | None`: `Microfono` usa `sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=...)` con un búfer circular de 15 600 muestras bajo candado; tiene `ventana() -> np.ndarray` y `cerrar()`. Si falla, imprime `[AVISO]` y devuelve `None`.
  - `abrir_reproductor(audio: np.ndarray, frecuencia: int) -> Reproductor | None`:
    - `Reproductor` usa `sd.OutputStream(samplerate=frecuencia, channels=audio.shape[1], dtype="float32", latency="low", callback=...)`, que copia trozos seguidos y rellena con ceros al acabar.
    - `iniciar() -> float` arranca y devuelve `stream.latency` en segundos; `cerrar()` detiene.
    - Si algo falla, imprime `[AVISO]` y devuelve `None`.
  - `class Oido(modelo, ventana: Callable[[], np.ndarray], reloj=time.monotonic)`:
    - `nivel: float | None`: última puntuación, el máximo de las clases de disparo.
    - `escuchar_una_vez() -> None`: puntúa la ventana. Hay evento si `p >= UMBRAL_DISPARO` y no hubo otro en los últimos `SEGUNDOS_AVISO_DISPARO`.
    - `aviso() -> float | None`: la puntuación del último evento mientras dure el aviso.
    - `sacar_eventos() -> list[float]`.
    - `apagar_aviso()`: olvida el último evento, así que el siguiente disparo avisa enseguida.
    - `iniciar()`: hilo con `while not parar.wait(SEGUNDOS_ENTRE_ESCUCHAS): escuchar_una_vez()`. Si hay una excepción, imprime `[AVISO] El oido se detuvo: ...` y termina.
    - `cerrar()`.

- [ ] **Paso 1: Escribir las pruebas que fallan** en `tests/test_oido.py`:

```python
def probar_ventana():
    onda = np.arange(48000, dtype=np.float32)
    assert np.all(oido.ventana_en(onda, 0.0) == 0) and oido.ventana_en(onda, 0.0).shape == (15600,)
    v = oido.ventana_en(onda, 0.5); assert np.all(v[:7600] == 0) and np.all(v[7600:] == onda[:8000])
    assert np.all(oido.ventana_en(onda, 2.0) == onda[16400:32000])
    assert np.all(oido.ventana_en(onda, 9.0) == onda[-15600:]) and oido.ventana_en(onda, -0.1).shape == (15600,)

def probar_decision():
    puntos = iter([0.1, 0.5, 0.6, 0.2, 0.9, 0.95])
    instantes = iter([0.0, 1.0, 2.0, 3.5, 4.5, 4.6])
    ahora = [0.0]
    def reloj(): return ahora[0]
    o = oido.Oido(lambda _: np.array([[next(puntos), 0.0]]), lambda: np.zeros(15600), reloj)
    def paso(): ahora[0] = next(instantes); o.escuchar_una_vez()
    paso(); assert o.nivel == 0.1 and o.aviso() is None
    paso(); assert o.aviso() == 0.5                 # evento
    paso(); paso(); assert o.aviso() == 0.5         # 0.6 no es evento: está dentro de los 3 s
    paso(); assert o.sacar_eventos() == [0.5, 0.9] and o.sacar_eventos() == []
    o.apagar_aviso(); assert o.aviso() is None
    paso(); assert o.sacar_eventos() == [0.95]      # tras 'd', un disparo nuevo avisa enseguida

def probar_extraer_audio():                         # se salta si shutil.which("ffmpeg") es None
    # fixtures con ffmpeg en un TemporaryDirectory: tono.wav (seno 440 Hz, 1 s) y mudo.mp4 (negro, sin audio)
    # ffmpeg -v error -f lavfi -i sine=frequency=440:duration=1 tono.wav
    # ffmpeg -v error -f lavfi -i color=c=black:s=64x64:d=1 -an mudo.mp4
    onda = oido.extraer_audio(tono, 16000, 1)
    assert onda.dtype == np.float32 and onda.ndim == 1 and abs(len(onda) - 16000) < 200
    assert oido.extraer_audio(tono, 48000, 2).shape[1] == 2
    assert oido.extraer_audio(mudo, 16000, 1) is None

def probar_sin_dispositivos():
    class SdRoto:
        class PortAudioError(Exception): pass
        def InputStream(*a, **k): raise SdRoto.PortAudioError("sin dispositivo")
        OutputStream = InputStream
    for sustituto in (SdRoto, None):
        with patch.object(oido, "sd", sustituto):
            assert oido.abrir_microfono() is None
            assert oido.abrir_reproductor(np.zeros((10, 2), np.float32), 48000) is None

def probar_sin_pesos():                             # sin internet y sin archivo: no rompe nada
    with patch.object(yamnet, "URL", "http://127.0.0.1:9/yamnet.h5"):
        assert oido.cargar_modelo(Path(temporal) / "no_existe.h5") is None
```

- [ ] **Paso 2: Comprobar que fallan.** Run: `.\venv\Scripts\python.exe tests\test_oido.py` → Expected: `ModuleNotFoundError: oido`.

- [ ] **Paso 3: Implementar `oido.py`** según las interfaces.

- [ ] **Paso 4: Comprobar que pasan.** Run: `.\venv\Scripts\python.exe tests\test_oido.py` → Expected: `Pruebas del oido OK`.

- [ ] **Paso 5: Punto de control.** Run: `.\venv\Scripts\python.exe tests\correr_todo.py` → Expected: `Todas las pruebas pasan.`

---

### Task 6: El oído en la demo: sonido sincronizado, aviso y registro

**Files:**
- Modify: `main.py` (nueva `iniciar_audio` y su uso en el bucle)
- Modify: `interfaz.py` (nueva `dibujar_oido`)
- Modify: `alertas.py` (acepta el evento `"disparo"`)
- Modify: `config.py`: `FRECUENCIA_ALTAVOZ = 48000`, `ESTADO_DISPARO = "DISPARO"`, `TEXTO_DISPARO = "DISPARO DETECTADO (audio)"`, `COLOR_DISPARO = (0, 0, 255)`
- Test: `tests/test_alertas.py`

**Interfaces:**
- Consumes: `LectorTiempoReal.iniciar(desfase)` y `.segundos()` (Tarea 1); todo `oido` (Tarea 5).
- Produces:
  - `main.iniciar_audio(fuente, captura) -> tuple[oido.Oido | None, list]`: devuelve el oído y lo que hay que `cerrar()` al salir.
    - Webcam (`int`): `abrir_microfono()`; la ventana es `microfono.ventana`.
    - Stream de red: imprime `[AVISO] Audio de streams: pendiente` y no hay oído.
    - Archivo:
      - `onda = extraer_audio(fuente, 16000, 1)` y `sonido = extraer_audio(fuente, cfg.FRECUENCIA_ALTAVOZ, 2)`.
      - Si hay `sonido`, `latencia = abrir_reproductor(...).iniciar()`.
      - Luego `captura.iniciar(desfase=latencia)`, con 0.0 si no hay sonido.
      - La ventana es `lambda: ventana_en(onda, captura.segundos())`.
    - Hay `Oido(modelo, ventana)` (iniciado) solo si hay modelo y ventana.
  - `interfaz.dibujar_oido(frame, nivel: float | None, aviso: float | None)`:
    - Con `aviso`, un rótulo rojo grande: `f"{cfg.TEXTO_DISPARO} {aviso * 100:.0f}%"`.
    - Con `nivel`, una línea pequeña `f"Oido: {nivel * 100:.0f}%"` bajo los FPS.
    - Si los dos son `None`, no dibuja nada.

- [ ] **Paso 1: Escribir la prueba que falla** en `tests/test_alertas.py` (dentro de `probar_registro`, tras las dos alertas actuales):

```python
        tercera = registro.registrar("disparo", None, cfg.ESTADO_DISPARO, "robo.mp4", 120, frame)
        assert tercera["evento"] == "disparo" and tercera["id_persona"] is None
        assert tercera["estado"] == "DISPARO" and tercera["captura"].endswith("_003_disparo_idNA.jpg")
```

- [ ] **Paso 2: Comprobar que falla.** Run: `.\venv\Scripts\python.exe tests\test_alertas.py` → Expected: `ValueError: Evento de alerta desconocido: disparo`.

- [ ] **Paso 3: Implementar.**
  - `alertas.py` admite `"disparo"`.
  - En `main()`, `escucha, cerrar = iniciar_audio(fuente, captura)` se llama justo antes del bucle (después de `calentar`).
  - En cada vuelta: `interfaz.dibujar_oido(frame, escucha.nivel, escucha.aviso())` si hay `escucha`.
  - Por cada `p` de `escucha.sacar_eventos()`: `registro.registrar("disparo", None, cfg.ESTADO_DISPARO, fuente_texto, numero, frame=frame)` e imprimir `[ALERTA] DISPARO (audio) {p*100:.0f}%, fotograma {numero}`.
  - Tecla `d`: además, `escucha.apagar_aviso()`.
  - En `finally`, todo lo de `cerrar`.
  - Actualizar el docstring de `main.py`.

- [ ] **Paso 4: Comprobar que pasa.** Run: `.\venv\Scripts\python.exe tests\test_alertas.py` → Expected: `Pruebas de alertas OK`.

- [ ] **Paso 5: Comprobar a mano.**
  - `.\venv\Scripts\python.exe main.py --video videos\armas\robo.mp4 --device cpu` → se oye la banda sonora sincronizada, aparece la línea `Oido: n%` y `d` apaga el rótulo.
  - Con `videos\armas\SWAT.mp4` → aviso de que no hay audio, y el video corre igual.
  - Con `--video 0` → la línea del oído reacciona a una palmada frente al micrófono.

- [ ] **Paso 6: Punto de control.** Run: `.\venv\Scripts\python.exe tests\correr_todo.py` → Expected: `Todas las pruebas pasan.`

---

### Task 7: Calibrar, medir y documentar

**Files:**
- Create: `herramientas/escuchar.py`
- Modify: `config.py` (`UMBRAL_DISPARO` y `HILOS_IA` finales), `docs/GUIA.md`, `README.md`, `requirements.txt` (comentario de ffmpeg: `winget install Gyan.FFmpeg`)

**Interfaces:**
- Consumes: `yamnet.cargar(cfg.MODELO_OIDO, [421, 422, 423, 424, 426, 427, 428])`, `oido.extraer_audio(ruta, 16000, 1)`.
- Produces: `python herramientas\escuchar.py VIDEO`. Para cada parche (cada 0,48 s) imprime el segundo, el máximo de disparo (421–424) y las 7 puntuaciones con etiqueta corta. Si el máximo ≥ `UMBRAL_DISPARO`, marca la línea con `<<`.

- [ ] **Paso 1: Implementar `herramientas/escuchar.py`** (unas 30 líneas, el mismo estilo de argumentos que `herramientas/evaluar.py`).

- [ ] **Paso 2: Calibrar el umbral.**
  - Correr `escuchar.py` con `robo.mp4` y con cada video con audio: chef, knifecombo, knifetrain, knifetrain2, robocoche, robocuchillo, NBA y basket.
  - Anotar el máximo de disparo de cada uno. En los videos sin disparos debe quedar por debajo de `UMBRAL_DISPARO`; si alguno lo supera, subir el umbral justo por encima y anotar qué clase confusora disparó.
  - Cuando el usuario entregue sus videos de robos con disparos, repetir y confirmar que cada disparo audible pasa el umbral. Esta confirmación queda pendiente de esos videos.

- [ ] **Paso 3: Elegir `HILOS_IA`.** Probar 3, 4, 5 y 6 con `main.py --video videos\armas\robo.mp4 --sin-ventana --device cpu`, 40 s cada uno. Quedarse con el que mantenga `min` ≥ 28 con la mayor `IA` y fijarlo en `config.py`.

- [ ] **Paso 4: Documentar.**
  - `docs/GUIA.md`, nueva sección "Demo en CPU con oído":
    - Instalación: requirements y ffmpeg.
    - Cómo correrla y qué se ve en pantalla.
    - Cómo calibrar con `escuchar.py`.
    - La nota de Smart App Control (por qué pyfive 0.4).
    - Licencia de YAMNet (Apache-2.0).
    - Limitaciones: YAMNet especializado, no destilado, y sin probar con ruido de hélices.
  - `README.md`, en los 4 idiomas: filas de `motor.py`, `yamnet.py` y `oido.py` en la tabla de arquitectura, el párrafo "Por fotograma" (la IA corre en paralelo), y la línea "Oídos" de la hoja de ruta como hecha en su primera versión.

- [ ] **Paso 5: Verificación final.**
  - `.\venv\Scripts\python.exe tests\correr_todo.py` → `Todas las pruebas pasan.`
  - Corrida de 40 s en CPU con las cifras finales.
  - Regresión con `--device 0`.

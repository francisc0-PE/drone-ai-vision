"""
yamnet.py - YAMNet (Google, Apache-2.0) en PyTorch, sin TensorFlow.

Reproduce el modelo original con sus pesos oficiales (yamnet.h5): el mismo espectrograma log-mel
(16 kHz, ventana de 25 ms, paso de 10 ms, 64 bandas mel de 125 a 7500 Hz) y la misma MobileNet-v1,
con el padding "same" de TensorFlow. Cada parche de 0,96 s da 521 probabilidades (clases de
AudioSet); con `clases` solo se calculan las que interesan (p. ej., las de disparos).
"""

import hashlib
import math
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pyfive  # Lector HDF5 en Python puro: h5py trae DLL que Smart App Control bloquea
import torch
import torch.nn.functional as F

FRECUENCIA = 16000
MUESTRAS_VENTANA = 15600  # 0,975 s: exactamente un parche de 96 tramas
URL = "https://storage.googleapis.com/audioset/yamnet.h5"
SHA256 = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"

# Stride de las capas separables layer2..layer14 (los filtros los da la forma de cada peso);
# layer1 es una conv 3x3 normal con stride 2
_STRIDES_SEPARABLES = (1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1)


def _hz_a_mel(hz):
    return 1127.0 * np.log1p(hz / 700.0)  # Escala mel HTK, la que usa TensorFlow


def _matriz_mel():
    """Igual que tf.signal.linear_to_mel_weight_matrix(64, 257, 16000, 125, 7500): (257, 64)."""
    bins = _hz_a_mel(np.linspace(0.0, FRECUENCIA / 2, 257))[1:, None]  # TF descarta el bin DC
    bordes = np.linspace(_hz_a_mel(125.0), _hz_a_mel(7500.0), 64 + 2)
    inferior, centro, superior = bordes[:-2], bordes[1:-1], bordes[2:]
    pesos = np.maximum(0.0, np.minimum((bins - inferior) / (centro - inferior),
                                       (superior - bins) / (superior - centro)))
    return np.vstack([np.zeros((1, 64)), pesos])


_MEL = _matriz_mel()
_HANN = np.hanning(401)[:-1]  # Hann periódica de 400 muestras, como tf.signal.stft


def espectrograma(onda):
    """Onda mono float32 a 16 kHz (mínimo 15 600 muestras) -> parches log-mel (n, 96, 64)."""
    if len(onda) < MUESTRAS_VENTANA:
        raise ValueError(f"YAMNet necesita al menos {MUESTRAS_VENTANA} muestras; llegaron {len(onda)}")
    n = 1 + (len(onda) - 400) // 160
    tramas = onda[np.arange(400) + 160 * np.arange(n)[:, None]] * _HANN
    log_mel = np.log(np.abs(np.fft.rfft(tramas, 512)) @ _MEL + 0.001)
    m = 1 + (n - 96) // 48
    return np.stack([log_mel[48 * i:48 * i + 96] for i in range(m)]).astype(np.float32)


def _padding_same(x, stride):
    """Padding "same" de TensorFlow para un kernel 3x3: lo que sobra va al final (abajo/derecha)."""
    relleno = []
    for n in (x.shape[3], x.shape[2]):  # F.pad empieza por la última dimensión (el ancho)
        total = max((math.ceil(n / stride) - 1) * stride + 3 - n, 0)
        relleno += [total // 2, total - total // 2]
    return F.pad(x, relleno)


class YAMNet:
    """YAMNet de solo inferencia. BatchNorm va plegado en cada convolución."""

    def __init__(self, pesos, clases=None):
        def peso(grupo, nombre):
            return pesos[f"{grupo}/{grupo}/{nombre}:0"]

        def plegar(kernel, grupo_bn):
            # BatchNorm sin escala (eps 1e-4) dentro de la conv; kernel ya en formato PyTorch
            s = 1.0 / np.sqrt(peso(grupo_bn, "moving_variance") + 1e-4)
            w = kernel * s[:, None, None, None]
            b = peso(grupo_bn, "beta") - peso(grupo_bn, "moving_mean") * s
            return (torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)),
                    torch.from_numpy(b.astype(np.float32)))

        # (peso, sesgo, stride, grupos); kernels de TF (kh, kw, entrada, salida) -> PyTorch
        w, b = plegar(peso("layer1/conv", "kernel").transpose(3, 2, 0, 1), "layer1/conv/bn")
        self._capas = [(w, b, 2, 1)]
        for i, stride in enumerate(_STRIDES_SEPARABLES, start=2):
            capa = f"layer{i}"
            w, b = plegar(peso(f"{capa}/depthwise_conv", "depthwise_kernel").transpose(2, 3, 0, 1),
                          f"{capa}/depthwise_conv/bn")
            self._capas.append((w, b, stride, w.shape[0]))
            w, b = plegar(peso(f"{capa}/pointwise_conv", "kernel").transpose(3, 2, 0, 1),
                          f"{capa}/pointwise_conv/bn")
            self._capas.append((w, b, 1, 1))

        kernel, sesgo = peso("logits", "kernel"), peso("logits", "bias")
        if clases is not None:  # Especialización: solo las columnas de las clases pedidas
            kernel, sesgo = kernel[:, list(clases)], sesgo[list(clases)]
        self._w_logits = torch.from_numpy(np.ascontiguousarray(kernel.T, dtype=np.float32))
        self._b_logits = torch.from_numpy(sesgo.astype(np.float32))

    def __call__(self, onda):
        """Onda mono float32 a 16 kHz -> probabilidades (n_parches, n_clases)."""
        with torch.inference_mode():
            x = torch.from_numpy(espectrograma(onda))[:, None]  # (n, 1, 96, 64)
            for w, b, stride, grupos in self._capas:
                if w.shape[-1] == 3:
                    x = _padding_same(x, stride)
                x = F.relu(F.conv2d(x, w, b, stride=stride, groups=grupos))
            logits = F.linear(x.mean(dim=(2, 3)), self._w_logits, self._b_logits)
            return torch.sigmoid(logits).numpy()


def _sha256(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def _leer_h5(ruta):
    """{ruta HDF5 sin la barra inicial: array} con todos los tensores del archivo."""
    pesos = {}

    def recorrer(grupo, prefijo):
        for nombre in grupo.keys():
            objeto = grupo[nombre]
            if hasattr(objeto, "shape"):
                pesos[prefijo + nombre] = np.asarray(objeto[:])
            else:
                recorrer(objeto, f"{prefijo}{nombre}/")

    with pyfive.File(str(ruta)) as archivo:
        recorrer(archivo, "")
    return pesos


def cargar(ruta, clases=None):
    """YAMNet con los pesos oficiales: los descarga si faltan y SIEMPRE comprueba su SHA-256."""
    ruta = Path(ruta)
    if not ruta.is_file():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        temporal = ruta.with_suffix(".descarga")
        try:
            with urllib.request.urlopen(URL, timeout=30) as respuesta, open(temporal, "wb") as archivo:
                shutil.copyfileobj(respuesta, archivo)
            if _sha256(temporal) != SHA256:
                raise RuntimeError(f"SHA-256 inesperado al descargar {URL}: pesos rechazados")
        except BaseException:
            temporal.unlink(missing_ok=True)  # Nunca deja una descarga a medias o rechazada
            raise
        temporal.replace(ruta)
    elif _sha256(ruta) != SHA256:
        raise RuntimeError(f"SHA-256 inesperado en {ruta}: pesos alterados o incompletos, no se cargan")
    return YAMNet(_leer_h5(ruta), clases)

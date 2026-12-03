"""Ejecuta todas las pruebas (tests/test_*.py), cada una en su propio proceso."""

import subprocess
import sys
from pathlib import Path

carpeta = Path(__file__).resolve().parent
fallos = [prueba.name for prueba in sorted(carpeta.glob("test_*.py"))
          if subprocess.run([sys.executable, "-I", str(prueba)]).returncode]
print("FALLAN: " + ", ".join(fallos) if fallos else "Todas las pruebas pasan.")
sys.exit(bool(fallos))

"""Elige la amplitud del ErrP del perfil 'ictus' del gemelo (cerebro_sintetico.PERFILES).

La literatura de ictus reporta un ErrP detectable pero menos estable (BA de 0.62 a 0.72 entre dias o
entre personas) y no da amplitudes. Aqui se barre la amplitud con la latencia menos estable
(jitter 0.06 s) y una theta a la mitad, y se mide la BA REAL del detector actual (calibrado con
120 epocas como la calibracion real; medido en 180 epocas que no vio). Se elige la amplitud cuya
BA real media queda mas cerca de 0.65. Es el gemelo: el efecto lo programamos nosotros.

Resultado (30 de diciembre de 2026, 8 sujetos; BA real media +- desviacion entre sujetos):
  6.0 uV 0.708 +- 0.036 | 5.5 uV 0.677 +- 0.027 | 5.0 uV 0.627 +- 0.022 | 4.5 uV 0.583 +- 0.019
  4.0 uV 0.546 +- 0.024 | 3.0 uV 0.503 +- 0.021 | 2.5 uV 0.492 +- 0.026 | 2.0 uV 0.481 +- 0.030
  -> 5.0 uV (0.627) es el perfil 'ictus'. La BA reportada quedo 0.02 a 0.05 POR DEBAJO de la real (conservadora).

Uso: python estudios/perfil_ictus.py [sujetos] [amplitudes separadas por coma]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # la raiz del repositorio
import numpy as np
import config, hardware as hw, cerebro_sintetico as cs

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
AMPS = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [6.0, 4.0, 3.0, 2.5, 2.0]
OBJETIVO = 0.65


def ba_real(amp, s):
    X, y = cs.sesion_errp(300, semilla=s, errp=amp, errp_jitter=0.06, theta=amp / 2, erd=0.15)
    det = hw.DetectorErrP().ajustar(X[:120], y[:120], config.candidatos('detector'))
    p = np.array([det.p_error(e) for e in X[120:]]) > det.umbral
    yl = y[120:]
    return det.ba, 0.5 * (p[yl == 1].mean() + 1 - p[yl == 0].mean())


filas = []
for amp in AMPS:
    r = np.array([ba_real(amp, s) for s in range(N)])
    filas.append((amp, r[:, 1].mean(), r[:, 1].std(), r[:, 0].mean()))
    print(f'  ErrP {amp:.1f} uV: BA real {r[:, 1].mean():.3f} +- {r[:, 1].std():.3f}  (reportada {r[:, 0].mean():.3f}, {N} sujetos)', flush=True)
mejor = min(filas, key=lambda f: abs(f[1] - OBJETIVO))
print(f'Amplitud elegida para el perfil ictus: {mejor[0]} uV (BA real {mejor[1]:.3f}; objetivo {OBJETIVO})')

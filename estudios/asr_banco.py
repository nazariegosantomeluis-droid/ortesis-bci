"""R4: ASR (hardware.ASR) sobre los 8 canales antes del detector de ErrP, en el gemelo. EXPERIMENTAL.

Pregunta: con parpadeos y movimientos de cabeza, ASR deja mas epocas utiles sin borrar el ErrP? El riesgo
conocido: el ErrP fronto-central se parece a un artefacto ocular y ASR podria quitarlo junto con el parpadeo.

Por sujeto del gemelo: 300 epocas con parpadeos (0.15/s, como siempre) y movimientos de cabeza (0.05/s); las
mismas epocas sin ASR y con ASR de k = 20, 10 y 5 (calibrado con 60 s de reposo del mismo piloto). Detector:
Fz/Cz/Pz con dos vistas, fijo (como lo elige casi siempre la calibracion), calibrado con 120 y medido con 180.
Se reporta la BA real (todas las epocas de prueba), la BA real en las epocas que el detector NO marca como
artefacto (las unicas de las que aprende el agente) y la fraccion marcada como artefacto.
OJO: el gemelo programa sus propios artefactos; la prueba que decide es offline sobre EEG real.

Uso: python estudios/asr_banco.py [sujetos] [perfil]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # la raiz del repositorio
import numpy as np
import config, hardware as hw, cerebro_sintetico as cs

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
PERFIL = sys.argv[2] if len(sys.argv) > 2 else 'estandar'
KS = [None, 20.0, 10.0, 5.0]
R = {k: [] for k in KS}
for s in range(N):
    for k in KS:
        X, y = cs.sesion_errp(300, semilla=s, perfil=PERFIL, cabeza=0.05, asr_k=k)
        det = hw.DetectorErrP(canales=config.indices('errp'), vistas='dos').ajustar(X[:120], y[:120])
        Xp, yp = X[120:], y[120:]
        p = np.array([det.p_error(e) for e in Xp]) > det.umbral
        art = np.array([det.artefacto(e) for e in Xp])
        ba = 0.5 * (p[yp == 1].mean() + 1 - p[yp == 0].mean())
        ok = ~art
        ba_ok = 0.5 * (p[ok & (yp == 1)].mean() + 1 - p[ok & (yp == 0)].mean()) if (ok & (yp == 1)).any() else np.nan
        R[k].append((ba, ba_ok, art.mean()))
    print(f'  sujeto {s}: ' + '  '.join(f"{'sin ASR' if k is None else f'k={k:g}'} BA {R[k][-1][0]:.2f} "
                                         f"(limpias {R[k][-1][1]:.2f}, artefacto {R[k][-1][2]:.0%})" for k in KS), flush=True)
base = np.array(R[None])
print(f'\nPerfil {PERFIL}, {N} sujetos, parpadeos 0.15/s y cabeza 0.05/s; detector Fz/Cz/Pz dos vistas, 120 de calibracion')
for k in KS:
    r = np.array(R[k])
    d = r[:, 0] - base[:, 0]
    print(f"  {'sin ASR' if k is None else f'ASR k={k:g}':10s} BA real {r[:, 0].mean():.3f} +- {r[:, 0].std():.3f} | en epocas limpias "
          f"{np.nanmean(r[:, 1]):.3f} | marcadas como artefacto {r[:, 2].mean():.1%}"
          + ('' if k is None else f' | contra sin ASR {d.mean():+.3f} +- {d.std():.3f}'))

"""R3: dos detectores de ErrP de referencia contra el detector actual, en el gemelo.

Referencias (hardware.VISTAS_ERRP): 'beamformer' (filtro de Fisher por ventana solapada + LDA con
encogimiento, lo mas robusto en 11 conjuntos de ErrP segun Yasemin et al. 2023) y 'xdawn' (xDAWN + espacio
tangente de Riemann, la referencia estandar). Se comparan con las vistas actuales fijas ('dos', 'tres') y con
el detector como lo calibra el orquestador ('actual': elige canales y vistas entre config.candidatos).

Por sujeto: 300 epocas; las primeras 120 calibran (como la calibracion real) y las 180 restantes miden la
BA REAL. Lo que decide es la BA real, no la reportada; tambien se mira cuanto se infla la reportada y en
cuantos sujetos el CP3 daria GO. Perfiles del gemelo: 'estandar' e 'ictus' (cerebro_sintetico.PERFILES).
La regla del proyecto: una referencia se adopta solo si mejora la BA real por encima de la dispersion entre
sujetos (diferencia pareada con su desviacion), sin inflar la reportada.

Uso: python estudios/detector_referencias.py [sujetos] [perfiles separados por coma]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # la raiz del repositorio
import numpy as np
import config, hardware as hw, cerebro_sintetico as cs

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
PERFILES = sys.argv[2].split(',') if len(sys.argv) > 2 else ['estandar', 'ictus']
FIJAS = ['dos', 'tres', 'beamformer', 'xdawn']                    # todas sobre Fz/Cz/Pz
NOMBRES = ['actual'] + FIJAS


def medir(det, X, y):
    p = np.array([det.p_error(e) for e in X]) > det.umbral
    real = 0.5 * (p[y == 1].mean() + 1 - p[y == 0].mean())
    return real, det.ba, det.ba >= config.BA_MIN and det.espec >= config.ESPEC_MIN


def sujeto(perfil, s):
    X, y = cs.sesion_errp(300, semilla=s, perfil=perfil)
    fila = {}
    det = hw.DetectorErrP().ajustar(X[:120], y[:120], config.candidatos('detector'))
    fila['actual'] = medir(det, X[120:], y[120:])
    for v in FIJAS:
        det = hw.DetectorErrP(canales=config.indices('errp'), vistas=v).ajustar(X[:120], y[:120])
        fila[v] = medir(det, X[120:], y[120:])
    return fila


for perfil in PERFILES:
    R = {n: [] for n in NOMBRES}
    for s in range(N):
        f = sujeto(perfil, s)
        for n in NOMBRES:
            R[n].append(f[n])
        print(f'  {perfil} sujeto {s:2d}: ' + '  '.join(f'{n} {f[n][0]:.2f}' for n in NOMBRES), flush=True)
    R = {n: np.array(v, dtype=float) for n, v in R.items()}
    print(f'\nPerfil {perfil}, {N} sujetos (BA real en 180 epocas que el detector no vio; 120 de calibracion)')
    for n in NOMBRES:
        r = R[n]
        dif = r[:, 0] - R['actual'][:, 0]
        print(f'  {n:10s} BA real {r[:, 0].mean():.3f} +- {r[:, 0].std():.3f} | reportada - real {np.mean(r[:, 1] - r[:, 0]):+.3f}'
              f' | CP3 GO {int(r[:, 2].sum()):2d}/{N}' + ('' if n == 'actual' else
              f' | contra actual {dif.mean():+.3f} +- {dif.std():.3f} (mejor en {int((dif > 0).sum())} de {N})'), flush=True)
    print()

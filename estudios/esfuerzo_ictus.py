"""R5: prueba de esfuerzo del agente con el perfil 'ictus' del gemelo, ANTES de probar con pacientes.

Pregunta: con un detector de ErrP tan debil como el que la literatura reporta en ictus (BA de 0.62 a 0.72
entre dias o entre personas), el agente todavia se recupera de la perturbacion por el ErrP y no por otra
cosa? Y desde que BA deja de hacerlo?

Diseno: el mismo lazo sin LSL que estudios/sham_gemelo.py (topes del recorrido, sesion de --sham: bloque
real y bloque sham con la fuente 'nula', en orden al azar, perturbacion en el paso 10, 80 pasos por bloque),
4 sujetos x 4 sesiones, con los regimenes de estudios/agente_lento.py:
  ictus_45, ictus_50, ictus_55   ErrP de 4.5, 5.0 y 5.5 uV, latencia inestable (0.06 s), ERD 0.15
  ictus_nulo                     el mismo piloto SIN ErrP: control negativo

CRITERIO FIJADO ANTES DE CORRER (30 de diciembre de 2026; este archivo se guardo en git antes de la corrida):
  - Un regimen "funciona" si el bloque real se recupera en >= 12 de 16, el sham en <= 3 de 16 y el intervalo
    del 90 % de (error sham - error real) tras perturbar excluye el 0 (el criterio de aceptacion de --sham).
  - El control negativo (ictus_nulo) debe recuperarse en <= 3 de 16 en el bloque real; si no, lo que mueve al
    agente no es el ErrP y ningun resultado de arriba vale.
  - El corte del CP3 para pacientes que se propondra es la BA REAL mas baja (en 400 epocas nuevas por
    sujeto) de un regimen que funcione. Si ninguno funciona, la conclusion es que con esos detectores el
    agente no ayuda y no se propone ningun corte. No se ajusta nada despues de ver los resultados.
Se reporta tambien la fraccion del tiempo con el aprendizaje congelado en el bloque real tras perturbar.

RESULTADO (30 de diciembre de 2026, corrida unica con el criterio de arriba ya guardado en git):
  ictus_45   BA real 0.61: real 4/16, sham 0/16; error 0.485 vs 0.498; sham - real +0.013 [-0.001, +0.029]; congelado 14 %
  ictus_50   BA real 0.64: real 7/16, sham 0/16; error 0.460 vs 0.500; sham - real +0.040 [+0.021, +0.062]; congelado 8 %
  ictus_55   BA real 0.66: real 9/16, sham 0/16; error 0.445 vs 0.499; sham - real +0.054 [+0.031, +0.080]; congelado 3 %
  ictus_nulo (sin ErrP): real 0/16 -> el control negativo pasa
  -> Ningun regimen funciona: no se propone corte del CP3 para pacientes. Con 0.64 y 0.66 el agente si baja el
     error contra el sham (el intervalo excluye el 0), pero se recupera en menos de la mitad de las sesiones.
     El detector de ErrP tiene que mejorar antes de probar el agente con pacientes. En este perfil la BA
     reportada quedo 0.03 a 0.05 POR ENCIMA de la real (en el barrido de perfil_ictus.py quedaba por debajo).

SOLO es el gemelo: el perfil 'ictus' lo programamos nosotros. Dice que el lazo aguanta (o no) un ErrP debil e
inestable, no como sera con un paciente.

Uso: python estudios/esfuerzo_ictus.py [sujetos] [sesiones]      (resultados en resultados/esfuerzo_ictus/)
     python estudios/esfuerzo_ictus.py informe
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import config
import agente_lento as al
import sham_gemelo as sg

CACHE = config.RESULTADOS / 'esfuerzo_ictus'
REGIMENES = ('ictus_45', 'ictus_50', 'ictus_55', 'ictus_nulo')


def una(tarea):
    reg, sujeto, reps = tarea
    al.REGIMEN = reg
    mod = al.preparar(sujeto, salida=lambda *a: None)
    p, y = mod['p_nuevas'] > mod['det'].umbral, mod['y_nuevas']
    ba_real = 0.5 * (p[y == 1].mean() + 1 - p[y == 0].mean())
    filas = [dict(f, sujeto=sujeto, rep=r) for r in range(reps)
             for f in sg.sesion(mod, 1000 + 100 * sujeto + r, config.SHAM_ERRP_PASOS, 'nula', config.SHAM_ERRP_PERTURBAR_EN)]
    return reg, sujeto, filas, {'ba_reportada': mod['det'].ba, 'ba_real': ba_real, 'mi': mod['dec'].ba}


def informe(salida=print):
    datos = pickle.loads((CACHE / 'corrida.pkl').read_bytes())
    salida(f"Prueba de esfuerzo, perfil ictus ({datos['sujetos']} sujetos x {datos['reps']} sesiones del gemelo; "
           f"{config.SHAM_ERRP_PASOS} pasos por bloque, perturbacion en el paso {config.SHAM_ERRP_PERTURBAR_EN}, sham 'nula')")
    funcionan = []
    for reg in REGIMENES:
        if reg not in datos['filas']:
            continue
        filas, med = datos['filas'][reg], datos['medidas'][reg]
        c = sg.comparar(filas)
        post_real = [f for f in filas if f['bloque'] == 'real' and f['post']]
        congelado = np.mean([f['congelado'] for f in post_real])
        ba_real = np.mean([m['ba_real'] for m in med.values()])
        ba_rep = np.mean([m['ba_reportada'] for m in med.values()])
        mi = np.mean([m['mi'] for m in med.values()])
        ok = c['rec_real'] >= 0.75 * c['n'] and c['rec_sham'] <= 0.1875 * c['n'] and c['ic'][0] > 0
        if reg != 'ictus_nulo' and ok:
            funcionan.append(ba_real)
        salida(f"  {reg:10s} ErrP BA real {ba_real:.2f} (reportada {ba_rep:.2f}), MI {mi:.2f} | recuperan real "
               f"{c['rec_real']:2d}/{c['n']}, sham {c['rec_sham']:2d}/{c['n']} | error tras perturbar real {c['err_real']:.3f}, "
               f"sham {c['err_sham']:.3f}, sombra {c['sombra']:.3f} | sham - real {c['dif']:+.3f} "
               f"[{c['ic'][0]:+.3f}, {c['ic'][1]:+.3f}] | congelado {congelado:.0%}"
               + ('' if reg == 'ictus_nulo' else f" -> {'FUNCIONA' if ok else 'no funciona'}"))
    if 'ictus_nulo' in datos['filas']:
        c = sg.comparar(datos['filas']['ictus_nulo'])
        control_ok = c['rec_real'] <= 0.1875 * c['n']
        salida(f"  control negativo (sin ErrP): el bloque real se recupera en {c['rec_real']} de {c['n']} -> "
               + ('pasa' if control_ok else 'NO pasa: lo que mueve al agente no es el ErrP'))
        if control_ok:
            salida(f"  corte propuesto del CP3 para pacientes: BA real >= {min(funcionan):.2f}" if funcionan else
                   "  ningun regimen funciona: con estos detectores el agente no ayuda; no se propone corte")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'informe':
        return informe()
    sujetos = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tareas = [(reg, s, reps) for reg in REGIMENES for s in range(sujetos)]
    filas, medidas = {}, {}
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
        for reg, s, f, m in ex.map(una, tareas):
            filas.setdefault(reg, []).extend(f)
            medidas.setdefault(reg, {})[s] = m
            print(f'  {reg} sujeto {s}: ErrP BA real {m["ba_real"]:.2f} (reportada {m["ba_reportada"]:.2f}), MI {m["mi"]:.2f}', flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / 'corrida.pkl').write_bytes(pickle.dumps({'sujetos': sujetos, 'reps': reps, 'filas': filas, 'medidas': medidas}))
    informe()


if __name__ == '__main__':
    main()

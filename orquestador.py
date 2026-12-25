"""Orquestador del lazo: maquina de estados, calibraciones, go/no go, lazo y registro.

Mismo codigo para simulacion y en vivo; solo cambia el backend.

Uso
  python orquestador.py sim --ciclo 0                  prueba rapida con piloto sintetico
  python orquestador.py sim                            a ritmo real (para ver el tablero)
  python orquestador.py sim --falla_detector           prueba el congelamiento
  python orquestador.py sim --ciclo 0 --caos 1         caos estandar: cortes, ACK perdidos, canal despegado
  python orquestador.py real --ortesis-sim --forzar    casco (o placa sintetica) sin ESP32
  python orquestador.py real --ortesis-usb COM5       todo real, ortesis con el firmware 1.3 por cable (JSON)
  python orquestador.py real --puerto COM4             todo real, ortesis con el protocolo viejo de texto (M/A/T)
  python orquestador.py real --puerto COM4 --saltar-calibracion   usa modelos guardados

  python orquestador.py real --puerto COM4 --reanudar   continua la sesion tras un cierre inesperado
  python orquestador.py real --puerto COM4 --sham       control causal: bloque real contra bloque sham
  python orquestador.py real --puerto COM4 --coinvestigador   entre bloques, una propuesta que aprueba una persona
  python orquestador.py real --puerto COM4 --guardar-memoria  al terminar deja la memoria de la sesion (memoria.py)
  python orquestador.py real --puerto COM4 --desde-sesion resultados/sesion_real_<fecha>.csv   mismo piloto: calibra corto

Antes de 'real': puente_lsl.py corriendo y LabRecorder grabando.

Persistencia: despues de cada paso se guarda una instantanea atomica de la sesion en
resultados/estado_sesion.json. --reanudar continua la misma sesion y el mismo CSV.

Resiliencia: antes de cada paso el Vigilante (salud.py) revisa EEG, ortesis, reloj y
detector. Escalera de degradacion:
  1. todo bien: lazo normal
  2. detector poco fiable o reloj dudoso: el lazo sigue, el agente no aprende
  3. EEG perdido o canal despegado: PAUSA_SEGURA, la ortesis se abre despacio
  4. ortesis perdida: PAUSA_SEGURA sin poder moverla; se registra, se avisa y se reconecta
De la pausa se sale sola tras 3 s continuos de salud en VERDE, al estado previo.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from pylsl import StreamOutlet, local_clock

import config
import cue
import detencion
import embodiment as emb
import mano_virtual
from agente_errp import AgenteErrP, ConfigAgente, ConfianzaDetector, SenalSham, sigmoide
from caos import PlanCaos
from salud import Vigilante


def aviso(txt):
    print(txt, flush=True)


INSTRUCCION_CUE = ('Senales: CERRAR = imagina que cierras la mano; RELAJA = imagina que abres y relajas la mano. '
                   'Las dos se ven y suenan igual salvo la palabra (o el orden de los dos tonos).')


def linea_cue(meta):
    """La linea de consola de una senal: la misma forma para las dos metas."""
    return f'    >>> {cue.texto(meta)}'


def espejar_ortesis(backend, salidas, avisar=aviso):
    """--mano-virtual: cada orden a la ortesis tambien sale en Estado (evento 'mano') para mano_virtual.py. Con la
    ortesis simulada el movimiento visible empieza cuando empezaria el mecanico (la misma latencia que usa el
    gemelo), que es el ancla de la epoca del ErrP. El simulador no tiene ortesis: ahi la mano sigue los pasos."""
    o = getattr(backend, 'ortesis', None)
    if o is None:
        avisar('Mano virtual: en el simulador no hay ortesis; la mano sigue los eventos de cada paso.')
        return False
    hw = backend.hw
    latencia = (lambda seq: hw.latencia_mecanica_simulada(seq, o.semilla)) if isinstance(o, hw.OrtesisSimulada) else None
    mano_virtual.espejar(o, salidas.estado, latencia)
    avisar('Mano virtual: lanza python mano_virtual.py (--pantalla N para la del piloto); sigue las mismas ordenes que la ortesis.')
    return True


def audio_activo(a):
    """--cue-audio solo suena con el casco (backend real): el simulador no hace ruido."""
    return bool(getattr(a, 'cue_audio', False)) and getattr(a, 'backend', 'real') == 'real'


def evento_cue(a, meta):
    """El evento de Estado de una senal. Con --cue-sin-visual lleva visual=False y el tablero muestra
    solo el '+': la meta llega por el oido."""
    return {'tipo': 'cue', 'meta': meta, **({'visual': False} if getattr(a, 'cue_sin_visual', False) else {})}


# ======================================================================
class MaquinaEstados:
    def __init__(self, salidas, estado=None):
        self.salidas = salidas
        self.estado = estado or config.ESTADOS[0]     # estado != None: sesion reanudada
        self.historial = [(local_clock(), self.estado)]
        salidas.marcador(config.m_bloque(self.estado))

    def ir_a(self, nuevo):
        if nuevo == self.estado:
            return
        if nuevo not in config.TRANSICIONES[self.estado]:
            raise ValueError(f'Transicion no permitida: {self.estado} -> {nuevo}')
        aviso(f'  [estado] {self.estado} -> {nuevo}')
        self.estado = nuevo
        self.historial.append((local_clock(), nuevo))
        self.salidas.marcador(config.m_bloque(nuevo))


class Salidas:
    """Flujos LSL que publica el orquestador: Marcadores, Paso y Estado (JSON)."""

    def __init__(self):
        self.marc = StreamOutlet(config.crear_info('Marcadores'))
        self.paso = StreamOutlet(config.crear_info('Paso'))
        self.est = StreamOutlet(config.crear_info('Estado'))
        self.marcadores = []                       # copia local, para evaluar y probar
        self.registro = None                       # archivo con cada evento de Estado (plan B)
        self.no_go = None                          # el NO GO que detuvo la sesion (checkpoint()), para anunciarlo al final

    def registrar_en(self, ruta):
        """Desde ahora cada evento de Estado tambien se guarda en ruta, con su hora, para poder
        repetir la sesion en el tablero (repetir_sesion.py). Tambien cada marcador ({'t', 'marcador'}),
        para el copiloto."""
        self.registro = open(ruta, 'a', encoding='utf-8')

    def cerrar(self):
        if self.registro is not None:
            self.registro.close()
            self.registro = None

    def marcador(self, texto, t=None):
        self.marcadores.append(texto)
        t = t if t is not None else local_clock()
        self.marc.push_sample([texto], t)
        self._registrar({'t': round(t, 3), 'marcador': texto})

    def publicar_paso(self, dec):
        self.paso.push_sample([dec.p_prima, float(dec.direccion), dec.delta])

    def estado(self, **datos):
        self.est.push_sample([json.dumps(datos, default=float)])
        self._registrar({'t': round(local_clock(), 3), 'evento': datos})

    def _registrar(self, linea):
        if self.registro is not None:              # un fallo al grabar nunca detiene el lazo
            try:
                self.registro.write(json.dumps(linea, default=float) + '\n')
                self.registro.flush()
            except (OSError, ValueError):
                self.registro = None


def edad_modelos_h():
    """Horas desde que se calibro el mas viejo de los dos modelos guardados, o None si falta alguno."""
    rutas = [config.MODELOS / n for n in ('decoder_im.pkl', 'detector_errp.pkl')]
    if not all(r.exists() for r in rutas):
        return None
    return (time.time() - min(r.stat().st_mtime for r in rutas)) / 3600


def texto_edad_modelos():
    """Hace cuanto se calibraron los modelos, con un aviso fuerte si no son de hoy."""
    h = edad_modelos_h()
    if h is None:
        return 'no hay modelos guardados'
    txt = f'calibrados hace {60 * h:.0f} min' if h < 1 else f'calibrados hace {h:.1f} h'
    if h > config.MODELOS_EDAD_AVISO_H:
        txt += (f'. OJO: tienen mas de {config.MODELOS_EDAD_AVISO_H:.0f} h. Si no son de ESTE piloto y de ESTA '
                f'colocacion del casco (o son del gemelo), calibra de nuevo sin --saltar-calibracion')
    return txt


def registrar_no_go(salidas, n, motivo, datos=None):
    """Deja dicho por que se detiene la sesion: `anunciar_detencion` lo publica cuando el orquestador se para."""
    salidas.no_go = {'n': n, 'motivo': motivo, 'datos': datos or {}}


def checkpoint(salidas, n, ok, detalle, forzar, informativo=False, datos=None):
    """`datos`: los numeros que decidieron el NO GO (detencion.pasos los usa para decir que hacer)."""
    txt = f'[CP{n}] {detalle} -> {"GO" if ok else "NO GO"}'
    aviso(txt)
    salidas.estado(tipo='checkpoint', n=n, ok=bool(ok), texto=txt)
    if informativo:
        return ok
    if not ok and not forzar:
        registrar_no_go(salidas, n, detalle, datos)
        return False
    if not ok:
        aviso(f'  (--forzar: se continua a pesar del NO GO en CP{n})')
    return True


# ======================================================================
_fallos_guardado = [0]


def guardar_instantanea(ruta, datos):
    """Escritura atomica: archivo temporal + os.replace, asi nunca queda un JSON a medias.
    Nunca lanza: si no se puede guardar se avisa y el lazo sigue (devuelve False)."""
    tmp = ruta.with_suffix('.tmp')
    try:
        with open(tmp, 'w') as f:
            json.dump(datos, f, default=float)
            f.flush()
            os.fsync(f.fileno())
        for intento in range(5):                 # en Windows otro proceso puede tener abierto el destino
            try:
                os.replace(tmp, ruta)
                return True
            except PermissionError:
                time.sleep(0.01 * (intento + 1))
    except OSError:
        pass
    _fallos_guardado[0] += 1
    if _fallos_guardado[0] % 20 == 1:            # avisa la primera vez y luego cada 20
        aviso(f'  AVISO: no se pudo guardar la instantanea de la sesion en {ruta}')
    return False


def cargar_instantanea():
    """La instantanea de la sesion a reanudar. Si no hay, sale con un mensaje claro."""
    try:
        inst = json.loads(config.ESTADO_SESION_JSON.read_text())
    except (OSError, ValueError):
        aviso(f'No hay sesion que reanudar: falta {config.ESTADO_SESION_JSON} (o esta danado).')
        sys.exit(2)
    if inst.get('terminada'):
        aviso('La sesion guardada ya termino: no hay nada que reanudar. Inicia una nueva sin --reanudar.')
        sys.exit(2)
    return inst


_ENTEROS = ('seq', 'meta', 'direccion', 'artefacto', 'explorando', 'error_verdadero', 'error_sombra', 'ajeno')
_REALES = ('t_lsl', 'angulo', 'p_prima', 'delta', 'P_hat', 'fiabilidad', 'beta', 'varianza_beta',
           'sens_viva', 'espec_viva', 'latencia_ack_ms', 'n1_uv', 'iic')


def recuperar_csv(ruta, n):
    """Deja el CSV con las primeras n filas (las que la instantanea conoce; si el proceso
    murio entre escribir una fila y guardar la instantanea, esa fila sobra y el paso se
    repite) y las devuelve con sus tipos, para que evaluar() las use."""
    with open(ruta, newline='') as f:
        crudas = list(csv.DictReader(f))[:n]
    if len(crudas) < n:
        aviso(f'  AVISO: el CSV tiene {len(crudas)} filas y la instantanea esperaba {n}; se continua.')
    with open(ruta, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=config.COLUMNAS_CSV)
        w.writeheader()
        w.writerows(crudas)
    filas = []
    for c in crudas:
        fila = dict(c)
        for k in _ENTEROS:
            fila[k] = int(c[k]) if c[k] != '' else ''
        for k in _REALES:
            fila[k] = float(c[k]) if c[k] != '' else ''
        filas.append(fila)
    return filas


# ======================================================================
# Interfaz de un backend (la usan Orquestador.paso, revisar_salud y pausa_segura):
#   preparar(orq) -> dict | None     calibra y devuelve lo que necesita el agente
#   cue(meta)                        presenta la meta al piloto
#   phi(meta) -> rasgos | None       None = no hay ventana de EEG valida (no se decide)
#   mover(fraccion) -> (seq, t_ack | None, latencia_ms)      nunca lanza
#   errp(seq, t_ack, erroneo, delta) -> (p_errp, artefacto, excluido)
#   aviso_ajeno(meta) ; n1(seq, t0, ajeno, art) -> uV | ''   Tarea 2 (movimientos ajenos y N1)
#   lecturas() -> {'eeg', 'ortesis', 'reloj_ms'}             para el Vigilante
#   posicion_segura() -> igual que mover(), despacio y a config.POSICION_SEGURA
#   reloj() -> s ; esperar(dt) ; fin_paso() ; cerrar()
#   instantanea() -> dict (JSON) ; restaurar(dict)           para --reanudar
class BackendSim:
    """Piloto sintetico del simulador.

    Lleva un reloj virtual (un ciclo por paso, lo que dure cada espera de la pausa),
    para que las fallas simuladas y la pausa segura se prueben en segundos y de
    forma determinista. `fallas` programa fallas a mano:
      {'corte_eeg': [(t0, dur)], 'canal': [(t0, dur, electrodo, motivo)],
       'rafaga_parpadeos': [(t0, dur)], 'ack_perdido': {seq}, 'pico_latencia': {seq: ms}}
    """

    EPOCA_S = config.EPOCA_ERRP[1]

    def __init__(self, a):
        from simulador_lazo import PilotoSimulado, calibrar
        mk = lambda r: PilotoSimulado(sens=a.sens, espec=a.espec,
                                      semilla_sujeto=a.semilla, semilla_ruido=r)
        self.w0, self.c0 = calibrar(mk(10_000 + a.semilla))
        self.piloto = mk(a.semilla + 1)
        self.a, self.seq, self.t = a, 0, 0
        self.t_virtual, self.fallas = 0.0, {}
        self.caos = (PlanCaos(a.caos, config.CAOS[getattr(a, 'caos_nivel', 'estandar')])
                     if getattr(a, 'caos', None) is not None else None)
        self.acks_perdidos, self.ultima_latencia = 0, 0.0
        self.epocas_en_corte = []                  # seq de las epocas que tocaron un corte de EEG
        self.epocas_en_perdida = []                # seq de las epocas cruzadas por una perdida de Bluetooth
        self.rng_n1 = np.random.default_rng(a.semilla + 31)   # aparte: no cambia los demas aleatorios

    def preparar(self, orq):
        orq.fsm.ir_a('CAL_MI')
        orq.fsm.ir_a('CAL_ERRP')
        return {'w0': self.w0, 'c0': self.c0, 'sens': self.a.sens, 'espec': self.a.espec,
                'salida': 'binaria', 'p_error_cal': 0.3, 'umbral': 0.5}

    # ---------------- reloj virtual y fallas ----------------
    def reloj(self):
        return self.t_virtual

    def esperar(self, dt):
        self.t_virtual += dt
        if self.a.ciclo > 0:
            time.sleep(dt)

    def fin_paso(self):
        self.t_virtual += config.CICLO_S

    def _activa(self, tipo, t=None):
        """La falla por tiempo de ese tipo que esta activa en t (por defecto ahora), o None."""
        t = self.t_virtual if t is None else t
        for f in self.fallas.get(tipo, []):
            if f[0] <= t < f[0] + f[1]:
                return f
        return self.caos.activo(tipo, t) if self.caos else None

    def _por_paso(self, tipo, seq):
        if tipo == 'ack_perdido':
            return seq in self.fallas.get(tipo, ()) or bool(self.caos and self.caos.por_paso(tipo, seq))
        return self.fallas.get(tipo, {}).get(seq) or (self.caos.por_paso(tipo, seq) if self.caos else None)

    def lecturas(self):
        corte, canal = self._activa('corte_eeg'), self._activa('canal')
        eeg = {'edad_s': self.t_virtual - corte[0] if corte else 0.02,
               'tasa_hz': float(config.FLUJOS['EEG'][2]),
               'canales': {canal[2]: canal[3]} if canal and not corte else {}}
        return {'eeg': eeg, 'reloj_ms': 0.0,
                'ortesis': {'puerto_ok': True, 'acks_perdidos': self.acks_perdidos,
                            'latencia_ms': self.ultima_latencia}}

    # ---------------- lazo ----------------
    def cue(self, meta):
        pass

    def phi(self, meta):
        if self._activa('corte_eeg') or self._activa('canal'):
            return None                            # sin consumir aleatorios del piloto
        f = self.a.falla
        if f:
            self.piloto.detector_degradado(f[0] <= self.t < f[1])
        self.t += 1
        return self.piloto.rasgos(meta)

    def mover(self, fraccion):
        self.seq += 1
        if self._por_paso('ack_perdido', self.seq):
            self.acks_perdidos += 1
            return self.seq, None, float('nan')
        self.acks_perdidos = 0
        self.ultima_latencia = float(self._por_paso('pico_latencia', self.seq) or 0.0)
        return self.seq, local_clock(), self.ultima_latencia

    def posicion_segura(self):
        return self.mover(config.POSICION_SEGURA)

    def nervio(self, p):
        pass

    def destello(self):
        pass

    def inicio(self, seq, t_ack):
        return t_ack, 'ack'

    def sin_movimiento(self):
        pass

    def centrar(self, angulo):
        pass

    # Tarea 2: N1 simulada con el tamano medido en el gemelo (~3.5 uV, ruido por epoca ~4.5 uV);
    # la de un movimiento propio se atenua como en el gemelo: a (1 - 0.5 * embodiment)
    N1_UV, N1_RUIDO_UV, ATENUACION_MAX = 3.5, 4.5, 0.5

    def aviso_ajeno(self, meta):
        pass

    def n1(self, seq, t0, ajeno, art=False):
        if art:
            return ''
        atenua = 1.0 if ajeno else 1 - self.ATENUACION_MAX * self.a.embodiment
        return round(float(self.N1_UV * atenua + self.rng_n1.normal(0, self.N1_RUIDO_UV)), 3)

    def errp(self, seq, t_ack, erroneo, delta):
        p, art = self.piloto.errp(erroneo, delta)  # siempre: consumo fijo de aleatorios
        momentos = [self.t_virtual + d for d in (0.0, self.EPOCA_S / 2, self.EPOCA_S)]
        if any(self._activa('corte_eeg', t) for t in momentos):
            self.epocas_en_corte.append(seq)
            return float('nan'), True, 'epoca_invalida'
        # una perdida de Bluetooth (20 a 200 ms) dentro de la epoca: hueco de mas de 20 ms
        densos = self.t_virtual + np.arange(0.0, self.EPOCA_S + 1e-9, 0.01)
        if any(self._activa('perdida_bt', t) for t in densos):
            self.epocas_en_perdida.append(seq)
            return float('nan'), True, 'epoca_invalida'
        if any(self._activa('canal', t) or self._activa('rafaga_parpadeos', t) for t in momentos):
            return p, True, ''                     # la epoca existe, pero es un artefacto
        return p, art, ''

    def instantanea(self):
        return {'seq': self.seq, 't': self.t, 't_virtual': self.t_virtual,
                'acks_perdidos': self.acks_perdidos, 'ultima_latencia': self.ultima_latencia,
                'epocas_en_corte': list(self.epocas_en_corte), 'epocas_en_perdida': list(self.epocas_en_perdida),
                'rng_piloto': self.piloto.rng.bit_generator.state, 'rng_n1': self.rng_n1.bit_generator.state,
                'detector_piloto': [self.piloto.sens, self.piloto.espec]}

    def restaurar(self, d):
        self.seq, self.t, self.t_virtual = d['seq'], d['t'], d['t_virtual']
        self.acks_perdidos, self.ultima_latencia = d['acks_perdidos'], d['ultima_latencia']
        self.epocas_en_corte = list(d['epocas_en_corte'])
        self.epocas_en_perdida = list(d.get('epocas_en_perdida', []))
        self.piloto.rng.bit_generator.state = d['rng_piloto']
        if 'rng_n1' in d:
            self.rng_n1.bit_generator.state = d['rng_n1']
        self.piloto.sens, self.piloto.espec = d['detector_piloto']

    def cerrar(self):
        pass


def falta_estimulo_visible(ortesis_simulada, mano_virtual, origen, permitir=False):
    """True si la calibracion de ErrP correria sin nada que el piloto VEA moverse: ortesis simulada, sin
    --mano-virtual y con una persona en el casco (el flujo no es del gemelo). Sin movimiento visible no hay
    error que notar ni ErrP: asi se perdio la calibracion de P001 (docs/diagnostico_errp_p001.md, H0).
    `permitir` (--permitir-sin-estimulo) lo deja pasar a proposito (p. ej. el puente con la placa sintetica)."""
    return bool(ortesis_simulada and not mano_virtual and origen != config.ORIGEN_GEMELO and not permitir)


def crear_ortesis(hw, a):
    """La ortesis del backend real: simulada, por Wi-Fi (--ortesis-udp), por USB con el firmware 1.3
    (--ortesis-usb, JSON) o por USB con el protocolo viejo de texto (--puerto). Las JSON se crean con el reloj de
    LSL (pylsl.local_clock), el mismo que estampa el EEG: time.monotonic no lo es, y en Windows tiene ~15 ms de
    resolucion."""
    if a.ortesis_sim:
        return hw.OrtesisSimulada()
    if getattr(a, 'ortesis_usb', None):
        from pylsl import local_clock
        return hw.OrtesisUSB(a.ortesis_usb, reloj=local_clock)
    if getattr(a, 'ortesis_udp', None):
        from pylsl import local_clock
        return hw.OrtesisUDP(a.ortesis_udp, getattr(a, 'udp_puerto', config.PUERTO_ORTESIS_UDP), reloj=local_clock)
    return hw.OrtesisSerial(a.puerto)


class BackendReal:
    """EEG por LSL + ortesis por USB (o simulada) + modelos de hardware.py."""

    def __init__(self, a):
        import hardware as hw
        self.hw, self.a = hw, a
        aviso('Conectando al flujo EEG...')
        self.eeg = hw.EntradaEEG(fuente=getattr(a, 'fuente', 'puente'), nombre=getattr(a, 'eeg_nombre', None),
                                 tipo=getattr(a, 'eeg_tipo', None))
        # el caos solo afecta a la ortesis simulada y se activa con activar_caos()
        self.ortesis = crear_ortesis(hw, a)
        self.activar_caos('calibracion')
        self.angulo = 0.5
        self.decoder = self.detector = None

    # ---------------- checkpoint 1 ----------------
    def revisar(self, orq):
        """CP1: el Unicorn no mide impedancias. Calidad de senal por canal (quietos, ojos
        abiertos) y latencia del ACK con metricas robustas (hardware.evaluar_latencias)."""
        aviso('Revisando la calidad de senal: quietos y con los ojos abiertos...')
        time.sleep(self.a.seg_revision)
        filas = self.eeg.calidad_robusta(self.a.seg_revision, avisar=aviso)
        for f in filas:
            ventanas = f" (mediana de {', '.join(f'{v:.0%}' for v in f['red_ventanas'])})" if 'red_ventanas' in f else ''
            aviso(f"  {f['canal']:>4}: {f['rms_uv']:6.1f} uV RMS | 60 Hz {f['red']:4.0%}{ventanas} | "
                  f"saturado {f['saturado']:4.0%} | {'bien' if f['ok'] else 'REVISAR'}")
        ok_senal = bool(filas) and all(f['ok'] for f in filas)
        malos = [f['canal'] for f in filas if not f['ok']]
        txt_senal = (f'calidad de senal ok {len(filas) - len(malos)}/{len(filas)}'
                     + (f' (revisar {", ".join(malos)})' if malos else ''))
        aviso(f'Midiendo latencia de la ortesis ({config.CP1_MOVIMIENTOS} movimientos)...')
        latencias = []
        for k in range(config.CP1_MOVIMIENTOS):
            _, t_ack, lat = self.ortesis.mover(0.4 if k % 2 else 0.6)
            latencias.append(lat if t_ack is not None else float('nan'))
            time.sleep(0.15)
        r = self.hw.evaluar_latencias(latencias)
        return checkpoint(orq.salidas, 1, ok_senal and r['ok'], f"{txt_senal}; {r['texto']}", self.a.forzar,
                          datos={'senal_ok': ok_senal, 'canales_malos': malos, 'sin_muestras': not filas,
                                 'latencia_ok': bool(r['ok'])})

    def activar_caos(self, momento):
        """El caos de la ortesis simulada empieza en la calibracion o en el lazo (--caos-desde)."""
        if getattr(self.a, 'caos', None) is not None and momento == getattr(self.a, 'caos_desde', 'lazo') \
                and isinstance(self.ortesis, self.hw.OrtesisSimulada):
            self.ortesis.caos = PlanCaos(self.a.caos, config.CAOS[getattr(self.a, 'caos_nivel', 'estandar')])

    # ---------------- calibraciones secuenciales ----------------
    def _ventana_mi(self):
        """Ventana de MI filtrada, o None si el EEG no esta fresco y continuo."""
        u = config.SALUD                           # tolera perdidas de Bluetooth chicas
        x, _ = self.eeg.ventana(config.VENTANA_MI + 1.0, u['mi_perdida_max'], u['mi_hueco_max_s'])
        if x is None:
            return None
        xf = self.hw.filtrar(x, config.BANDA_MI, self.eeg.fs)
        return xf[:, -int(config.VENTANA_MI * self.eeg.fs):]

    def _ensayo_con_reintentos(self, tomar, que):
        """tomar() presenta el ensayo y devuelve su dato, o None si el EEG o la ortesis
        fallaron. Un ensayo afectado se repite como maximo config.CAL_REPETICIONES_MAX
        veces; despues se avisa y la calibracion sigue con el siguiente."""
        for k in range(config.CAL_REPETICIONES_MAX + 1):
            self.falla = 'sin dato'                # tomar() deja aqui el motivo si falla
            dato = tomar()
            if dato is not None:
                return dato
            if k < config.CAL_REPETICIONES_MAX:
                aviso(f'    {que} afectado por una falla ({self.falla}): se repite '
                      f'({k + 1}/{config.CAL_REPETICIONES_MAX})')
        aviso(f'    AVISO: {que} descartado tras {config.CAL_REPETICIONES_MAX} repeticiones; '
              f'la calibracion sigue')
        return None

    def _decidir_secuencial(self, y, pred, umbral, n, n_max, n_min, extra_ok=True):
        """GO si el limite inferior del IC 90% de la BA ya supera el umbral; NO GO si el
        superior ya quedo abajo; si no, seguir juntando ensayos."""
        lo, hi = self.hw.intervalo_ba(y, pred)
        aviso(f'    [{n} ensayos] BA {self.hw.exactitud_balanceada(y, pred):.2f}  IC90 [{lo:.2f}, {hi:.2f}]')
        if lo >= umbral and extra_ok:
            return 'go'
        # la exactitud sigue subiendo con mas ensayos (curva de aprendizaje): solo se
        # declara NO GO temprano con bastantes datos y el intervalo claramente abajo
        if hi < umbral - 0.05 and n >= 1.5 * n_min:
            return 'nogo'
        return 'go' if n >= n_max and lo >= umbral else ('fin' if n >= n_max else 'seguir')

    def _cabeza_movida(self, t0, t1):
        """True (y deja el motivo en self.falla) si el giroscopio vio mover la cabeza entre t0 y t1."""
        giro = self.eeg.movimiento(t0, t1) if hasattr(self.eeg, 'movimiento') else None
        if giro is not None and giro > config.GIRO_ARTEFACTO_DPS:
            self.falla = f'movimiento de cabeza ({giro:.0f} grados/s)'
            return True
        return False

    def _canales_malos(self):
        """True (y deja el motivo en self.falla) si algun electrodo esta despegado ahora."""
        malos = self.eeg.lecturas()['canales']
        if malos:
            self.falla = '; '.join(f'{c} {m}' for c, m in malos.items())
        return bool(malos)

    @staticmethod
    def _ajustable(y):
        """Hay ensayos de las dos clases para ajustar con validacion cruzada."""
        return len(y) >= 4 and np.bincount(y, minlength=2).min() >= 2

    def calibrar_mi(self, orq):
        rng = np.random.default_rng()
        X, y = [], []
        pre, peso = None, config.PREENTRENADO_PESO_PROPIO
        mem = getattr(self, 'memoria', None)
        if mem is not None:                          # arranca de la sesion previa del mismo piloto
            pre, peso = mem['mi'], config.MEMORIA_PESO_NUEVO
            aviso(f"Calibracion corta de MI ({self.a.ensayos_mi} ensayos) desde la memoria: {len(pre['y'])} ensayos de la "
                  f"sesion previa, recentrados con los de hoy.")
        elif getattr(self.a, 'preentrenado', False):   # arranca del decoder de otras personas (PhysioNet)
            pre = self.hw.cargar(config.DECODER_PREENTRENADO)
            aviso(f"Calibracion de MI desde el decoder pre-entrenado ({pre['personas']} personas; {pre['origen']}).")
            if getattr(self.a, 'decoder_canales', config.DECODER_CANALES_DEFECTO) == 'mi':
                aviso('    AVISO: el decoder pre-entrenado usa los 8 canales (se entreno asi); --decoder-canales mi no aplica con '
                      '--preentrenado. Para C3/Cz/C4 solamente, calibra sin --preentrenado.')
        aviso(INSTRUCCION_CUE)
        for k in range(self.a.ensayos_mi):
            clase = 1 - y[-1] if (k % 2 and y) else int(rng.permutation([0, 1])[0])   # pares balanceados

            def tomar():
                aviso(f'[{k + 1}] preparate...')
                time.sleep(self.a.espera)
                orq.salidas.marcador(config.CUE_CERRAR if clase else config.CUE_RELAJA)
                orq.salidas.estado(**evento_cue(self.a, 1 if clase else -1))
                orq.audio_cue.sonar(1 if clase else -1)
                aviso(linea_cue(1 if clase else -1))
                time.sleep(self.a.duracion_mi)
                fin = self.eeg.ultimo_t()
                if self._canales_malos() or self._cabeza_movida(fin - config.VENTANA_MI, fin):
                    return None
                self.falla = 'EEG sin ventana fresca y continua'
                return self._ventana_mi()
            v = self._ensayo_con_reintentos(tomar, 'ensayo de MI')
            if v is not None:
                X.append(v)
                y.append(clase)
            n = k + 1
            if (n >= self.a.min_mi and n % 6 == 0 or n == self.a.ensayos_mi) and self._ajustable(y):
                self.decoder = (self.hw.DecoderIM().ajustar_desde(pre, np.array(X), np.array(y), peso=peso) if pre is not None
                                else self.hw.DecoderIM().ajustar(np.array(X), np.array(y), config.candidatos(
                                    'decoder', getattr(self.a, 'decoder_canales', config.DECODER_CANALES_DEFECTO))))
                r = self._decidir_secuencial(np.array(y), self.decoder.pred_cv,
                                             config.MI_EXACTITUD_MIN, n, self.a.ensayos_mi, self.a.min_mi)
                if r != 'seguir':
                    break
        if self.decoder is None:
            aviso('No se pudo calibrar MI: no quedaron ensayos validos.')
            registrar_no_go(orq.salidas, 2, 'no quedaron ensayos validos de MI', {'sin_ensayos': True})
            return False
        np.savez(config.RESULTADOS / f'calibracion_mi_{int(time.time())}.npz', X=np.array(X), y=np.array(y))
        self.cal_mi = (np.array(X), np.array(y))     # para la memoria de la sesion (--guardar-memoria)
        self.hw.guardar(self.decoder, 'decoder_im.pkl')
        return checkpoint(orq.salidas, 2, self.decoder.ba >= config.MI_EXACTITUD_MIN,
                          f'MI: BA {self.decoder.ba:.2f} con {len(y)} ensayos '
                          f"({'calibracion corta de largo fijo' if mem is not None else 'calibracion secuencial'}; "
                          f'canales: {self.decoder.eleccion})',
                          self.a.forzar, datos={'ba': float(self.decoder.ba)})

    def calibrar_errp(self, orq):
        rng = np.random.default_rng()

        def bloque():
            """20 ensayos: 10 cerrar y 10 abrir, con la misma tasa de error en cada direccion."""
            n_err = int(round(self.a.p_error * 10))
            b = [(obj, i < n_err) for obj in (0, 1) for i in range(10)]
            return [b[i] for i in rng.permutation(len(b))]

        plan, X, y, dirs, n = [], [], [], [], 0      # dirs: hacia donde se movio la ortesis (1 = cerrar)
        theta = [0.5]
        self.ortesis.mover(theta[0])
        while n < self.a.ensayos_errp:
            if not plan:
                plan = bloque()
            obj, err = plan.pop()
            n += 1

            def tomar():
                d = obj if not err else 1 - obj
                paso = 0.15 if d else -0.15
                if not 0.1 - 1e-9 <= theta[0] + paso <= 0.9 + 1e-9:
                    # el movimiento no cabe en el recorrido: la ortesis vuelve al centro antes de
                    # la senal. Sin movimiento no hay nada que ver y la epoca no tendria ErrP
                    theta[0] = config.PUNTO_MEDIO
                    orq.salidas.marcador(config.CENTRADO)
                    self.ortesis.mover(theta[0], config.CENTRADO_DURACION_MS)
                    time.sleep(min(self.a.espera, config.CENTRADO_DURACION_MS / 1000))
                aviso(f'[{n}] la ortesis debe {"CERRAR" if obj else "ABRIR"}: mirala')
                orq.salidas.estado(**evento_cue(self.a, 1 if obj else -1))
                orq.salidas.marcador(config.CUE_CERRAR if obj else config.CUE_RELAJA)
                orq.audio_cue.sonar(1 if obj else -1)
                time.sleep(self.a.espera)
                theta[0] = float(np.clip(theta[0] + paso, 0.1, 0.9))
                orq.salidas.paso.push_sample([float(d), 1.0 if d else -1.0, paso])
                seq, t_ack, _ = self.ortesis.mover(theta[0])
                if t_ack is None:
                    self.falla = 'la ortesis no confirmo el movimiento'
                    return None                    # sin ACK no se sabe cuando empezo el movimiento
                orq.salidas.marcador(config.m_paso_ack(seq), t_ack)
                t0, _ = self.ortesis.inicio_movimiento(seq, t_ack)    # la epoca, al inicio real
                orq.salidas.marcador(config.m_paso_inicio(seq), t0)
                e = self.eeg.epoca(t0)
                if self._canales_malos() or self._cabeza_movida(t0 + config.EPOCA_ERRP[0], t0 + config.EPOCA_ERRP[1]):
                    return None
                self.falla = 'epoca incompleta o con un corte de EEG'
                return e
            e = self._ensayo_con_reintentos(tomar, 'ensayo de ErrP')
            if e is not None:
                X.append(e)
                y.append(int(err))
                dirs.append(obj if not err else 1 - obj)
        # Todas las epocas pedidas, sin GO ni NO GO tempranos: con 40 a 60 epocas la parada
        # secuencial elegia estimados inflados por suerte (en el gemelo: 0.87 reportado contra
        # 0.69 real). El umbral se elige con validacion anidada (DetectorErrP.ajustar).
        mem, X_det, y_det = getattr(self, 'memoria', None), np.array(X), np.array(y)
        if self._ajustable(y):
            if mem is not None:                      # epocas de la sesion previa + las de hoy; el CP3, solo con las de hoy
                import memoria
                self.detector = memoria.detector_con_memoria(mem['detector'], mem['errp']['X'], mem['errp']['y'],
                                                             X_det, y_det, np.array(dirs))
                X_det, y_det = np.concatenate([mem['errp']['X'], X_det]), np.r_[mem['errp']['y'], y_det]
            else:
                self.detector = self.hw.DetectorErrP().ajustar(X_det, y_det, config.candidatos('detector'),
                                                              direccion=np.array(dirs))
            aviso('    eleccion del detector (AUC de validacion cruzada): '
                  + (', '.join(f'{n} {v:.2f}' for n, v in self.detector.puntajes.items()) or 'la de la sesion previa')
                  + f' -> {self.detector.eleccion}')
            lo, hi = self.hw.intervalo_ba(np.array(y), self.detector.pred_cv)
            aviso(f'    [{len(y)} epocas] BA {self.detector.ba:.2f}  IC90 [{lo:.2f}, {hi:.2f}]')
            pd = self.detector.por_direccion
            aviso(f"    por direccion: cerrar sens {pd['cerrar']['sens']:.2f} espec {pd['cerrar']['espec']:.2f} | "
                  f"abrir sens {pd['abrir']['sens']:.2f} espec {pd['abrir']['espec']:.2f} | dif de espec {pd['dif_espec']:.2f}"
                  + (f" (> {config.ESPEC_DIF_MAX}: aviso, no NO GO; con ~40 aciertos por direccion el azar solo da ~0.06)"
                     if pd['avisa'] else ''))
            fisher = self.hw.fisher_por_direccion(y, self.detector.pred_cv, dirs)
            aviso(f"    falsas alarmas iguales en las dos direcciones (prueba exacta de Fisher): p = {fisher['p']:.2f}"
                  + (' -> AVISO: el detector se equivoca mas hacia un lado' if fisher['avisa'] else ''))
        if self.detector is None:
            aviso('No se pudo calibrar el detector de ErrP: no quedaron epocas validas.')
            registrar_no_go(orq.salidas, 3, 'no quedaron epocas validas para el detector de ErrP', {'sin_epocas': True})
            return False
        marca = int(time.time())
        np.savez(config.RESULTADOS / f'calibracion_errp_{marca}.npz', X=np.array(X), y=np.array(y),
                 direccion=np.array(dirs))
        if not getattr(self.a, 'sin_reporte_detector', False):
            self.reporte_detector(marca)
        config.MODELOS.mkdir(exist_ok=True)
        np.savez(config.MODELOS / 'detector_errp_datos.npz', X=X_det, y=y_det)   # para co-adaptar (con las de la memoria)
        self.hw.guardar(self.detector, 'detector_errp.pkl')
        d = self.detector
        ok = d.ba >= config.BA_MIN and d.espec >= config.ESPEC_MIN
        return checkpoint(orq.salidas, 3, ok,
                          f'ErrP: sens {d.sens:.2f}, espec {d.espec:.2f}, BA {d.ba:.2f} con {len(y)} epocas '
                          f'({d.eleccion})',
                          self.a.forzar, datos={'ba': float(d.ba), 'espec': float(d.espec)})

    def reporte_detector(self, marca):
        """Figura del detector al final de CAL_ERRP (reporte_detector.py): confiabilidad, ROC, umbral, sens, espec y
        falsos positivos. Nunca detiene la calibracion."""
        import reporte_detector
        ruta, r = reporte_detector.desde_detector(self.detector, config.RESULTADOS / f'detector_errp_{marca}.png')
        if ruta is None:
            aviso(f'    (sin figura del detector: {r})')
        else:
            aviso(f"    figura del detector: {ruta} (umbral {r['umbral']:.2f}, sens {r['sens']:.2f}, espec {r['espec']:.2f}, "
                  f"falsos positivos {r['fp']} de {r['neg']}, AUC {r['auc']:.2f})")

    def preparar(self, orq):
        if not self.a.saltar_calibracion and falta_estimulo_visible(
                getattr(self.a, 'ortesis_sim', False), getattr(self.a, 'mano_virtual', False),
                getattr(getattr(self, 'eeg', None), 'origen', ''), getattr(self.a, 'permitir_sin_estimulo', False)):
            aviso('  La calibracion de ErrP no tendria movimiento visible: ortesis simulada, sin --mano-virtual y '
                  'el EEG no es del gemelo. Se detiene ANTES de calibrar (no se pierde tiempo del piloto).')
            registrar_no_go(orq.salidas, 3, 'sin movimiento visible para el ErrP (ortesis simulada sin --mano-virtual)',
                            {'sin_estimulo': True})
            return None
        if not self.revisar(orq):
            return None
        if getattr(self.a, 'desde_sesion', None):    # memoria de una sesion previa del mismo piloto
            import memoria
            self.memoria = memoria.cargar(self.a.desde_sesion)
            aviso(memoria.texto(self.memoria))
            # calibraciones cortas y de largo fijo: sin parada temprana no hay estimado inflado por suerte
            self.a.ensayos_mi = self.a.min_mi = self.a.memoria_mi
            self.a.ensayos_errp = self.a.memoria_errp
        if self.a.saltar_calibracion:
            self.decoder = self.hw.cargar('decoder_im.pkl')
            self.detector = self.hw.cargar('detector_errp.pkl')
            aviso(f'Modelos cargados ({texto_edad_modelos()}): MI BA {self.decoder.ba:.2f}, '
                  f'ErrP sens {self.detector.sens:.2f} espec {self.detector.espec:.2f}')
        elif getattr(self.a, 'solo_errp', False):    # el decoder ya esta: se repite solo ErrP
            self.decoder = self.hw.cargar('decoder_im.pkl')
            aviso(f'Decoder de MI cargado (BA {self.decoder.ba:.2f}); se repite solo la calibracion de ErrP.')
            orq.fsm.ir_a('CAL_MI')
            orq.fsm.ir_a('CAL_ERRP')
            if not self.calibrar_errp(orq):
                return None
        else:
            orq.fsm.ir_a('CAL_MI')
            if not self.calibrar_mi(orq):
                return None
            orq.fsm.ir_a('CAL_ERRP')
            if not self.calibrar_errp(orq):
                return None
        if getattr(self.a, 'control_reposo', False):
            self.control_reposo(orq)
        self.preparar_coadaptacion(orq)
        sens = float(np.clip(self.detector.sens, 0.51, 0.99))
        espec = float(np.clip(self.detector.espec, 0.51, 0.99))
        return {'w0': self.decoder.w0, 'c0': self.decoder.c0, 'sens': sens, 'espec': espec,
                'salida': 'calibrada', 'p_error_cal': self.detector.p_error_cal,
                'umbral': self.detector.umbral}

    # ---------------- control de reposo ----------------
    def control_reposo(self, orq):
        """El bloque sham de jusren (bloque_sham.py: con el piloto sin imaginar nada la ortesis se mueve
        sola y p(t) del decoder no debe seguirla), corrido aqui tras calibrar, sin parar y volver a
        arrancar la sesion. No recentra el decoder ni cambia el estado; solo avisa."""
        import bloque_sham
        aviso(f'Control de reposo ({config.SHAM_PASOS} movimientos): NO imagines nada. Mira la ortesis con la mente en blanco.')
        orq.salidas.marcador(config.CONTROL_REPOSO)
        filas, r = bloque_sham.correr(self.eeg, self.ortesis, self.decoder, salida=aviso)
        aviso('  ' + r['texto'])
        orq.salidas.estado(tipo='control_reposo', **{k: v for k, v in r.items() if k != 'ic'}, ic=list(r['ic']))
        self.reposo = dict(r, filas=filas)
        return r

    # ---------------- detector co-adaptativo ----------------
    def preparar_coadaptacion(self, orq):
        """Con los datos de calibracion, el detector sigue aprendiendo en el lazo."""
        ruta = config.MODELOS / 'detector_errp_datos.npz'
        self.coadapta = None
        if getattr(self.a, 'sin_coadaptativo', False):
            aviso('  (detector co-adaptativo apagado con --sin-coadaptativo: el detector no cambia en el lazo)')
            return
        if not ruta.exists():
            aviso('  (sin datos de calibracion del detector guardados: no se co-adapta)')
            return
        d = np.load(ruta)
        self.coadapta = self.hw.DetectorCoadaptativo(self.detector, d['X'], d['y'], config.COADAPTAR_CADA,
                                                     config.COADAPTAR_PRUEBA, al_cambiar=orq.detector_cambiado)

    # ---------------- persistencia ----------------
    def datos_memoria(self):
        """Lo que esta sesion deja para la siguiente del mismo piloto (memoria.construir): modelos como
        terminaron, los ensayos de MI (los de hoy mas los que traia la memoria) y las epocas de ErrP con
        etiqueta (calibracion y, si hubo co-adaptacion, las del lazo)."""
        import memoria
        co = getattr(self, 'coadapta', None)
        if co is not None:
            X, y = np.array(co._X), np.array(co._y)
        else:
            d = np.load(config.MODELOS / 'detector_errp_datos.npz')
            X, y = d['X'], d['y']
        previa = getattr(self, 'memoria', None)
        X_mi, y_mi = getattr(self, 'cal_mi', None) or memoria.ensayos_del_decoder(self.decoder)[:2]   # sin calibrar hoy: los guardados
        return {'decoder': self.decoder, 'detector': self.detector, 'X_errp': X, 'y_errp': y,
                'mi': memoria.mi_de_sesion(X_mi, y_mi, previa['mi'] if previa else None)}

    def instantanea(self):
        return {'seq': self.ortesis.seq, 'M': np.asarray(self.decoder.M).tolist()}

    def restaurar(self, d):
        """Sesion reanudada: modelos guardados, el centro del recentrado donde iba y seq continuo."""
        self.decoder = self.hw.cargar('decoder_im.pkl')
        self.detector = self.hw.cargar('detector_errp.pkl')
        self.decoder.M = np.array(d['M'])
        self.ortesis.seq = d['seq']
        self.coadapta = None                      # se rearma en Orquestador.preparar

    # ---------------- salud ----------------
    def reloj(self):
        return local_clock()

    def esperar(self, dt):
        time.sleep(dt)

    def fin_paso(self):
        pass

    def lecturas(self):
        eeg = self.eeg.lecturas()
        return {'eeg': eeg, 'reloj_ms': eeg['reloj_ms'], 'ortesis': self.ortesis.lecturas()}

    def posicion_segura(self):
        return self.ortesis.mover(config.POSICION_SEGURA, config.PAUSA_DURACION_MS)

    # ---------------- lazo ----------------
    def cue(self, meta):
        aviso(linea_cue(meta))
        time.sleep(config.VENTANA_MI + config.ESPERA_PRIMER_PASO_S)   # la ventana ya en estado estable

    def phi(self, meta):
        v = self._ventana_mi()
        if v is None:
            return None
        fin = self.eeg.ultimo_t()
        # con la cabeza en movimiento se decide igual (sin pausa), pero no se recentra el decoder
        # y el paso queda como artefacto (ver errp)
        self.mov_mi = self._cabeza_movida(fin - config.VENTANA_MI, fin)
        return self.decoder.phi(v, actualizar_centro=not self.mov_mi)

    def mover(self, fraccion):
        return self.ortesis.mover(fraccion)

    def nervio(self, p):
        """Nivel del nervio de luz de la ortesis (p' del agente), si la ortesis lo tiene (Wi-Fi)."""
        if hasattr(self.ortesis, 'set_p'):
            self.ortesis.set_p(p)

    def destello(self):
        """Destello rojo de la ortesis cuando el detector marca un ErrP, si la ortesis lo tiene (Wi-Fi)."""
        if hasattr(self.ortesis, 'errp'):
            self.ortesis.errp()

    def centrar(self, angulo):
        """Lleva la ortesis al punto medio antes del cue. No es un paso: sin epoca de ErrP."""
        self.ortesis.mover(angulo, config.CENTRADO_DURACION_MS)

    def aviso_ajeno(self, meta):
        aviso('    >>> AUTOMATICO: la ortesis se mueve sola, solo observala')
        time.sleep(config.AVISO_AJENO_S)

    def n1(self, seq, t0, ajeno, art=None):
        """Amplitud de la N1 visual del movimiento (Tarea 2), o '' si la epoca no sirve."""
        e = self.eeg.epoca(t0)
        if e is None:
            return ''
        if art is None:
            art = self.detector.artefacto(e) or \
                self._cabeza_movida(t0 + config.EPOCA_ERRP[0], t0 + config.EPOCA_ERRP[1])
        return '' if art else round(emb.amplitud_n1(e, self.eeg.fs), 3)

    def inicio(self, seq, t_ack):
        """Inicio real del movimiento (telemetria) o, si no hay, ACK + latencia mecanica media."""
        return self.ortesis.inicio_movimiento(seq, t_ack)

    def sin_movimiento(self):
        """La ortesis no se movio: no hay epoca que esperar, pero el paso dura lo mismo (asi la
        ventana de MI del paso siguiente no es la misma que la de este)."""
        time.sleep(config.EPOCA_ERRP[1])

    def errp(self, seq, t_ack, erroneo, delta):
        e = self.eeg.epoca(t_ack)
        if e is None:
            return float('nan'), True, 'epoca_invalida'
        p, art = self.detector.p_error(e), self.detector.artefacto(e)
        art = art or getattr(self, 'mov_mi', False) or \
            self._cabeza_movida(t_ack + config.EPOCA_ERRP[0], t_ack + config.EPOCA_ERRP[1])
        if getattr(self, 'coadapta', None) is not None:
            self.coadapta.observar(e, erroneo, p, art)   # puntuada antes de entrenar con ella
            self.detector = self.coadapta.actual
        return p, art, ''

    def cerrar(self):
        self.ortesis.cerrar()
        self.eeg.cerrar()
        if getattr(self, 'coadapta', None) is not None:
            self.coadapta.esperar(timeout=10.0)      # un re-entrenamiento colgado no impide cerrar


# ======================================================================
class Orquestador:
    def __init__(self, backend, a, inst=None):
        """inst: instantanea de una sesion a reanudar (cargar_instantanea()), o None."""
        self.b, self.a, self.inst = backend, a, inst
        self.salidas = Salidas()
        # senal auditiva opcional (--cue-audio); solo con el casco, nunca en el simulador
        self.audio_cue = cue.Audio(audio_activo(a), avisar=aviso)
        if getattr(a, 'mano_virtual', False):
            espejar_ortesis(backend, self.salidas)
        time.sleep(0.5)                              # dar tiempo a que LabRecorder/tablero se conecten
        self.fsm = MaquinaEstados(self.salidas, inst['estado'] if inst else None)
        self.angulo, self.filas, self.desplazamiento = 0.5, [], 0.0
        self.t_perturbacion = self.beta_pre = None
        self.prog = None                             # progreso del bloque en curso (va en la instantanea)
        self.lista = False                           # True cuando ya hay agente (preparar() dio GO)
        self.vigilante = Vigilante()
        self.avisos_salud = []                       # lo que se dijo en consola sobre la salud
        self.excluidos, self.error_post = {}, None   # los llena evaluar()
        self.sin_movimiento = 0                      # pasos que no movieron la ortesis (lo llena evaluar())
        # control causal (--sham): orden de los bloques, cual va y donde se perturbo cada uno
        self.sham, self.senal_sham, self.comparacion_sham = None, None, None
        # co-investigador entre bloques (--coinvestigador): parametros ajustados con aprobacion humana
        self.ajustes, self.cliente_ia, self.al_proponer = {}, False, None
        if getattr(a, 'sham', False):
            orden = a.sham_orden.split('-') if a.sham_orden else random.SystemRandom().sample(config.BLOQUES_SHAM, 2)
            self.sham = {'orden': orden, 'fuente': a.sham_fuente, 'actual': None, 'bloques': {}}
        # Tarea 2 (EXPLORATORIO): N1 de los movimientos propios y ajenos -> IIC
        self.embodiment = emb.IndiceEmbodiment(semilla=a.semilla)
        self.iic, self.con_ajenos = self.embodiment.estimar(), False
        config.RESULTADOS.mkdir(exist_ok=True)
        if inst is not None:                         # mismo CSV, en modo anadir
            self.ruta_csv = Path(inst['ruta_csv'])
            self.filas = recuperar_csv(self.ruta_csv, inst['paso'])
            for k, f in enumerate(self.filas):       # el IIC se rehace con las N1 del CSV
                self.embodiment.observar(k, f['n1_uv'], f['ajeno'] == 1, f['error_verdadero'] == 0)
            self.iic = self.embodiment.estimar()
            self.f_csv = open(self.ruta_csv, 'a', newline='')
            self.csv = csv.DictWriter(self.f_csv, fieldnames=config.COLUMNAS_CSV)
            self.salidas.registrar_en(self.ruta_csv.with_name(self.ruta_csv.stem + config.SUFIJO_ESTADO))
            return
        base = datetime.now().strftime(f'sesion_{a.backend}_%Y%m%d_%H%M%S')
        self.ruta_csv, k = config.RESULTADOS / f'{base}.csv', 1
        while self.ruta_csv.exists():                # dos sesiones en el mismo segundo no se pisan
            k += 1
            self.ruta_csv = config.RESULTADOS / f'{base}_{k}.csv'
        self.f_csv = open(self.ruta_csv, 'w', newline='')
        self.csv = csv.DictWriter(self.f_csv, fieldnames=config.COLUMNAS_CSV)
        self.csv.writeheader()
        self.salidas.registrar_en(self.ruta_csv.with_name(self.ruta_csv.stem + config.SUFIJO_ESTADO))

    def preparar(self):
        inst = self.inst
        if inst is not None:                         # sesion reanudada: nada de calibrar
            p = inst['preparacion']
            self.b.restaurar(inst['backend'])
        else:
            p = self.b.preparar(self)
            if p is None:
                return False
        self.preparacion = {k: (np.asarray(v, dtype=float).tolist() if k == 'w0' else v) for k, v in p.items()}
        cfg = ConfigAgente(modo=self.a.modo, sens=p['sens'], espec=p['espec'], eta_beta=self.a.eta,
                           salida_detector=p['salida'], p_error_calibracion=p['p_error_cal'],
                           umbral_detector=p['umbral'],   # el mismo con que se cuentan sens/espec vivas
                           usar_sesgo=not self.a.sin_sesgo)
        self.agente = AgenteErrP(p['w0'], p['c0'], cfg)
        self.umbral_errp = p['umbral']
        self.confianza = ConfianzaDetector(p['sens'], p['espec'])
        aviso(f"Agente '{self.a.modo}' listo (detector sens {p['sens']:.2f}, espec {p['espec']:.2f}, "
              f"salida {p['salida']}).")
        if hasattr(self.b, 'activar_caos'):
            self.b.activar_caos('lazo')
        self.lista = True
        if inst is None:
            mem = getattr(self.b, 'memoria', None)
            if mem is not None:                      # --desde-sesion: el agente parte de lo que ya sabia
                import memoria
                beta = memoria.beta_inicial(mem, cfg.beta_max)
                if beta is not None:
                    self.agente.beta = beta
                    aviso(f'  agente: beta arranca en {beta:+.2f} (la de antes de la perturbacion de la sesion previa)')
            self.fsm.ir_a('LAZO_ESTATICO')
            return True
        self.agente.desde_dict(inst['agente'])
        self.confianza.desde_dict(inst['confianza'])
        self.angulo, self.desplazamiento = inst['angulo'], inst['desplazamiento']
        self.t_perturbacion, self.beta_pre, self.prog = inst['t_perturbacion'], inst['beta_pre'], inst['prog']
        self.sham = inst.get('sham')
        self.ajustes = inst.get('ajustes', {})
        for param, valor in self.ajustes.items():        # lo que una persona aprobo antes del cierre
            setattr(self.agente.cfg, param, valor)
        if inst.get('senal_sham'):
            self.senal_sham = SenalSham(self.sham['fuente']).desde_dict(inst['senal_sham'])
        aviso(f"Sesion REANUDADA en el paso {inst['paso']} ({self.fsm.estado}), beta {self.agente.beta:+.3f}. "
              f"CSV: {self.ruta_csv}")
        return True

    def detector_cambiado(self, det):
        """El detector co-adaptativo cambio de modelo: umbral, agente y ConfianzaDetector se
        actualizan juntos para seguir siendo coherentes con el modelo vigente."""
        sens, espec = float(np.clip(det.sens, 0.51, 0.99)), float(np.clip(det.espec, 0.51, 0.99))
        self.umbral_errp = self.agente.cfg.umbral_detector = det.umbral
        self.agente.cfg.sens, self.agente.cfg.espec = sens, espec
        self.agente.cfg.p_error_calibracion = det.p_error_cal
        self.confianza.rebase(sens, espec)
        version = self.b.coadapta.version
        self.salidas.marcador(config.m_detector(version))
        aviso(f'  [detector] modelo v{version} (en sombra: sens {det.sens:.2f}, espec {det.espec:.2f})')

    # ---------------- persistencia ----------------
    def instantanea(self, terminada=False):
        """Todo lo necesario para continuar la sesion exactamente donde va."""
        return {'version': 1, 'terminada': terminada, 'args': dict(vars(self.a)),
                'paso': len(self.filas), 'ruta_csv': str(self.ruta_csv), 'estado': self.fsm.estado,
                'angulo': self.angulo, 'desplazamiento': self.desplazamiento,
                't_perturbacion': self.t_perturbacion, 'beta_pre': self.beta_pre, 'prog': self.prog,
                'agente': self.agente.a_dict(), 'confianza': self.confianza.a_dict(),
                'preparacion': self.preparacion, 'backend': self.b.instantanea(), 'sham': self.sham,
                'senal_sham': self.senal_sham.a_dict() if self.senal_sham else None, 'ajustes': self.ajustes}

    def guardar(self, terminada=False):
        guardar_instantanea(config.ESTADO_SESION_JSON, self.instantanea(terminada))

    def guardar_memoria(self):
        """--guardar-memoria: deja junto al CSV lo que la siguiente sesion del mismo piloto puede reusar
        (memoria.py). Del agente, la beta de ANTES de la perturbacion: la final incluye la correccion de
        una perturbacion artificial que la sesion siguiente no tendra. Nunca lanza."""
        if not hasattr(self.b, 'datos_memoria'):
            return aviso('  (--guardar-memoria solo aplica al backend real: el simulador no tiene modelos)')
        try:
            import memoria
            beta = None if self.sham else (self.beta_pre if self.beta_pre is not None else self.agente.beta)
            ruta = memoria.guardar(self.ruta_csv, memoria.construir(
                **self.b.datos_memoria(), agente=self.agente.a_dict(), confianza=self.confianza.a_dict(),
                beta_sin_perturbar=beta, origen=self.ruta_csv.name))
            aviso(f'  Memoria de la sesion: {ruta}  (la siguiente del MISMO piloto: --desde-sesion con esa ruta)')
        except Exception as e:
            aviso(f'  AVISO: no se pudo guardar la memoria de la sesion ({type(e).__name__}: {e})')

    # ---------------- salud y pausa segura ----------------
    def revisar_salud(self):
        """Lee a los subsistemas, publica cada cambio de semaforo (marcador, consola y
        flujo Estado) y devuelve el motivo de pausa: None, 'eeg', 'canal' u 'ortesis'."""
        l = self.b.lecturas()
        cambios = self.vigilante.actualizar(
            self.b.reloj(), eeg=l['eeg'], ortesis=l['ortesis'], reloj_ms=l['reloj_ms'],
            detector={'fiabilidad': self.confianza.fiabilidad_bruta, 'congelado': self.confianza.congelado,
                      'epocas': self.confianza.n_validas}, alfa=l['eeg'].get('alfa'))
        for sub, color in cambios:
            self.salidas.marcador(config.m_salud(sub, color))
            detalle = self.vigilante.detalle[sub]
            txt = f'  [salud] {sub}: {color}' + (f' ({detalle})' if detalle else '')
            aviso(txt)
            self.avisos_salud.append(txt)
        if cambios:
            self.publicar_salud()
        return self.vigilante.motivo_pausa()

    def publicar_salud(self, motivo=None):
        self.salidas.estado(tipo='salud', estado=self.fsm.estado, colores=self.vigilante.colores,
                            detalle=self.vigilante.detalle, motivo=motivo, escalon=self.vigilante.escalon())

    def pausa_segura(self, motivo):
        """Protege al piloto y espera a que la salud vuelva. El agente no aprende aqui."""
        previo = self.fsm.estado
        self.fsm.ir_a('PAUSA_SEGURA')
        detalle = (self.vigilante.detalle['ortesis' if motivo == 'ortesis' else 'eeg']
                   or 'no hay ventana de EEG fresca y continua')
        txt = f'  [PAUSA SEGURA] motivo: {motivo} ({detalle}). El agente no aprende; la sesion sigue viva.'
        aviso(txt)
        self.avisos_salud.append(txt)
        seq = ''
        if motivo != 'ortesis':                      # con la ortesis perdida no hay a quien mover
            seq, _, _ = self.b.posicion_segura()
            self.angulo = config.POSICION_SEGURA
        self.registrar_fila(seq=seq, excluido=f'pausa:{motivo}')
        self.publicar_salud(motivo)
        t_aviso = t_sondeo = self.b.reloj()
        while True:
            self.b.esperar(0.1)
            self.revisar_salud()
            t = self.b.reloj()
            if self.vigilante.colores['ortesis'] != config.VERDE and t - t_sondeo >= 1.0:
                self.b.posicion_segura()             # sondeo: confirma que la ortesis responde
                self.angulo, t_sondeo = config.POSICION_SEGURA, t
            if self.vigilante.listo_para_reanudar(t):
                break
            if t - t_aviso >= 5.0:
                sigue = self.vigilante.motivo_pausa()
                donde = self.vigilante.detalle['ortesis' if sigue == 'ortesis' else 'eeg']
                aviso(f'  [PAUSA SEGURA] sigue: {sigue} ({donde})' if sigue
                      else '  [PAUSA SEGURA] salud recuperada: esperando VERDE continuo')
                self.publicar_salud(sigue or motivo)
                t_aviso = t
        aviso(f'  [PAUSA SEGURA] {config.SALUD["verde_para_reanudar_s"]:.0f} s de salud en VERDE: '
              f'se reanuda {previo}')
        self.fsm.ir_a(previo)
        self.publicar_salud()

    # ---------------- registro ----------------
    def registrar_fila(self, **campos):
        """Escribe una fila del CSV con el esquema del contrato (lo que falte queda vacio)."""
        fila = {c: '' for c in config.COLUMNAS_CSV}
        fila.update(t_iso=datetime.now().isoformat(timespec='milliseconds'),
                    t_lsl=round(local_clock(), 4), estado=self.fsm.estado, bloque=self._bloque_sham() or '',
                    angulo=round(self.angulo, 3), beta=round(self.agente.beta, 4),
                    varianza_beta=round(self.agente.var, 4), salud=self.vigilante.codigo())
        fila.update(campos)
        self.csv.writerow(fila)
        self.f_csv.flush()
        self.filas.append(fila)
        return fila

    # ---------------- un paso ----------------
    def paso(self, meta, aprender):
        """Un paso del lazo. Devuelve False, sin decidir ni mover, si no hay EEG valido."""
        t0 = time.perf_counter()
        phi = self.b.phi(meta)
        if phi is None:
            return False
        dec = self.agente.decidir(phi, self.desplazamiento)
        self.salidas.publicar_paso(dec)
        antes = self.angulo
        self.angulo = float(np.clip(antes + dec.delta, 0, 1))
        # en el tope la ortesis no se mueve (o menos de lo que se percibe): nadie ve nada
        quieto = config.IGNORAR_SIN_MOVIMIENTO and abs(self.angulo - antes) < config.PASO_VISIBLE - 1e-9
        self.b.nervio(dec.p_prima)                   # el nervio de luz sube con p' (viaja con la orden y en los latidos)
        seq, t_ack, lat = self.b.mover(self.angulo)
        erroneo = dec.direccion != meta

        alineacion, n1 = '', ''
        if t_ack is None:                            # sin ACK no hay instante del movimiento: sin epoca
            p_errp, art, excluido, t_ack = float('nan'), True, 'sin_ack', local_clock()
        elif quieto:                                 # sin movimiento visible no hay ErrP que leer:
            self.salidas.marcador(config.m_paso_quieto(seq), t_ack)   # ni epoca, ni N1, ni aprendizaje
            p_errp, art, excluido, alineacion = float('nan'), True, '', config.SIN_MOVIMIENTO
            self.b.sin_movimiento()
        else:
            self.salidas.marcador(config.m_paso_ack(seq), t_ack)   # estampado a la hora del ACK
            t_ini, alineacion = self.b.inicio(seq, t_ack)           # la epoca, al inicio real del movimiento
            if alineacion != 'ack':
                self.salidas.marcador(config.m_paso_inicio(seq), t_ini)
            p_errp, art, excluido = self.b.errp(seq, t_ini, erroneo, dec.delta)
            if self.con_ajenos and not excluido:     # Tarea 2: la N1 del movimiento propio
                n1 = self.b.n1(seq, t_ini, False, art)
                self.embodiment.observar(len(self.filas), n1, ajeno=False, correcto=not erroneo)
        self.iic = self.embodiment.estimar(con_ic=False) | {'ic': self.iic['ic']}
        valido = not excluido
        detectado = bool(np.isfinite(p_errp) and p_errp > self.umbral_errp)
        if detectado and not art:                    # una epoca con artefacto no cuenta como ErrP: sin destello
            self.b.destello()
        fiab = self.confianza(erroneo, detectado, valido and not art)
        sens_v, espec_v = self.confianza.vivo()
        # escalon 2: con el reloj en ROJO la epoca puede estar desalineada; no se aprende de ella
        aprende = aprender and valido and self.vigilante.colores['reloj'] != config.ROJO
        # P_hat se calcula con la fiabilidad real del detector; el peso decide si se aprende
        sham = self._bloque_sham() == 'sham'
        if sham:
            # control causal: el agente aprende a toda velocidad (fiabilidad fija en la calibrada, sin
            # congelar) de una senal que no dice nada de este paso. La confianza sigue midiendo al detector
            fiab, sin_epoca = 1.0, art or not valido
            p_ag, s_ag, e_ag = (float('nan'), sens_v, espec_v) if sin_epoca else self.senal_sham(p_errp, self.agente.cfg)
            info = self.agente.actualizar(p_ag, sin_epoca, 1.0, s_ag, e_ag, peso=1.0 if aprende else 0.0)
        else:
            info = self.agente.actualizar(p_errp, art or not valido, self.confianza.fiabilidad_bruta, sens_v, espec_v,
                                          peso=fiab if aprende else 0.0)
        congelado = self.confianza.congelado and not sham

        if self.fsm.estado in ('LAZO_ADAPTATIVO', 'APRENDIZAJE_CONGELADO'):
            if congelado and self.fsm.estado == 'LAZO_ADAPTATIVO':
                self.fsm.ir_a('APRENDIZAJE_CONGELADO')
            elif not congelado and self.fsm.estado == 'APRENDIZAJE_CONGELADO':
                self.fsm.ir_a('LAZO_ADAPTATIVO')

        P_hat = info['P_hat']
        fila = self.registrar_fila(
            t_lsl=round(t_ack, 4), seq=seq, meta=meta, p_prima=round(dec.p_prima, 4),
            direccion=dec.direccion, delta=round(dec.delta, 3),
            P_hat='' if not np.isfinite(P_hat) else round(P_hat, 4), artefacto=int(art),
            fiabilidad=round(fiab, 3), beta=round(info['beta'], 4),
            varianza_beta=round(info['varianza'], 4), sens_viva=round(sens_v, 3),
            espec_viva=round(espec_v, 3), cambio=info['cambio'], explorando=int(dec.explorando),
            error_verdadero=int(erroneo), error_sombra=int(dec.direccion_sombra != meta),
            latencia_ack_ms='' if not np.isfinite(lat) else round(lat, 2), excluido=excluido,
            alineacion=alineacion, ajeno=0, n1_uv=n1, iic=self._iic_csv())
        self.salidas.estado(
            tipo='paso', paso=len(self.filas), estado=self.fsm.estado, meta=meta,
            angulo=self.angulo, p_crudo=float(sigmoide(dec.z)), b=self.agente.umbral_b,
            p_prima=dec.p_prima, P_hat=None if not np.isfinite(P_hat) else P_hat,
            error=int(erroneo), error_sombra=fila['error_sombra'], beta=info['beta'],
            sd_beta=float(np.sqrt(info['varianza'])), youden=self.confianza.youden,
            fiabilidad=fiab, congelado=congelado, cambio=info['cambio'],
            latencia_ms=None if not np.isfinite(lat) else lat,
            perturbado=self.desplazamiento != 0, salud=self.vigilante.colores, excluido=excluido,
            ajeno=False, iic=self.iic, bloque=self._letra_sham(),
            detectado=detectado if np.isfinite(p_errp) else None, alfa=self.vigilante.alfa_rel)

        self.b.fin_paso()
        espera = self.a.ciclo - (time.perf_counter() - t0)
        if espera > 0:
            time.sleep(espera)
        return True

    # ---------------- control causal (--sham) ----------------
    def _bloque_sham(self):
        """'real' o 'sham' si va uno de los dos bloques del control causal; si no, None."""
        return self.sham['actual'] if self.sham else None

    def _letra_sham(self, nombre=None):
        """Como se le dice al bloque mientras dura el ciego: 'A' el primero, 'B' el segundo."""
        nombre = nombre or self._bloque_sham()
        return 'AB'[self.sham['orden'].index(nombre)] if nombre else None

    def bloque_sham(self, nombre, n_pasos):
        """Un bloque del control causal ('real' o 'sham'): arranca con el agente reiniciado (beta,
        varianza y prior) y sin perturbacion, y recibe la suya en el paso SHAM_ERRP_PERTURBAR_EN.
        Sin movimientos ajenos. La consola y el tablero solo dicen 'A' o 'B': el piloto no sabe cual es."""
        if self.prog is None or self.prog['bloque'] != nombre:      # bloque nuevo (no reanudado)
            self.agente.reiniciar()
            self.desplazamiento = 0.0
            self.senal_sham = SenalSham(self.sham['fuente'], self.a.semilla) if nombre == 'sham' else None
            self.sham['bloques'][nombre] = {'inicio': len(self.filas), 't_perturbacion': None, 'beta_pre': None}
            self.salidas.marcador(config.m_bloque(nombre))
        self.sham['actual'] = nombre
        aviso(f'Bloque {self._letra_sham()} del control causal ({n_pasos} pasos)...')
        self.salidas.estado(tipo='bloque_sham', letra=self._letra_sham(), nombre=nombre, pasos=n_pasos,
                            fuente=self.sham['fuente'])
        self.bloque(nombre, n_pasos, aprender=True, perturbar_en=config.SHAM_ERRP_PERTURBAR_EN)
        self.sham['actual'] = None

    # ---------------- co-investigador entre bloques (--coinvestigador) ----------------
    def coinvestigador(self, bloque, ultimo=False):
        """Al terminar un bloque: resumen agregado -> propuesta (de Claude, o de las reglas si no hay
        API) -> validacion contra los rangos seguros -> el operador aprueba o rechaza en el tablero
        (o con copiloto.py --decidir) -> efecto. Todo queda en sesion_..._propuestas.jsonl. Sin una
        aprobacion nada cambia. Corre entre bloques, nunca dentro de un paso, y nunca lanza.
        Devuelve False si la sesion debe terminar aqui (se aprobo recalibrar)."""
        if not getattr(self.a, 'coinvestigador', False):
            return True
        import copiloto                              # solo aqui: el lazo no importa nada de la IA
        import ia
        try:
            cfg = self.agente.cfg
            resumen = copiloto.resumen_para_propuesta(copiloto.Sesion(self.ruta_csv), bloque)
            resumen.update(paso_visible=cfg.paso_visible, paso_max=cfg.paso_max, ganancia=cfg.ganancia,
                           ajenos_cada=self.a.ajenos_cada, ultimo_bloque=ultimo)
            if self.sham and bloque in config.BLOQUES_SHAM:      # ciego: ni la API ni el tablero saben cual es
                resumen['bloque'] = f'bloque {self._letra_sham(bloque)}'
            if self.cliente_ia is False:
                self.cliente_ia = ia.cliente(config.COINVESTIGADOR_API_S, reintentos=0)    # el tiempo es un tope, no el doble
            p = copiloto.proponer_y_registrar(self.ruta_csv, resumen, f"tras:{resumen['bloque']}", self.cliente_ia)
        except Exception as e:
            aviso(f'  [co-investigador] no pudo proponer ({type(e).__name__}: {e}); la sesion sigue igual')
            return True
        prop, espera = p['propuesta'], 0.0 if ultimo or not p['valida'] else self.a.coinvestigador_espera
        aviso(f"  [co-investigador, {p['origen']}] tras {resumen['bloque']}: {prop['accion']}"
              + (f" {prop['parametro']} = {prop['valor']}" if prop['valor'] is not None else '')
              + f". {prop['justificacion']}" + ('' if p['valida'] else f" (INVALIDA: {p['motivo']})"))
        self.salidas.estado(tipo='propuesta', id=p['id'], csv=self.ruta_csv.name, bloque=resumen['bloque'],
                            propuesta=prop, origen=p['origen'], valida=p['valida'], espera_s=espera)
        if self.al_proponer is not None:
            self.al_proponer(p)
        if not p['valida']:
            return True
        if ultimo:
            aviso('    era el ultimo bloque: queda registrada, sin efecto en esta sesion')
            return True
        aviso(f'    esperando la decision del operador (tablero, o copiloto.py --decidir) hasta {espera:.0f} s...')
        decision, t_fin = None, time.time() + espera
        while decision is None:
            decision = next((l['decision'] for l in copiloto.leer_propuestas(self.ruta_csv)
                             if l.get('registro') == 'decision' and l['id'] == p['id']), None)
            if decision is None:
                if time.time() >= t_fin:
                    break
                time.sleep(0.2)
        sigue = True
        if decision is None:
            decision, efecto = 'sin_decision', 'nadie decidio a tiempo: nada cambio'
            copiloto.registrar(self.ruta_csv, registro='decision', id=p['id'], decision=decision, por='tiempo agotado')
        elif decision == 'aprobada':
            efecto, sigue = self._aplicar(prop, bloque)
        else:
            efecto = 'rechazada: nada cambio'
        copiloto.registrar(self.ruta_csv, registro='efecto', id=p['id'], efecto=efecto)
        aviso(f'    decision: {decision}. Efecto: {efecto}')
        self.salidas.estado(tipo='decision', id=p['id'], decision=decision, efecto=efecto)
        return sigue

    def _aplicar(self, prop, bloque):
        """Aplica una propuesta APROBADA por una persona. Devuelve (efecto, la sesion sigue)."""
        accion, param, valor = prop['accion'], prop['parametro'], prop['valor']
        if accion == 'continuar':
            return 'sin cambios', True
        if accion == 'recalibrar':
            return 'la sesion termina aqui; para recalibrar el detector, el mismo comando con --solo-errp', False
        if accion == 'pausa':
            self.b.posicion_segura()
            self.angulo = config.POSICION_SEGURA
            self.b.esperar(float(valor))
            return f'pausa de {valor:.0f} s con la ortesis abierta', True
        if self.sham and bloque in config.BLOQUES_SHAM:
            return 'no aplicado: cambiaria las condiciones entre los dos bloques del control causal', True
        if param == 'ajenos_cada':
            antes, self.a.ajenos_cada = self.a.ajenos_cada, int(valor)
            return f'ajenos_cada: {antes} -> {int(valor)}', True
        cfg = self.agente.cfg
        limites = {'paso_visible': cfg.paso_visible, 'paso_max': cfg.paso_max, param: float(valor)}
        if limites['paso_visible'] > limites['paso_max']:
            return 'no aplicado: el paso visible quedaria mayor que el paso maximo', True
        antes = getattr(cfg, param)
        setattr(cfg, param, float(valor))
        self.ajustes[param] = float(valor)
        return f'{param}: {antes} -> {float(valor)}', True

    def _iic_csv(self):
        return '' if self.iic['iic'] is None else round(self.iic['iic'], 3)

    def paso_ajeno(self, meta):
        """Movimiento ajeno (Tarea 2, EXPLORATORIO): la pantalla lo anuncia y la ortesis se mueve
        sola hacia la meta. No lo decide el decoder: el agente, la confianza del detector y el
        detector co-adaptativo no aprenden de el, y queda fuera del analisis del lazo. Su N1
        entra al IIC. Devuelve True (no necesita una ventana de EEG para moverse)."""
        t0 = time.perf_counter()
        self.salidas.marcador(config.AVISO_AJENO)
        self.salidas.estado(tipo='aviso_ajeno', meta=meta)
        self.b.aviso_ajeno(meta)
        antes = self.angulo
        self.angulo = float(np.clip(self.angulo + meta * config.PASO_AJENO, 0, 1))
        seq, t_ack, lat = self.b.mover(self.angulo)
        alineacion, n1 = '', ''
        if t_ack is None:
            t_ack = local_clock()
        else:
            self.salidas.marcador(config.m_paso_ajeno(seq), t_ack)
            t_ini, alineacion = self.b.inicio(seq, t_ack)
            if alineacion != 'ack':
                self.salidas.marcador(config.m_paso_inicio(seq), t_ini)
            n1 = self.b.n1(seq, t_ini, True)
            self.embodiment.observar(len(self.filas), n1, ajeno=True)
        self.iic = self.embodiment.estimar()          # con intervalo: solo aqui (bootstrap)
        sens_v, espec_v = self.confianza.vivo()
        self.registrar_fila(
            t_lsl=round(t_ack, 4), seq=seq, meta=meta, p_prima='', direccion=meta,
            delta=round(self.angulo - antes, 3), P_hat='', artefacto=0, fiabilidad='',
            sens_viva=round(sens_v, 3), espec_viva=round(espec_v, 3), cambio='', explorando=0,
            error_verdadero=0, error_sombra='', latencia_ack_ms='' if not np.isfinite(lat) else round(lat, 2),
            excluido='ajeno', alineacion=alineacion, ajeno=1, n1_uv=n1, iic=self._iic_csv())
        self.salidas.estado(tipo='ajeno', paso=len(self.filas), estado=self.fsm.estado, meta=meta,
                            angulo=self.angulo, iic=self.iic, salud=self.vigilante.colores)
        self.b.fin_paso()
        espera = self.a.ciclo - (time.perf_counter() - t0)
        if espera > 0:
            time.sleep(espera)
        return True

    def _es_ajeno(self, t):
        """Tarea 2: el 2o paso de uno de cada (AJENOS_CADA / PASOS_ENSAYO) ensayos, al azar pero
        sin estado (la misma eleccion en una sesion reanudada). Tras el centrado y un paso
        propio la ortesis esta entre 0.2 y 0.8: el movimiento ajeno siempre cabe completo."""
        cada = max(1, self.a.ajenos_cada // config.PASOS_ENSAYO)
        ensayo = t // config.PASOS_ENSAYO
        elegido = int(np.random.default_rng([self.a.semilla, 2026, ensayo // cada]).integers(cada))
        return t % config.PASOS_ENSAYO == 1 and ensayo % cada == elegido

    def bloque(self, nombre, n_pasos, aprender, perturbar_en=None, ajenos=False):
        """Un bloque de pasos. Su progreso vive en self.prog (y en la instantanea), asi una
        sesion reanudada lo retoma en el mismo paso, con la misma meta y el mismo orden.
        ajenos: incluye los movimientos ajenos de la Tarea 2 (solo el lazo adaptativo)."""
        self.con_ajenos = ajenos and self.a.ajenos_cada > 0
        p = self.prog
        if p is None or p['bloque'] != nombre:       # bloque nuevo (no reanudado)
            p = self.prog = {'bloque': nombre, 't': 0, 'meta': None, 'orden': [],
                             'rng': np.random.default_rng(self.a.semilla + 7).bit_generator.state}
        rng = np.random.default_rng()
        rng.bit_generator.state = p['rng']
        retomado = p['t'] % config.PASOS_ENSAYO != 0  # se reanuda a medio ensayo: repetir su cue
        for t in range(p['t'], n_pasos):
            if t % config.PASOS_ENSAYO == 0:
                if not p['orden']:
                    p['orden'] = [int(v) for v in rng.permutation([1, -1])]
                    p['rng'] = rng.bit_generator.state
                p['meta'] = p['orden'].pop()
                self.iniciar_ensayo(p['meta'])
            elif retomado:                           # reanudada a medio ensayo: sigue desde su angulo,
                self.presentar(p['meta'])            # igual que si no se hubiera interrumpido
            retomado, meta = False, p['meta']
            if perturbar_en is not None and t == perturbar_en:
                previo = self.fsm.estado
                self.fsm.ir_a('PERTURBACION')
                self.salidas.marcador(config.PERTURBACION_ON)
                self.desplazamiento = -config.PERTURBACION_LOGITS
                self.t_perturbacion = len(self.filas)
                self.beta_pre = self.agente.beta
                if self._bloque_sham():
                    self.sham['bloques'][nombre].update(t_perturbacion=self.t_perturbacion, beta_pre=self.beta_pre)
                self.fsm.ir_a(previo)
            ajeno = self.con_ajenos and self._es_ajeno(t)
            while True:                              # las pausas no consumen pasos del bloque
                motivo = self.revisar_salud()
                if motivo is None:
                    if self.paso_ajeno(meta) if ajeno else self.paso(meta, aprender):
                        break
                    motivo = self.revisar_salud() or 'eeg'   # el EEG fallo justo al decidir
                self.pausa_segura(motivo)
                self.guardar()
                self.iniciar_ensayo(meta)            # el ensayo se retoma con su cue
            p['t'] = t + 1
            self.guardar()                           # instantanea atomica despues de cada paso

    def iniciar_ensayo(self, meta):
        """Cue del ensayo. Antes, la ortesis vuelve al punto medio: asi puede cerrar o abrir
        completa en los pasos del ensayo (tambien al retomarlo tras una pausa segura, que la
        dejo en la posicion segura)."""
        if config.CENTRAR_ENSAYO:
            self.angulo = config.PUNTO_MEDIO
            self.salidas.marcador(config.CENTRADO)
            self.b.centrar(self.angulo)
        self.presentar(meta)

    def presentar(self, meta):
        self.salidas.marcador(config.CUE_CERRAR if meta > 0 else config.CUE_RELAJA)
        self.salidas.estado(**evento_cue(self.a, meta))
        self.audio_cue.sonar(meta)
        self.b.cue(meta)

    # ---------------- evaluacion ----------------
    def evaluar(self):
        if not self.filas:
            return
        self.excluidos = {}
        for f in self.filas:
            if f['excluido']:
                self.excluidos[f['excluido']] = self.excluidos.get(f['excluido'], 0) + 1
        validas = [f for f in self.filas if not f['excluido']]   # el analisis ignora los excluidos
        aviso('\n=== EVALUACION ===')
        desglose = ', '.join(f'{m} {n}' for m, n in self.excluidos.items())
        aviso(f'  excluidos del analisis: {sum(self.excluidos.values())} de {len(self.filas)} filas'
              + (f' ({desglose})' if desglose else ''))
        if self.excluidos.get('ajeno') or self.embodiment.obs:     # Tarea 2 (EXPLORATORIO)
            self.iic = self.embodiment.estimar()
            aviso('  ' + emb.texto(self.iic))
            self.salidas.estado(tipo='iic', iic=self.iic)
        self.sin_movimiento = sum(f['alineacion'] == config.SIN_MOVIMIENTO for f in validas)
        if self.sin_movimiento:
            aviso(f'  pasos sin movimiento (la ortesis ya estaba en el tope): {self.sin_movimiento} de {len(validas)}; '
                  f'cuentan como decision, pero el agente no aprende de ellos')
        if not validas:
            aviso(f'  CSV: {self.ruta_csv}')
            return
        e = np.array([f['error_verdadero'] for f in validas])
        s = np.array([f['error_sombra'] for f in validas])
        est = np.array([f['estado'] for f in validas])
        lat = np.array([f['latencia_ack_ms'] for f in validas], dtype=float)
        ic = lambda v: '[{:.2f}, {:.2f}]'.format(*self.hw_intervalo(v))
        aviso('  (intervalos del 90 %, remuestreando ensayos de 5 pasos)')
        for nombre in ('LAZO_ESTATICO', 'LAZO_ADAPTATIVO', 'APRENDIZAJE_CONGELADO'):
            m = est == nombre
            if m.any():
                aviso(f'  {nombre:22s} pasos={m.sum():4d}  error agente={e[m].mean():.2f} {ic(e[m])}  '
                      f'error sombra={s[m].mean():.2f} {ic(s[m])}')
        if self.a.backend == 'real':
            aviso(f'  latencia ACK: {lat.mean():.1f} +- {lat.std():.1f} ms')
        if self.sham:
            self._evaluar_sham()
        elif self.t_perturbacion is not None:
            self._cp4(self._tras_perturbar(self.t_perturbacion, self.beta_pre))
        co = getattr(self.b, 'coadapta', None)
        if co is not None:
            ba = co.ba_secuencial()
            aviso(f'  detector en vivo (cada epoca puntuada antes de entrenar con ella): BA '
                  + (f'{ba:.2f}' if ba is not None else 's/d') + f' en {len(co.historial)} epocas; '
                  f'{co.version - 1} cambios de modelo, {co.descartes} descartados'
                  + (f'; {len(co.errores)} fallos de la co-adaptacion' if co.errores else '')
                  + ('' if co.activo else ' (se apago sola)'))
            for txt in co.errores:
                aviso(f'    fallo: {txt}')
        aviso(f'  beta final = {self.filas[-1]["beta"]}  |  cambios detectados = {self.agente.n_cambios}'
              f'  |  detector vivo: sens {self.confianza.sens:.2f}, espec {self.confianza.espec:.2f}')
        aviso(f'  CSV: {self.ruta_csv}')

    def _tras_perturbar(self, desde, beta_pre, bloque=None):
        """Lo que paso desde la perturbacion (fila `desde`) hasta el final de la sesion, o de su bloque
        del control causal: error del agente y de la sombra en los ~2 min siguientes con sus intervalos
        y la recuperacion (beta al 70 % de la perturbacion). None si no quedo ningun paso valido."""
        filas = [f for f in self.filas[desde:] if not f['excluido'] and (bloque is None or f['bloque'] == bloque)]
        if not filas:
            return None
        k = int(config.RECUPERACION_MAX_S / config.CICLO_S)
        e = np.array([f['error_verdadero'] for f in filas[:k]])
        s = np.array([f['error_sombra'] for f in filas[:k]])
        r = {'agente': float(e.mean()), 'sombra': float(s.mean()), 'ic_agente': self.hw_intervalo(e),
             'ic_sombra': self.hw_intervalo(s), 'pasos': None, 'seg': None, 'errores': e.tolist()}
        idx = np.flatnonzero(np.array([f['beta'] for f in filas]) >= beta_pre + 0.7 * config.PERTURBACION_LOGITS)
        if idx.size:
            r['pasos'] = int(idx[0]) + 1
            if self.a.backend == 'real':            # tiempo real medido con los ACK (incluye pausas)
                r['seg'] = float(filas[idx[0]]['t_lsl'] - filas[0]['t_lsl'])
            else:                                   # simulacion: al ritmo nominal del lazo
                r['seg'] = r['pasos'] * config.CICLO_S
        return r

    def _cp4(self, r):
        if r is None:
            return
        self.error_post = r
        ic = '[{:.2f}, {:.2f}]'.format
        if r['pasos'] is not None:
            checkpoint(self.salidas, 4, r['seg'] <= config.RECUPERACION_MAX_S,
                       f'recuperacion (beta al 70% de la perturbacion) en {r["pasos"]} pasos '
                       f'= {r["seg"]:.0f} s; error ~2 min tras perturbar: agente '
                       f'{r["agente"]:.2f} {ic(*r["ic_agente"])} vs sombra '
                       f'{r["sombra"]:.2f} {ic(*r["ic_sombra"])}', False, informativo=True)
        else:
            checkpoint(self.salidas, 4, False,
                       f'no se recupero dentro del bloque; error tras perturbar: agente '
                       f'{r["agente"]:.2f} vs sombra {r["sombra"]:.2f}', False, informativo=True)

    def _evaluar_sham(self):
        """Control causal: los dos bloques lado a lado (aqui se rompe el ciego). El CP4 es el del
        bloque real. La diferencia de error lleva un intervalo que remuestrea los ensayos de cada bloque."""
        import hardware as hw
        res = {}
        for nombre in self.sham['orden']:
            b = self.sham['bloques'].get(nombre)
            if b and b['t_perturbacion'] is not None:
                res[nombre] = self._tras_perturbar(b['t_perturbacion'], b['beta_pre'], nombre)
        aviso(f"  CONTROL CAUSAL (--sham, fuente '{self.sham['fuente']}'): primero el bloque {self.sham['orden'][0]}; "
              f"error tras perturbar con intervalo del 90 %")
        for nombre, r in res.items():
            if r:
                rec = f"se recupero en {r['pasos']} pasos = {r['seg']:.0f} s" if r['pasos'] else 'NO se recupero'
                aviso(f"    bloque {self._letra_sham(nombre)} = {nombre:4s}  error agente {r['agente']:.2f} "
                      f"[{r['ic_agente'][0]:.2f}, {r['ic_agente'][1]:.2f}]  sombra {r['sombra']:.2f}  {rec}")
        comp = {'orden': self.sham['orden'], 'fuente': self.sham['fuente'], 'dif': None, 'ic_dif': None, 'solo_real': None,
                **{n: (None if r is None else {k: v for k, v in r.items() if k != 'errores'}) for n, r in res.items()}}
        if res.get('real') and res.get('sham'):
            comp['dif'] = res['sham']['agente'] - res['real']['agente']
            comp['ic_dif'] = hw.intervalo_diferencia(res['sham']['errores'], res['real']['errores'])
            comp['solo_real'] = bool(res['real']['pasos'] and not res['sham']['pasos'])
            aviso(f"    sham - real: {comp['dif']:+.2f} [{comp['ic_dif'][0]:+.2f}, {comp['ic_dif'][1]:+.2f}] -> "
                  + ('el agente solo se recupero con el ErrP del piloto' if comp['solo_real']
                     else 'esta sesion no separa los bloques por la recuperacion')
                  + ('' if comp['ic_dif'][0] > 0 else '; la diferencia de error de una sola sesion no excluye el 0'))
        self.comparacion_sham = comp
        self.salidas.estado(tipo='sham', **comp)
        self._cp4(res.get('real'))

    @staticmethod
    def hw_intervalo(errores):
        import hardware as hw                    # importa scipy/pyriemann: solo al evaluar
        return hw.intervalo_error(errores)

    def cerrar(self):
        self.f_csv.close()
        self.salidas.cerrar()
        self.b.cerrar()


def cuestionario(ruta, leer=input, iic=None, salida=aviso):
    """Tarea 2: tres afirmaciones (propiedad, agencia, control) de 1 = nada de acuerdo a
    7 = totalmente de acuerdo. Se guardan junto a la sesion con el IIC, para correlacionarlas
    despues con varias sesiones (con una sola no se puede)."""
    salida('\nCuestionario (1 = nada de acuerdo, 7 = totalmente de acuerdo)')
    items = []
    for afirmacion in config.CUESTIONARIO:
        while True:
            r = leer(f'  {afirmacion} [1-7]: ').strip()
            if r.isdigit() and 1 <= int(r) <= 7:
                break
            salida('    escribe un numero del 1 al 7')
        items.append({'afirmacion': afirmacion, 'respuesta': int(r)})
    datos = {'t': datetime.now().isoformat(timespec='seconds'), 'escala': '1-7', 'items': items, 'iic': iic}
    Path(ruta).write_text(json.dumps(datos, indent=1, ensure_ascii=False), encoding='utf-8')
    salida(f'  Cuestionario: {ruta}')
    return datos


# ======================================================================
def argumentos(argv=None):
    ap = argparse.ArgumentParser(description='Orquestador ortesis-bci')
    ap.add_argument('backend', choices=['sim', 'real'])
    ap.add_argument('--modo', choices=['bayes', 'fijo', 'estatico'], default='bayes')
    ap.add_argument('--eta', type=float, default=config.ETA_BETA, help="solo modo 'fijo'")
    ap.add_argument('--ciclo', type=float, default=None, help='s por paso (0 = sin esperas)')
    ap.add_argument('--pasos_estatico', type=int, default=None)
    ap.add_argument('--pasos_adaptativo', type=int, default=None)
    ap.add_argument('--sin_perturbacion', action='store_true')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--forzar', action='store_true', help='continua aunque un checkpoint de NO GO')
    ap.add_argument('--caos', type=int, default=None, metavar='SEMILLA',
                    help='inyecta el caos estandar (fallas reproducibles) en el simulador o en la ortesis simulada')
    ap.add_argument('--caos-desde', dest='caos_desde', choices=['lazo', 'calibracion'], default='lazo',
                    help='el caos empieza con el lazo (por defecto) o ya desde la calibracion')
    ap.add_argument('--caos-nivel', dest='caos_nivel', choices=sorted(config.CAOS), default='estandar',
                    help='estandar (una falla cada pocos segundos) o leve (una cada 2 a 3 minutos)')
    ap.add_argument('--reanudar', action='store_true',
                    help='continua la sesion guardada en resultados/estado_sesion.json (mismo CSV)')
    ap.add_argument('--sin_sesgo', action='store_true',
                    help='apaga el detector de sesgo (si las metas no estan balanceadas)')
    ap.add_argument('--ajenos-cada', dest='ajenos_cada', type=int, default=config.AJENOS_CADA,
                    help='Tarea 2: un movimiento ajeno cada tantos pasos del lazo adaptativo (0 = ninguno)')
    ap.add_argument('--sin-cuestionario', dest='sin_cuestionario', action='store_true',
                    help='no hace el cuestionario de la Tarea 2 al terminar (real)')
    ap.add_argument('--coinvestigador', action='store_true',
                    help='entre bloques, una propuesta (de Claude o de reglas) que el operador aprueba o rechaza')
    ap.add_argument('--coinvestigador-espera', dest='coinvestigador_espera', type=float,
                    default=config.COINVESTIGADOR_ESPERA_S, help='segundos que se espera la decision del operador')
    ap.add_argument('--sham', action='store_true',
                    help='control causal: en lugar del bloque adaptativo, dos bloques (real y sham) en orden al azar')
    ap.add_argument('--sham-pasos', dest='sham_pasos', type=int, default=config.SHAM_ERRP_PASOS,
                    help='pasos de cada bloque del control causal')
    ap.add_argument('--sham-orden', dest='sham_orden', choices=['real-sham', 'sham-real'], default=None,
                    help='fija el orden de los bloques (por defecto, al azar)')
    ap.add_argument('--sham-fuente', dest='sham_fuente', choices=config.SHAM_ERRP_FUENTES_LAZO,
                    default=config.SHAM_ERRP_FUENTE, help='que recibe el agente en el bloque sham (ver config)')
    # sim
    ap.add_argument('--embodiment', type=float, default=0.5,
                    help='solo sim: atenuacion de la N1 simulada de los movimientos propios (Tarea 2)')
    ap.add_argument('--sens', type=float, default=config.SENS)
    ap.add_argument('--espec', type=float, default=config.ESPEC)
    ap.add_argument('--falla_detector', action='store_true')
    # real
    ap.add_argument('--puerto', default=config.PUERTO_ORTESIS)
    ap.add_argument('--ortesis-sim', dest='ortesis_sim', action='store_true')
    ap.add_argument('--ortesis-udp', dest='ortesis_udp', nargs='?', const=config.IP_ORTESIS_UDP, default=None, metavar='IP',
                    help='ortesis por Wi-Fi (firmware 1.2 de la ESP32): su IP (sin valor, la de fabrica '
                         f'{config.IP_ORTESIS_UDP}); en lugar de --puerto. Sin placa: python ortesis_udp_sim.py y --ortesis-udp 127.0.0.1')
    ap.add_argument('--udp-puerto', dest='udp_puerto', type=int, default=config.PUERTO_ORTESIS_UDP)
    ap.add_argument('--ortesis-usb', dest='ortesis_usb', default=None, metavar='PUERTO',
                    help='ortesis por cable USB con el firmware 1.3 de la ESP32 (JSON por lineas), p. ej. COM5; '
                         'en lugar de --puerto, que es el protocolo viejo de texto M/A/T')
    ap.add_argument('--fuente', choices=sorted(config.FUENTES_EEG), default='puente',
                    help='de donde viene el EEG: puente (puente_lsl.py o el gemelo) o unicornlsl (la app de g.tec)')
    ap.add_argument('--eeg-nombre', dest='eeg_nombre', default=None,
                    help='nombre del flujo LSL de EEG (en UnicornLSL, el que se escribio en la app o el numero de serie)')
    ap.add_argument('--eeg-tipo', dest='eeg_tipo', default=None,
                    help='tipo del flujo LSL de EEG, si se prefiere resolver por tipo')
    ap.add_argument('--saltar-calibracion', dest='saltar_calibracion', action='store_true',
                    help='usa los modelos guardados (decoder y detector) de la ultima calibracion')
    ap.add_argument('--solo-errp', dest='solo_errp', action='store_true',
                    help='usa el decoder de MI guardado y repite solo la calibracion de ErrP (tras un CP3 NO GO)')
    ap.add_argument('--preentrenado', action='store_true',
                    help='la calibracion de MI arranca del decoder pre-entrenado con PhysioNet (modelos/decoder_preentrenado.pkl)')
    ap.add_argument('--guardar-memoria', dest='guardar_memoria', action='store_true',
                    help='al terminar deja junto al CSV el decoder, el detector, sus datos y el estado del agente (memoria.py)')
    ap.add_argument('--desde-sesion', dest='desde_sesion', default=None, metavar='RUTA',
                    help='arranca de la memoria de una sesion previa del MISMO piloto (su CSV o su _memoria.pkl): '
                         'recentra el decoder y calibra con menos ensayos')
    ap.add_argument('--memoria-mi', dest='memoria_mi', type=int, default=config.MEMORIA_ENSAYOS_MI,
                    help='con --desde-sesion: ensayos de la calibracion corta de MI (largo fijo)')
    ap.add_argument('--memoria-errp', dest='memoria_errp', type=int, default=config.MEMORIA_EPOCAS_ERRP,
                    help='con --desde-sesion: epocas de la calibracion corta de ErrP')
    ap.add_argument('--control-reposo', dest='control_reposo', action='store_true',
                    help='tras calibrar, la ortesis se mueve sola con el piloto en reposo: p(t) no debe seguirla (~2 min)')
    ap.add_argument('--sin-reporte-detector', dest='sin_reporte_detector', action='store_true',
                    help='no dibujar la figura del detector (curva de confiabilidad, ROC, umbral) al final de CAL_ERRP')
    ap.add_argument('--sin-coadaptativo', dest='sin_coadaptativo', action='store_true',
                    help='el detector de ErrP no se re-entrena en el lazo (por defecto si lo hace)')
    ap.add_argument('--ensayos_mi', type=int, default=60, help='maximo; la calibracion para antes si ya decidio')
    # minimo 36 (antes 24): en el gemelo, la BA reportada era optimista en +0.02; con 36, +0.00
    ap.add_argument('--min_mi', type=int, default=36)
    ap.add_argument('--ensayos_errp', type=int, default=120,
                    help='epocas de calibracion de ErrP; siempre se usan todas (sin parada temprana)')
    ap.add_argument('--decoder-canales', dest='decoder_canales', choices=config.DECODER_CANALES,
                    default=config.DECODER_CANALES_DEFECTO,
                    help='canales del decoder de MI: mi = solo C3/Cz/C4 (por defecto), auto = elige entre eso y los 8 '
                         'por validacion cruzada, todos = los 8')
    ap.add_argument('--mano-virtual', dest='mano_virtual', action='store_true',
                    help='publica en Estado cada orden a la ortesis para mano_virtual.py (mano a pantalla completa; sirve '
                         'de ortesis visible para calibrar el ErrP con --ortesis-sim)')
    ap.add_argument('--permitir-sin-estimulo', dest='permitir_sin_estimulo', action='store_true',
                    help='deja calibrar el ErrP con --ortesis-sim, sin --mano-virtual y con un EEG que no es del gemelo '
                         '(por defecto se detiene: sin movimiento visible no hay ErrP)')
    ap.add_argument('--cue-audio', dest='cue_audio', action='store_true',
                    help='cada senal de CERRAR/RELAJA tambien suena: dos tonos, sube = CERRAR, baja = RELAJA (solo con el casco)')
    ap.add_argument('--cue-sin-visual', dest='cue_sin_visual', action='store_true',
                    help='la pantalla muestra solo un "+" y la meta llega por el oido (usar con --cue-audio)')
    ap.add_argument('--duracion_mi', type=float, default=config.DURACION_MI_S,
                    help='segundos de la senal de MI en la calibracion; se decide con los ultimos config.VENTANA_MI')
    ap.add_argument('--espera', type=float, default=1.5)
    ap.add_argument('--p_error', type=float, default=0.3)
    ap.add_argument('--seg_revision', type=float, default=10.0)
    a = ap.parse_args(argv)
    if sum(map(bool, (a.ortesis_sim, a.ortesis_udp, a.ortesis_usb))) > 1:
        ap.error('--ortesis-sim, --ortesis-udp y --ortesis-usb son excluyentes')
    sim = a.backend == 'sim'
    a.pasos_estatico = a.pasos_estatico or (60 if sim else 30)
    a.pasos_adaptativo = a.pasos_adaptativo or (300 if sim else 120)
    a.ciclo_cli = a.ciclo                      # lo que se escribio en la linea de comandos
    if a.ciclo is None:
        a.ciclo = config.CICLO_S if sim else 0.0   # en real el ciclo lo marcan cue + epoca
    a.falla = ((a.pasos_estatico + 150, a.pasos_estatico + 200) if a.falla_detector else None)
    return a


def anunciar_detencion(orq, a):
    """La sesion se detuvo por un NO GO: lo dice en la terminal y lo publica en Estado (tipo 'detenida') para que el
    tablero muestre en grande en que CP fue, por que y que hacer, en vez de dejar los paneles vacios (detencion.py).
    Si nadie dejo dicho el motivo (orq.salidas.no_go) deduce el CP del estado de la maquina, sin inventar numeros."""
    ng = getattr(orq.salidas, 'no_go', None)
    if ng is None:
        n = config.DETENCION_CP_POR_ESTADO.get(orq.fsm.estado)
        ng = {'n': n, 'motivo': 'la sesion se detuvo antes del lazo; la consola dice por que', 'datos': {}}
    ev = _evento_detencion(ng['n'], ng['motivo'], ng['datos'], a)
    orq.salidas.estado(**ev)
    aviso('\n' + detencion.texto_consola(ev))
    return ev


def _evento_detencion(n, motivo, datos, a):
    usb_json = getattr(a, 'ortesis_usb', None)
    usb = not (getattr(a, 'ortesis_sim', False) or getattr(a, 'ortesis_udp', None))
    return detencion.evento(n, motivo, datos, usb_json or (getattr(a, 'puerto', None) if usb else None),
                            simulada=bool(getattr(a, 'ortesis_sim', False)), bandera='--ortesis-usb' if usb_json else '--puerto')


def _publicar_estado_suelto(ev, espera_s=3.0):
    """Publica un evento en un flujo Estado propio, para cuando el orquestador no llego a crear sus Salidas.
    Espera a que el tablero se conecte al flujo nuevo (tarda) y deja un momento antes de cerrar."""
    salida = StreamOutlet(config.crear_info('Estado'))
    salida.wait_for_consumers(espera_s)
    salida.push_sample([json.dumps(ev, default=float)])
    time.sleep(0.5)


def anunciar_sin_arrancar(a, n, motivo, datos, publicar=None):
    """El NO GO llego antes de que existiera el Orquestador (no aparecio el flujo de EEG): lo mismo que
    anunciar_detencion (consola y aviso grande en el tablero), con su propio flujo Estado."""
    ev = _evento_detencion(n, motivo, datos, a)
    aviso('\n' + detencion.texto_consola(ev))
    try:
        (publicar or _publicar_estado_suelto)(ev)
    except Exception as e:                           # el aviso es una cortesia
        aviso(f'  AVISO: no se pudo anunciar la detencion en el tablero ({type(e).__name__}: {e}).')
    return ev


def correr(orq, a):
    """La sesion completa. Pase lo que pase (incluido Ctrl+C dentro de una pausa segura)
    termina en EVALUACION, con el resumen impreso y el CSV cerrado. Devuelve config.SALIDA_NO_GO si un NO GO la
    detuvo (CP1 a CP3 sin --forzar) y 0 en cualquier otro caso."""
    completa, sigue, detenida = False, True, False
    try:
        if orq.preparar():
            if orq.prog is None or orq.prog['bloque'] == 'estatico':
                aviso(f'Bloque LAZO_ESTATICO ({a.pasos_estatico} pasos)...')
                orq.bloque('estatico', a.pasos_estatico, aprender=False)
                orq.fsm.ir_a('LAZO_ADAPTATIVO')
                sigue = orq.coinvestigador('estatico')
            if not sigue:
                pass                                # se aprobo recalibrar: la sesion termina aqui
            elif orq.sham:                          # control causal: los ya terminados no se repiten
                orden = orq.sham['orden']
                hechos = orden.index(orq.prog['bloque']) if orq.prog and orq.prog['bloque'] in orden else 0
                for nombre in orden[hechos:]:
                    orq.bloque_sham(nombre, a.sham_pasos)
                    if not orq.coinvestigador(nombre, ultimo=nombre == orden[-1]):
                        break
            else:
                aviso(f'Bloque LAZO_ADAPTATIVO ({a.pasos_adaptativo} pasos)...')
                orq.bloque('adaptativo', a.pasos_adaptativo, aprender=True,
                           perturbar_en=None if a.sin_perturbacion else a.pasos_adaptativo // 3, ajenos=True)
                orq.coinvestigador('adaptativo', ultimo=True)
            completa = True
        else:
            detenida = True
            try:
                anunciar_detencion(orq, a)
            except Exception as e:                  # el aviso es una cortesia: nunca debe impedir cerrar la sesion
                aviso(f'  AVISO: no se pudo anunciar la detencion en el tablero ({type(e).__name__}: {e}); '
                      f'el motivo esta en las lineas de arriba y en docs/DOMINGO.md, seccion 5.')
    except KeyboardInterrupt:
        aviso('\nInterrumpido por el usuario.'
              + (' Para continuar esta sesion: el mismo comando con --reanudar.' if orq.lista else ''))
    finally:
        if 'EVALUACION' in config.TRANSICIONES[orq.fsm.estado]:
            orq.fsm.ir_a('EVALUACION')
        orq.evaluar()
        if completa:
            orq.guardar(terminada=True)              # una sesion completa ya no se reanuda
            if getattr(a, 'guardar_memoria', False):
                orq.guardar_memoria()
        orq.cerrar()
    if completa and a.backend == 'real' and not a.sin_cuestionario and sys.stdin.isatty():
        try:
            cuestionario(orq.ruta_csv.with_name(orq.ruta_csv.stem + '_cuestionario.json'), iic=orq.iic)
        except (EOFError, KeyboardInterrupt):
            aviso('  Cuestionario sin contestar.')
    return config.SALIDA_NO_GO if detenida else 0


def argumentos_reanudados(inst, a):
    """Los argumentos de la sesion guardada. De la linea de comandos solo se toma lo que
    puede cambiar tras un cierre inesperado: --ciclo, --puerto, --ortesis-sim, --ortesis-udp y --ortesis-usb."""
    if inst['args']['backend'] != a.backend:
        aviso(f"La sesion guardada es '{inst['args']['backend']}', no '{a.backend}'.")
        sys.exit(2)
    r = argparse.Namespace(**inst['args'])
    r.reanudar, r.saltar_calibracion = True, True
    r.puerto, r.ortesis_sim = a.puerto, a.ortesis_sim or r.ortesis_sim
    r.ortesis_udp, r.udp_puerto, r.ortesis_usb = a.ortesis_udp, a.udp_puerto, a.ortesis_usb
    if a.ortesis_udp or a.ortesis_usb:
        r.ortesis_sim = False
    if a.ciclo_cli is not None:
        r.ciclo = a.ciclo_cli
    return r


def main(argv=None):
    a = argumentos(argv)
    inst = None
    if a.reanudar:
        inst = cargar_instantanea()
        a = argumentos_reanudados(inst, a)
    if a.backend == 'sim':
        backend = BackendSim(a)
    else:
        import hardware as hw
        try:
            backend = BackendReal(a)
        except hw.SinFlujoEEG as e:                   # antes salia un traceback sin aviso ni codigo 4
            aviso(str(e))
            anunciar_sin_arrancar(a, 1, 'no aparecio el flujo de EEG (casco, puente_lsl.py o gemelo sin lanzar)',
                                  {'sin_muestras': True})
            sys.exit(config.SALIDA_NO_GO)
    codigo = correr(Orquestador(backend, a, inst), a)
    if codigo:
        sys.exit(codigo)                              # un NO GO detuvo la sesion: quien la lanzo lo sabe


if __name__ == '__main__':
    main()

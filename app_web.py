"""App web local de SOLO LECTURA: lo que pasa en la sesion, en el celular del operador y en la tablet del piloto.

Lee el flujo LSL Estado (el mismo que tablero.py y narrador.py) y lo sirve como paginas web con Server-Sent
Events. No manda nada a la ortesis ni al orquestador: solo contesta GET (cualquier otro metodo recibe 405) y SSE
va en una sola direccion. Las decisiones (propuestas del co-investigador, revelar los bloques del sham en el
tablero) siguen en tablero.py y copiloto.py.

Rutas:  /                         pantalla del operador: estado, semaforos, checkpoints, la ortesis en 3D, el
                                  aprendizaje, el resumen de la sesion y el aviso de NO GO
        /piloto                   pantalla del piloto: solo la senal CERRAR/RELAJA y la fase (nada que delate el
                                  bloque del sham ni cifras de la sesion)
        /eventos?rol=operador     SSE: la vista del rol cada vez que cambia (rol=piloto para la tablet)
        /estado?rol=operador      la misma vista en JSON
        /static/<archivo>         lo de la carpeta web/

Uso:  python app_web.py           solo en esta laptop: http://127.0.0.1:8765
      python app_web.py --red     en toda la red local (celular y tablet); imprime las direcciones. Usar una red
                                  propia: cualquiera en esa red ve la sesion.

Lo que NO es: la mano 3D del operador no sirve de estimulo para el ErrP (llega por la red con un retraso que nadie
mide); para calibrar con la ortesis simulada esta mano_virtual.py. La pantalla del piloto no muestra la mano por
lo mismo, y porque con la ortesis real serian dos movimientos para una sola orden.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import config
import cue

WEB = config.RAIZ / 'web'
PAGINAS = {'/': 'operador.html', '/operador': 'operador.html', '/piloto': 'piloto.html'}
ROLES = ('operador', 'piloto')
CAMPOS_PASO = ('paso', 'meta', 'angulo', 'p_prima', 'p_crudo', 'error', 'error_sombra', 'beta', 'sd_beta',
               'fiabilidad', 'congelado', 'cambio', 'latencia_ms', 'perturbado', 'excluido', 'bloque', 'detectado',
               'youden', 'P_hat')


def _numero(x):
    """Un numero que JSON pueda llevar (NaN e infinitos no son JSON valido para el navegador)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) != float('inf') else None


class Resumen:
    """Lo que se sabe de la sesion a partir de los eventos de Estado. Sin red ni hilos propios: se prueba con
    eventos a mano. `vista(rol)` es lo unico que sale hacia el navegador."""

    def __init__(self, reloj=time.monotonic):
        self.reloj = reloj
        self.cambio = threading.Condition()
        self.version = 0
        self.fuentes = 0                              # flujos Estado conectados (lo pone el lector)
        self.reiniciar()

    def reiniciar(self):
        """Empieza de cero (una sesion nueva publica en un flujo Estado nuevo)."""
        c = config.APP_WEB
        self.t_ultimo = self.t_inicio = None
        self.estado, self.checkpoints, self.salud, self.salud_motivo = None, {}, {}, None
        self.paso, self.serie = None, deque(maxlen=c['serie_pasos'])
        self.recientes = deque(maxlen=c['ventana_aciertos'])      # (error del agente, error de la sombra)
        self.conteo = {'pasos': 0, 'ajenos': 0, 'excluidos': 0, 'errp': 0}
        self.mano = {'angulo': 0.0, 'ms': float(config.DURACION_PASO_MS), 'seq': None, 'ordenes': 0, 'exacto': False}
        self.destello = 0                             # cuantos ErrP detectados: el navegador destella al cambiar
        self.cue, self.ajeno_anunciado = None, False
        self.detenida = self.sham = self.bloque = self.propuesta = self.decision = self.iic = None
        self._avisar()

    def _avisar(self):
        with self.cambio:
            self.version += 1
            self.cambio.notify_all()

    def _mover_mano(self, angulo, ms, seq=None, exacto=False):
        a = _numero(angulo)
        if a is None:
            return
        self.mano.update(angulo=min(1.0, max(0.0, a)), ms=_numero(ms) or float(config.DURACION_PASO_MS), seq=seq,
                         ordenes=self.mano['ordenes'] + 1)
        if exacto:
            self.mano['exacto'] = True

    def observar(self, ev):
        """Un evento del flujo Estado (ya como dict). Lo que no conoce lo ignora."""
        if not isinstance(ev, dict):
            return
        tipo = ev.get('tipo')
        ahora = self.reloj()
        self.t_ultimo = ahora
        if self.t_inicio is None:
            self.t_inicio = ahora
        if isinstance(ev.get('estado'), str):
            self.estado = ev['estado']
        if tipo == 'checkpoint':
            self.checkpoints[int(ev['n'])] = {'ok': bool(ev.get('ok')), 'texto': str(ev.get('texto', ''))}
        elif tipo == 'salud':
            self.salud = dict(ev.get('colores') or {})
            self.salud_motivo = ev.get('motivo')
        elif tipo == 'paso':
            self.paso = {k: ev.get(k) for k in CAMPOS_PASO}
            self.conteo['pasos'] += 1
            if ev.get('excluido'):
                self.conteo['excluidos'] += 1
            elif ev.get('error') is not None:
                self.recientes.append((int(ev['error']), ev.get('error_sombra')))
            if ev.get('detectado'):
                self.conteo['errp'] += 1
                self.destello += 1
            if isinstance(ev.get('salud'), dict):
                self.salud = dict(ev['salud'])
            self.serie.append({'n': ev.get('paso'), 'p': _numero(ev.get('p_prima')), 'meta': ev.get('meta'),
                               'error': ev.get('error'), 'beta': _numero(ev.get('beta')),
                               'perturbado': bool(ev.get('perturbado')), 'excluido': bool(ev.get('excluido'))})
            if not self.mano['exacto']:
                self._mover_mano(ev.get('angulo'), config.DURACION_PASO_MS)
        elif tipo == 'ajeno':
            self.conteo['ajenos'] += 1
            self.ajeno_anunciado = False
            if not self.mano['exacto']:
                self._mover_mano(ev.get('angulo'), config.DURACION_PASO_MS)
        elif tipo == config.MANO_VIRTUAL['evento']:
            self._mover_mano(ev.get('angulo'), ev.get('ms'), ev.get('seq'), exacto=True)
        elif tipo == 'aviso_ajeno':
            self.ajeno_anunciado = True
        elif tipo == 'cue':
            self.cue = {'meta': 1 if ev.get('meta', 1) > 0 else -1, 'visual': bool(ev.get('visual', True))}
            self.ajeno_anunciado = False
        elif tipo == 'detenida':
            self.detenida = {'titulo': ev.get('titulo'), 'motivo': ev.get('motivo'), 'que_hacer': list(ev.get('que_hacer') or [])}
        elif tipo == 'bloque_sham':
            self.bloque = {'letra': ev.get('letra'), 'pasos': ev.get('pasos')}
        elif tipo == 'sham':
            self.sham = {k: v for k, v in ev.items() if k != 'tipo'}
        elif tipo == 'propuesta':
            prop = ev.get('propuesta') if isinstance(ev.get('propuesta'), dict) else {}
            self.propuesta = {'id': ev.get('id'), 'bloque': ev.get('bloque'), 'origen': ev.get('origen'),
                              'valida': bool(ev.get('valida')), **{k: prop.get(k) for k in ('accion', 'parametro', 'valor', 'justificacion')}}
            self.decision = None
        elif tipo == 'decision':
            self.decision = {'id': ev.get('id'), 'decision': ev.get('decision')}
        elif tipo == 'iic':
            self.iic = ev.get('iic')
        self._avisar()

    def aciertos(self):
        """Acierto de los ultimos pasos sin excluir: 1 - error, del agente y de la sombra (el decoder sin corregir)."""
        if not self.recientes:
            return None
        ag = [1 - e for e, _ in self.recientes]
        so = [1 - int(s) for _, s in self.recientes if s is not None]
        return {'agente': sum(ag) / len(ag), 'sombra': sum(so) / len(so) if so else None, 'n': len(ag)}

    def _edad(self):
        return None if self.t_ultimo is None else round(self.reloj() - self.t_ultimo, 1)

    def vista(self, rol):
        """Lo que ve cada rol. El piloto: la senal, la fase y si viene un movimiento automatico; nada mas."""
        if rol == 'piloto':
            texto = cue.texto(self.cue['meta'], self.cue['visual']) if self.cue else None
            fase = 'Pausa' if self.detenida else config.FASES_PILOTO.get(self.estado, 'En espera')
            return {'rol': 'piloto', 'version': self.version, 'fase': fase, 'senal': texto,
                    'automatico': self.ajeno_anunciado, 'conectado': self.fuentes > 0}
        edad = self._edad()
        return {
            'rol': 'operador', 'version': self.version, 'conectado': self.fuentes > 0, 'edad_s': edad,
            'callado': edad is not None and edad > config.APP_WEB['sin_datos_s'],
            'duracion_s': None if self.t_inicio is None else round(self.reloj() - self.t_inicio),
            'estado': self.estado,
            'checkpoints': [{'n': n, **self.checkpoints[n]} for n in sorted(self.checkpoints)],
            'salud': [{'subsistema': s, 'color': self.salud.get(s)} for s in config.SUBSISTEMAS if s in self.salud],
            'salud_motivo': self.salud_motivo,
            'paso': self.paso, 'serie': list(self.serie), 'aciertos': self.aciertos(), 'conteo': dict(self.conteo),
            'mano': dict(self.mano), 'destello': self.destello,
            'senal': None if not self.cue else {'meta': self.cue['meta'], 'texto': cue.texto(self.cue['meta'])},
            'automatico': self.ajeno_anunciado, 'detenida': self.detenida, 'bloque': self.bloque,
            'sham': self.sham, 'propuesta': self.propuesta, 'decision': self.decision, 'iic': _numero(self.iic),
        }

    def esperar(self, version, timeout):
        """Hasta que haya una version distinta de `version` o pase `timeout`. Devuelve la version actual."""
        with self.cambio:
            self.cambio.wait_for(lambda: self.version != version, timeout)
            return self.version


class Lector:
    """Hilo que lee todos los flujos Estado de la red. Cada sesion del orquestador (y el aviso de NO GO sin EEG)
    publica en un flujo nuevo: cuando un flujo que nunca habia hablado manda su primer evento, el resumen vuelve
    a empezar. Un flujo viejo que sigue abierto pero callado no reinicia nada (ni importa en que orden se encuentren)."""

    def __init__(self, resumen, nombre='Estado'):
        self.resumen, self.nombre = resumen, nombre
        self.entradas, self.vistos, self.hablaron = {}, set(), set()
        self._vivo = False

    def iniciar(self):
        self._vivo = True
        self._nuevos, self._candado = [], threading.Lock()
        threading.Thread(target=self._buscar_siempre, daemon=True).start()
        threading.Thread(target=self._correr, daemon=True).start()
        return self

    def detener(self):
        self._vivo = False

    def _buscar_siempre(self):
        """En su propio hilo: buscar tarda (resolve_byprop espera todo su tiempo para traer TODOS los flujos; con
        minimum=1 regresaria con el primero que conteste, que puede ser uno viejo) y no debe frenar la lectura."""
        from pylsl import resolve_byprop
        while self._vivo:
            try:
                infos = resolve_byprop('name', self.nombre, minimum=10_000, timeout=1.0)
            except Exception:                         # sin LSL un momento: se vuelve a buscar
                infos = []
            with self._candado:
                self._nuevos.extend(i for i in infos if i.uid() not in self.vistos)
            time.sleep(config.APP_WEB['buscar_flujos_s'])

    def _abrir_nuevos(self):
        from pylsl import StreamInlet
        with self._candado:
            nuevos, self._nuevos = self._nuevos, []
        for info in nuevos:
            uid = info.uid()
            if uid not in self.vistos:
                self.vistos.add(uid)
                self.entradas[uid] = StreamInlet(info, recover=False)

    def _correr(self):
        while self._vivo:
            self._abrir_nuevos()
            for uid, entrada in list(self.entradas.items()):
                try:
                    muestras, _ = entrada.pull_chunk(timeout=0.0)
                except RuntimeError:                  # LostError (su ubicacion cambia entre versiones de pylsl)
                    del self.entradas[uid]
                    continue
                if muestras and uid not in self.hablaron:
                    if self.hablaron:                 # ya hablo otra sesion: esta es una nueva
                        self.resumen.reiniciar()
                    self.hablaron.add(uid)
                for m in muestras:
                    try:
                        self.resumen.observar(json.loads(m[0]))
                    except (ValueError, KeyError, TypeError):
                        pass
            if len(self.entradas) != self.resumen.fuentes:
                self.resumen.fuentes = len(self.entradas)
                self.resumen._avisar()
            time.sleep(0.02)


def manejador(resumen, carpeta=WEB):
    carpeta = Path(carpeta).resolve()

    class Manejador(BaseHTTPRequestHandler):
        server_version = 'ortesis-bci'

        def log_message(self, *args):                 # sin una linea por peticion en la consola
            pass

        def _enviar(self, codigo, cuerpo, tipo='text/plain; charset=utf-8'):
            datos = cuerpo if isinstance(cuerpo, bytes) else cuerpo.encode('utf-8')
            self.send_response(codigo)
            self.send_header('Content-Type', tipo)
            self.send_header('Content-Length', str(len(datos)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(datos)

        def _archivo(self, ruta):
            ruta = (carpeta / ruta).resolve()
            if carpeta not in ruta.parents or not ruta.is_file():
                return self._enviar(404, 'no existe')
            tipo = mimetypes.guess_type(ruta.name)[0] or 'application/octet-stream'
            if tipo.startswith('text/') or tipo.endswith('javascript'):
                tipo += '; charset=utf-8'
            self._enviar(200, ruta.read_bytes(), tipo)

        def _rol(self, consulta):
            rol = parse_qs(consulta).get('rol', ['operador'])[0]
            return rol if rol in ROLES else None

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in PAGINAS:
                return self._archivo(PAGINAS[u.path])
            if u.path.startswith('/static/'):
                return self._archivo(u.path[len('/static/'):])
            if u.path in ('/estado', '/eventos'):
                rol = self._rol(u.query)
                if rol is None:
                    return self._enviar(400, 'rol debe ser operador o piloto')
                if u.path == '/estado':
                    return self._enviar(200, json.dumps(resumen.vista(rol)), 'application/json')
                return self._sse(rol)
            self._enviar(404, 'no existe')

        def _sse(self, rol):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()
            c = config.APP_WEB
            version, ultimo_envio = None, 0.0
            try:
                while True:
                    nueva = resumen.esperar(version, c['latido_s'])
                    if nueva == version:              # nada nuevo: un comentario mantiene viva la conexion
                        self.wfile.write(b': latido\n\n')
                    else:
                        espera = 1.0 / c['max_hz'] - (time.monotonic() - ultimo_envio)
                        if espera > 0:
                            time.sleep(espera)
                        version = resumen.version
                        self.wfile.write(b'data: ' + json.dumps(resumen.vista(rol)).encode('utf-8') + b'\n\n')
                        ultimo_envio = time.monotonic()
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        def _solo_lectura(self):
            self.send_response(405)
            self.send_header('Allow', 'GET')
            self.send_header('Content-Length', '0')
            self.end_headers()

        do_POST = do_PUT = do_DELETE = do_PATCH = _solo_lectura

    return Manejador


def servidor(resumen, anfitrion='127.0.0.1', puerto=config.APP_WEB['puerto'], carpeta=WEB):
    s = ThreadingHTTPServer((anfitrion, puerto), manejador(resumen, carpeta))
    s.daemon_threads = True
    return s


def direcciones_locales():
    """Las IP de esta laptop en la red local (para escribirlas en el celular)."""
    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('10.255.255.255', 1))          # no manda nada: solo elige la interfaz de salida
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith('127.'))


def main(argv=None):
    ap = argparse.ArgumentParser(description='App web local de solo lectura (operador y piloto).')
    ap.add_argument('--red', action='store_true', help='escuchar en toda la red local (celular y tablet)')
    ap.add_argument('--puerto', type=int, default=config.APP_WEB['puerto'])
    a = ap.parse_args(argv)
    resumen = Resumen()
    Lector(resumen).iniciar()
    s = servidor(resumen, '0.0.0.0' if a.red else '127.0.0.1', a.puerto)
    print(f'App web (solo lectura) en http://127.0.0.1:{a.puerto}   (piloto: /piloto)')
    if a.red:
        for ip in direcciones_locales():
            print(f'  en la red local: operador http://{ip}:{a.puerto}   piloto http://{ip}:{a.puerto}/piloto')
        print('  Cualquiera en esta red ve la sesion: usa una red propia.')
    print('Escuchando el flujo Estado. Ctrl+C para salir.')
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        s.server_close()


if __name__ == '__main__':
    main()

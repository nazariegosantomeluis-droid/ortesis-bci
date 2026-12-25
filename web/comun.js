/* Conexion con app_web.py: Server-Sent Events, en una sola direccion (el navegador no puede mandar nada a la
   sesion). EventSource se reconecta solo si la laptop se va un momento. */
(function () {
  'use strict';
  function conectar(rol, alRecibir, alCambiarConexion) {
    var fuente = new EventSource('/eventos?rol=' + encodeURIComponent(rol));
    fuente.onopen = function () { alCambiarConexion(true); };
    fuente.onerror = function () { alCambiarConexion(false); };
    fuente.onmessage = function (e) {
      try { alRecibir(JSON.parse(e.data)); } catch (err) { /* una vista rota no debe tumbar la pagina */ }
    };
    return fuente;
  }
  function texto(el, valor) { if (el.textContent !== valor) el.textContent = valor; }
  function numero(x, dec) { return (x === null || x === undefined || isNaN(x)) ? '\u2014' : Number(x).toFixed(dec); }
  // La pantalla no se apaga mientras la pagina esta visible (si el navegador lo permite)
  function mantenerDespierta() {
    if (!('wakeLock' in navigator)) return;
    var pedir = function () { navigator.wakeLock.request('screen').catch(function () {}); };
    pedir();
    document.addEventListener('visibilitychange', function () { if (document.visibilityState === 'visible') pedir(); });
  }
  window.OrtesisWeb = { conectar: conectar, texto: texto, numero: numero, mantenerDespierta: mantenerDespierta };
})();

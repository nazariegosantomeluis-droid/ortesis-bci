/* La ortesis en 3D para la pantalla del operador (three.js r128, en web/vendor). Sigue el angulo que el
   orquestador ORDENA (evento 'mano', o 'paso'/'ajeno' si no hay); no es una medida de la mano. Llega por la red
   con un retraso que nadie mide: NO sirve de estimulo para el ErrP (para eso esta mano_virtual.py).

   Mano palma abajo, dedos hacia +x, antebrazo hacia -x. Sobre el antebrazo, el modulo con los servos y el nervio
   de luz (7 LED); del modulo salen los cables dorsales a un anillo en cada falange distal. */
(function () {
  'use strict';
  var T = window.THREE;

  function crear(contenedor) {
    var escena = new T.Scene();
    var camara = new T.PerspectiveCamera(32, 1, 0.1, 50);
    camara.position.set(1.0, 2.6, 4.6);
    camara.lookAt(-0.45, 0.0, 0);
    var render = new T.WebGLRenderer({ antialias: true, alpha: true });
    render.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    contenedor.appendChild(render.domElement);

    escena.add(new T.HemisphereLight(0xffffff, 0x6f7f78, 0.85));
    var sol = new T.DirectionalLight(0xffffff, 0.75); sol.position.set(2, 5, 3); escena.add(sol);

    var piel = new T.MeshStandardMaterial({ color: 0xcfd6d2, roughness: 0.75, metalness: 0.0 });
    var carcasa = new T.MeshStandardMaterial({ color: 0x1d6f8c, roughness: 0.45, metalness: 0.1 });
    var carcasaVidrio = new T.MeshStandardMaterial({ color: 0x1d6f8c, roughness: 0.4, transparent: true, opacity: 0.32,
                                                     side: T.DoubleSide, depthWrite: false });
    var tapa = new T.MeshStandardMaterial({ color: 0x2b3833, roughness: 0.6 });
    var anilloMat = new T.MeshStandardMaterial({ color: 0x1d6f8c, roughness: 0.35, metalness: 0.2 });

    var todo = new T.Group(); escena.add(todo);

    // antebrazo y su manga (TPU) con el modulo encima
    var brazo = new T.Mesh(new T.CylinderGeometry(0.3, 0.34, 2.3, 32), piel);
    brazo.rotation.z = Math.PI / 2; brazo.position.set(-1.75, -0.02, 0); todo.add(brazo);
    var manga = new T.Mesh(new T.CylinderGeometry(0.37, 0.4, 1.7, 32, 1, true, Math.PI * 0.15, Math.PI * 1.7), carcasaVidrio);
    manga.rotation.z = Math.PI / 2; manga.rotation.x = Math.PI; manga.position.set(-1.65, -0.02, 0); todo.add(manga);
    var modulo = new T.Mesh(new T.BoxGeometry(1.5, 0.42, 0.66), carcasa);
    modulo.position.set(-1.6, 0.5, 0); todo.add(modulo);
    var tapaMesh = new T.Mesh(new T.BoxGeometry(1.4, 0.05, 0.56), tapa);
    tapaMesh.position.set(-1.6, 0.735, 0); todo.add(tapaMesh);

    // nervio de luz: 7 LED sobre la tapa; su brillo sigue p' (el nivel que manda el orquestador)
    var leds = [];
    for (var i = 0; i < 7; i++) {
      var m = new T.MeshStandardMaterial({ color: 0x0b1210, emissive: 0x2a9fd0, emissiveIntensity: 0.0, roughness: 0.3 });
      var led = new T.Mesh(new T.SphereGeometry(0.045, 12, 8), m);
      led.position.set(-2.1 + i * 0.165, 0.775, 0.17); todo.add(led); leds.push(m);
    }
    var testigo = new T.MeshStandardMaterial({ color: 0x220a08, emissive: 0xff3b2f, emissiveIntensity: 0.0 });
    var testigoMesh = new T.Mesh(new T.SphereGeometry(0.06, 14, 10), testigo);
    testigoMesh.position.set(-1.0, 0.775, -0.17); todo.add(testigoMesh);

    // palma
    var palma = new T.Mesh(new T.BoxGeometry(0.98, 0.26, 0.9), piel);
    palma.position.set(0.0, 0.0, 0); todo.add(palma);
    var muneca = new T.Mesh(new T.CylinderGeometry(0.27, 0.3, 0.45, 24), piel);   // une la palma con el antebrazo
    muneca.rotation.z = Math.PI / 2; muneca.scale.set(1, 1, 1.45); muneca.position.set(-0.55, -0.01, 0); todo.add(muneca);
    [-0.33, -0.11, 0.11, 0.33].forEach(function (z) {                              // nudillos: redondean el borde
      var n = new T.Mesh(new T.SphereGeometry(0.105, 16, 12), piel); n.position.set(0.47, 0.0, z); todo.add(n);
    });
    var dorso = new T.Mesh(new T.BoxGeometry(0.55, 0.035, 0.74), carcasa);         // placa dorsal con las guias
    dorso.position.set(-0.08, 0.15, 0); todo.add(dorso);

    // dedos: [z, largos de las tres falanges]
    var dedosDef = [[-0.33, [0.40, 0.25, 0.20]], [-0.11, [0.45, 0.29, 0.22]], [0.11, [0.43, 0.27, 0.21]], [0.33, [0.34, 0.21, 0.18]]];
    var dedos = [];
    function falange(largo, radio) {
      var g = new T.Group();
      var hueso = new T.Mesh(new T.CylinderGeometry(radio * 0.92, radio, largo, 16), piel);
      hueso.rotation.z = Math.PI / 2; hueso.position.x = largo / 2; g.add(hueso);
      var bola = new T.Mesh(new T.SphereGeometry(radio, 16, 12), piel); g.add(bola);
      return g;
    }
    dedosDef.forEach(function (d) {
      var base = new T.Group(); base.position.set(0.5, 0.0, d[0]); todo.add(base);
      var juntas = [], padre = base;
      d[1].forEach(function (largo, k) {
        var j = falange(largo, 0.085 - k * 0.012);
        j.position.x = k === 0 ? 0 : d[1][k - 1];
        padre.add(j); juntas.push(j); padre = j;
      });
      var anillo = new T.Mesh(new T.TorusGeometry(0.085, 0.018, 8, 20), anilloMat);
      anillo.rotation.y = Math.PI / 2; anillo.position.x = d[1][2] * 0.45; juntas[2].add(anillo);
      var guia = new T.Mesh(new T.TorusGeometry(0.1, 0.016, 8, 20), anilloMat);
      guia.rotation.y = Math.PI / 2; guia.position.x = d[1][0] * 0.5; juntas[0].add(guia);
      var linea = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(), new T.Vector3(), new T.Vector3()]),
                             new T.LineBasicMaterial({ color: 0x1d6f8c }));
      todo.add(linea);
      dedos.push({ juntas: juntas, anillo: anillo, guia: guia, linea: linea, salida: new T.Vector3(-0.86, 0.5, d[0] * 0.55) });
    });
    // pulgar, al costado y en diagonal
    var pulgarBase = new T.Group(); pulgarBase.position.set(-0.22, -0.05, 0.42); pulgarBase.rotation.y = -0.62; pulgarBase.rotation.x = 0.35; todo.add(pulgarBase);
    var p1 = falange(0.34, 0.095); pulgarBase.add(p1);
    var p2 = falange(0.26, 0.085); p2.position.x = 0.34; p1.add(p2);

    // girar con el dedo (sin dependencias: un pivote y el arrastre)
    var giro = { y: -0.25, x: 0, arrastre: null };
    render.domElement.style.touchAction = 'pan-y';
    render.domElement.addEventListener('pointerdown', function (e) { giro.arrastre = [e.clientX, e.clientY, giro.y, giro.x]; });
    window.addEventListener('pointerup', function () { giro.arrastre = null; });
    window.addEventListener('pointermove', function (e) {
      if (!giro.arrastre) return;
      giro.y = giro.arrastre[2] + (e.clientX - giro.arrastre[0]) * 0.008;
      giro.x = Math.max(-0.5, Math.min(0.6, giro.arrastre[3] + (e.clientY - giro.arrastre[1]) * 0.005));
    });

    var anim = { desde: 0, hacia: 0, t0: 0, dur: 0.25 }, nivel = 0.5, tDestello = -10;
    function valor(t) {
      var u = anim.dur > 0 ? Math.min(1, (t - anim.t0) / anim.dur) : 1;
      return anim.desde + (anim.hacia - anim.desde) * (1 - Math.pow(1 - u, 3));   // ease-out: arranca de golpe
    }
    var tmp = new T.Vector3(), tmp2 = new T.Vector3();
    function cuadro() {
      var t = performance.now() / 1000, c = valor(t);
      todo.rotation.y = giro.y; todo.rotation.x = giro.x;
      dedos.forEach(function (d) {
        d.juntas[0].rotation.z = -1.25 * c; d.juntas[1].rotation.z = -1.6 * c; d.juntas[2].rotation.z = -1.0 * c;
        var pos = d.linea.geometry.attributes.position;
        todo.updateMatrixWorld();
        var a = d.salida, b = d.guia.getWorldPosition(tmp), f = d.anillo.getWorldPosition(tmp2);
        var inv = new T.Matrix4().copy(todo.matrixWorld).invert();
        b.applyMatrix4(inv); f.applyMatrix4(inv);
        pos.setXYZ(0, a.x, a.y, a.z); pos.setXYZ(1, 0.4, 0.2, a.z / 0.55); pos.setXYZ(2, b.x, b.y + 0.1, b.z); pos.setXYZ(3, f.x, f.y + 0.09, f.z);
        pos.needsUpdate = true;
      });
      p1.rotation.z = -0.9 * c; p2.rotation.z = -0.8 * c;
      leds.forEach(function (m, i) { m.emissiveIntensity = (i + 0.5) / 7 <= nivel ? 1.4 : 0.05; });
      testigo.emissiveIntensity = Math.max(0, 2.2 * (1 - (t - tDestello) / 0.4));
      render.render(escena, camara);
      requestAnimationFrame(cuadro);
    }
    function ajustar() {
      var w = contenedor.clientWidth, h = contenedor.clientHeight || w * 0.62;
      render.setSize(w, h, false); render.domElement.style.width = '100%'; render.domElement.style.height = '100%';
      camara.aspect = w / h; camara.updateProjectionMatrix();
    }
    if (window.ResizeObserver) new ResizeObserver(ajustar).observe(contenedor);
    ajustar(); requestAnimationFrame(cuadro);

    return {
      ir: function (angulo, ms) {
        var t = performance.now() / 1000;
        anim = { desde: valor(t), hacia: Math.max(0, Math.min(1, angulo)), t0: t, dur: Math.max(0.12, Math.min(2, (ms || 250) / 1000)) };
      },
      cierre: function () { return valor(performance.now() / 1000); },
      nervio: function (p) { if (p !== null && p !== undefined && !isNaN(p)) nivel = p; },
      destello: function () { tDestello = performance.now() / 1000; },
    };
  }
  window.Ortesis3D = { crear: crear };
})();

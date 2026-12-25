# Vista previa de la consola de ortesis-bci

Esta rama (`gh-pages`) solo publica una **vista previa** de la pantalla del operador de `app_web.py`.
Repite una sesión completa grabada contra el **gemelo digital** (`cerebro_sintetico.py`, EEG sintético y órtesis
simulada), **no de una persona**: CP1 a CP4 en GO y recuperación en 21 pasos tras la perturbación. La calibración se ve a 30× y el lazo a 4×.

- Sesión de origen: `resultados/sesion_real_20261224_192538_estado.jsonl` (24 de diciembre de 2026, commit 785379e).
- La página se armó pasando cada evento de esa sesión por `app_web.Resumen` y guardando la vista del operador.
- three.js r128 va en `vendor/` con su licencia MIT.

La consola en vivo **no puede salir de aquí**: lee el flujo LSL `Estado` de la laptop donde corre la sesión. Para usarla en vivo: `python app_web.py --red` en esa laptop (ver el README de `main`).

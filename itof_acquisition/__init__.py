"""Adquisición experimental cruda para la caracterización de ruido axial iToF.

Sensor : ifm O3D303 (352 x 264 px) vía ifm3dpy 1.x.
Alcance: SOLO adquisición. No hay promediado, filtrado, corrección ni modelos
de ruido en este paquete; cada frame se guarda tal como lo entrega el SDK.

Módulos
-------
config      Protocolo de campaña (C/V/T), validación de la configuración y rutas.
camera      Conexión, versiones, snapshot de configuración y extracción de frames.
pipeline    Productor (callback del SDK) -> cola acotada -> consumidor (escritor).
storage     HDF5 incremental (SWMR), JSON atómico y log CSV de eventos.
quality     Diagnóstico previo de ~50 frames (sin guardar en el dataset).
verify      Verificación posterior, resumen y manifiesto de campaña.
simulation  Cámara SIMULADA para pruebas sin hardware (nunca escribe en data/raw).
"""

__version__ = "1.0.0"
LAYOUT_VERSION = "itof-raw-h5-v1"

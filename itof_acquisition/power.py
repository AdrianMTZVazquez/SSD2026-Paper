"""Evita que Windows suspenda el equipo mientras se adquiere.

En portátiles con *Modern Standby* (S0ix) la red se suspende poco después de
apagarse la pantalla, aunque haya un proceso trabajando: el 2026-11-06 la T01 se
cortó así a los 17.7 min (frames hasta 14:53:06, salida de la suspensión a
14:54:36). ``SetThreadExecutionState`` con ES_SYSTEM_REQUIRED no basta en
Modern Standby; también hace falta ES_DISPLAY_REQUIRED (mantiene la pantalla
encendida, que es lo que dispara la suspensión). Cerrar la tapa sigue
suspendiendo el equipo: déjela abierta durante tomas largas.
"""

from __future__ import annotations

import contextlib
import sys
from typing import Iterator

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


@contextlib.contextmanager
def keep_awake(display: bool = True) -> Iterator[dict]:
    """Bloquea la suspensión por inactividad durante el bloque ``with``.

    Devuelve un dict con lo que se aplicó (para guardarlo en metadata). En otros
    sistemas operativos no hace nada.
    """
    state = {"platform": sys.platform, "keep_awake": False, "display_required": False}
    if sys.platform != "win32":
        yield state
        return
    import ctypes

    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | (ES_DISPLAY_REQUIRED if display else 0)
    kernel32 = ctypes.windll.kernel32
    previous = kernel32.SetThreadExecutionState(flags)
    state.update(keep_awake=previous != 0, display_required=display and previous != 0,
                 method="SetThreadExecutionState")
    try:
        yield state
    finally:
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)

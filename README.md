# Adquisición iToF O3D303 — ruido axial aleatorio

Notebook de **adquisición cruda** para la campaña de caracterización (C01–C05),
validación independiente (V01–V04) y estabilidad térmica (T01). No promedia, no
filtra y no corrige.

## Preparación

- Kernel: entorno conda **`PHD`** (`ifm3dpy 1.7.0`, `h5py 3.14`).
- Docker (`Calibration/compose.yaml`): la imagen trae `ifm3dpy==1.6.12` pero **no
  `h5py`**. Dentro del contenedor: `pip install h5py`. Si prefiere añadirlo al
  `Dockerfile`, hágalo usted (no lo modifiqué). El contenedor necesita ruta de
  red hacia la cámara.
- IP de la cámara: por defecto `169.254.246.5`, la misma de los notebooks de
  `Calibration`. Se puede cambiar con la variable de entorno `IFM3D_IP` o con
  `CAMERA_IP_OVERRIDE` en el notebook.

## Ejecución

Abra `01_iToF_Acquisition.ipynb` desde esta carpeta y siga las secciones en orden.
Por cada repetición: edite la Sección 2 y ejecute de la 2 a la 5. La Sección 5
pide escribir `ADQUIRIR`; ninguna campaña se ejecuta automáticamente.

## Datos guardados

```text
data/raw/<campaña>/<ID>_<dist>mm/rep_XX/
  frames.h5  metadata.json  camera_config.json  acquisition_log.csv  quality_report.json
data/raw/campaign_manifest.csv
```

- **Contenido de `frames.h5`**: `/frames/{z,x,y,radial_distance}` en mm con dtype
  nativo; `amplitude` y `norm_amplitude` en unidades del sensor (no son
  intensidad óptica); `confidence` con **todos** sus bits. Por frame también se
  guardan los tiempos de exposición, la temperatura de iluminación, el
  `frame_count` del sensor y los timestamps del sensor y del host.
- **Píxeles inválidos**: no se descartan. La validez se reconstruye con
  `confidence & 1`. Los ceros de distancia/XYZ en píxeles inválidos los pone el
  firmware de la cámara, no este código.
- **Longitud válida**: siempre la indica `/session/committed_frames`.
- **Timestamps**: `sensor_timestamp_us` sólo es reloj de la cámara si
  `sensor_timestamp_n >= 2`. Las pérdidas se detectan por saltos de
  `sensor_frame_count`, no por el jitter del host.

Lectura mínima:

```python
import h5py
with h5py.File(".../rep_01/frames.h5", "r") as f:
    n = int(f["session/committed_frames"][()])
    z = f["frames/z"][:n]                 # (N, 264, 352) int16, mm
    valid = (f["frames/confidence"][:n] & 1) == 0
```

## Interrupciones y recuperación

- **Botón ■ Interrupt (una vez)**: se detiene el stream, se vacía la cola a
  disco y se cierran los archivos. La sesión queda verificada como
  `INCOMPLETE`.
- **Caída del kernel o de la PC**: `frames.h5` usa HDF5 SWMR con *flush* cada
  50 frames o 2 s, así que es legible hasta el último *flush*. Use
  `committed_frames` como longitud y ejecute `verify_session(ruta)` (última
  sección del notebook).
- **Nunca se sobrescribe**: si `rep_XX` ya existe, la sesión no arranca. Para
  repetir, mueva o renombre la carpeta a mano, o use otra repetición.

## Pruebas (simuladas, sin cámara)

```bash
python -m unittest discover -s tests -v
```

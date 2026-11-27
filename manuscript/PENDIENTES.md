# Pendientes del manuscrito

1. Autores: confirmar lista, orden y autor de correspondencia.
2. Sec. III-B (Mounting, Target and Ground Truth): confirmar si el GT de C03–C05 y V01–V04 fue medido o es el nominal, el signo del desfase de 5.2 mm y que el objetivo es la pared.
3. Prueba de luz ambiente L01–L04 (en `config.PROTOCOL`, campaña `ambient`), a 1350 mm, DE NOCHE:
   - Antes: calentar la cámara ~40 min transmitiendo (T01: τ = 15 min). No mover cámara ni objetivo entre condiciones.
   - Importa el infrarrojo cercano (~850 nm), no la luz visible. Persiana cerrada en todas las condiciones.
     L01 todo apagado; L02 sólo luces LED del cuarto (control: casi sin IR, debería igualar a L01);
     L03 lámpara incandescente/halógena apuntando a la pared desde lejos (~2 m); L04 la misma lámpara cerca (~1 m).
     La lámpara fuera del campo de visión, sin apuntar a la lente y lejos del cuerpo de la cámara (calor).
   - Orden ABCD-DCBA: L01, L02, L03, L04 con 3 repeticiones cada una (`max_reps=3`), luego L04, L03, L02, L01
     con las otras 3. Esperar ~1 min tras cambiar la luz.
   - En cada lote poner en `extra`: `{"lighting": "...", "lamp": "<tipo y watts>", "lamp_to_wall_m": <m>,
     "lux_wall": <lux>, "lux_table": <lux>}` (los lux sólo como referencia relativa: el teléfono mide luz visible).
   - Predicciones del modelo físico σ² = K_(r,sup)/A² + σ0²: la amplitud no cambia (±1 %); L02 ≈ L01; σ de la
     exposición larga sube con la lámpara; σ de la corta casi no cambia; la mesa cambia menos que la pared.
   - Indicio previo: V04 (13:09–13:50 hora local) alterna entre dos niveles cada 1–6 min, compatible con nubes
     tapando el sol.

T01 completa (rep_01, 60 min, 34.6 → 39.2 °C); falta integrarla al manuscrito. La toma parcial cortada por la
suspensión de Windows queda fuera (`rep_01_incompleta_suspension_windows`).

Por decidir: cambiar el modelo central a σ(amplitud cruda) (ver `data/derived/metrics.json`, grupos
`noise_model.amplitude` y `calibration.dark_table_out_of_sample`).

Resuelto: autocorrelación de retardo 1 (`analysis/paper_extra.py`).

## Regenerar números y figuras

    python -m analysis.paper_figures   # modelo, mapas de régimen
    python -m analysis.paper_extra     # temperatura, Allan, autocorrelación, estados de V04
    python -m analysis.plane_averaging # sesgo y RMSE del plano vs frames promediados
    python -m analysis.runtime_check   # clasificación con un frame y tiempo de noise_map
    python -m analysis.error_histogram # histograma del error crudo vs normalizado por el modelo (V01–V04)
    python -m analysis.nll_comparison  # entropía cruzada (NLL) de modelos de ruido -> tables/tab_nll.tex
    python -m analysis.plane_validation # RMSE del plano: promediado medido vs modelo (V01–V04) -> tables/tab_plane_validation.tex
    python -m analysis.thermal_t01     # T01: temperatura, deriva por régimen, Allan -> fig_t01.pdf
    python -m analysis.nll_amplitude   # (GPU) modelos por amplitud tipo Belhedi vs el nuestro
    python -m analysis.t01_spatial     # (GPU) T01: exposición vs posición en la pendiente térmica; modo común
    python -m analysis.table_test      # (GPU) generalización a la mesa negra (requiere nll_amplitude)
    python -m analysis.metrics         # junta todo en data/derived/metrics.json (correr al final)
    cd manuscript && conda run -n latex tectonic main.tex

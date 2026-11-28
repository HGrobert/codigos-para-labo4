from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.stats import linregress

TAMANO_LETRA = 16
plt.rcParams.update(
    {
        "font.size": TAMANO_LETRA,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "xtick.labelsize": TAMANO_LETRA,
        "ytick.labelsize": TAMANO_LETRA,
        "legend.fontsize": TAMANO_LETRA,
        "mathtext.default": "bf",
    }
)

# ==============================================================================
# 1. PARÁMETROS (iguales a los de cada código original)
# ==============================================================================
NUM_ANGULOS = 256
SUAVIZADO_BORDE_PX = 3
UMBRAL_MAD_OUTLIERS = 5.0
UMBRAL_ABS_OUTLIER_MM = 0.15
RADIO_COLA_PROTEGIDA_MM = 2.5

# --- Experimento 1: agua ---
CONFIG_AGUA = dict(
    archivo="Tracking_IA_Evaporacion_agua_hasta_desaparecer_bis.npz",
    prefijo_claves="arr_",
    pixeles_por_mm=17.0793,
    fps=30.0,
    paso_frames=30,
    duracion_segundos=None,
    tiempo_inicio_s=200.0,
    ajuste_inicio_s=0.0,
    ajuste_fin_s=150.0,
    ventana_outliers=9,
    # estilo (datos / ajuste)
    color_datos="steelblue",
    color_ajuste="red",
    marcador_datos="o",
    tam_marcador=4,
    etiqueta_datos=r"Datos $A_0(t)$",
    etiqueta_ajuste="Ajuste lineal",
)

# --- Experimento 2: alcohol ---
CONFIG_ALCOHOL = dict(
    archivo="Tracking_IA_evaporacion_alcohol_COMPLETO.npz",
    prefijo_claves=None,  # selección genérica de contornos 2D
    pixeles_por_mm=5.9704,
    fps=30.0,
    paso_frames=None,
    duracion_segundos=142,
    tiempo_inicio_s=None,
    ajuste_inicio_s=None,  # None -> ajusta todos los datos válidos
    ajuste_fin_s=None,
    ventana_outliers=31,
    color_datos="#2ca02c",
    color_ajuste="#d95f02",
    marcador_datos=".",
    tam_marcador=6,
    etiqueta_datos=r"Datos experimentales $A_0(t)$",
    etiqueta_ajuste="Ajuste lineal",
)


# ==============================================================================
# 2. FUNCIONES
# ==============================================================================
def propiedades_poligono(x, y):
    x_sig = np.roll(x, -1)
    y_sig = np.roll(y, -1)
    cruz = x * y_sig - x_sig * y
    area_orientada = 0.5 * np.sum(cruz)
    area = float(np.abs(area_orientada))
    if area < 1e-12:
        return 0.0, float(np.mean(x)), float(np.mean(y))
    xc = float(np.sum((x + x_sig) * cruz) / (6.0 * area_orientada))
    yc = float(np.sum((y + y_sig) * cruz) / (6.0 * area_orientada))
    return area, xc, yc


def contorno_a_polar_estable(x_mm, y_mm, xc, yc, angulos_grilla, suavizado_pts=3):
    if suavizado_pts > 1 and len(x_mm) > suavizado_pts * 2:
        x_s = uniform_filter1d(x_mm, size=suavizado_pts, mode="wrap")
        y_s = uniform_filter1d(y_mm, size=suavizado_pts, mode="wrap")
    else:
        x_s, y_s = x_mm, y_mm

    r = np.hypot(x_s - xc, y_s - yc)
    theta = np.arctan2(y_s - yc, x_s - xc)

    num_bins = len(angulos_grilla)
    ancho_bin = 2.0 * np.pi / num_bins
    theta_desp = (theta - (angulos_grilla[0] - 0.5 * ancho_bin)) % (2.0 * np.pi)
    indices_bin = np.floor(theta_desp / ancho_bin).astype(int) % num_bins

    r_binned = np.full(num_bins, np.nan)
    for b in range(num_bins):
        vals = r[indices_bin == b]
        if vals.size > 0:
            r_binned[b] = np.median(vals)

    validos = np.isfinite(r_binned)
    if np.count_nonzero(validos) < 4:
        return np.full(num_bins, np.nan)

    if not np.all(validos):
        ang_val = angulos_grilla[validos]
        rad_val = r_binned[validos]
        ang_ext = np.concatenate(([ang_val[-1] - 2.0 * np.pi], ang_val, [ang_val[0] + 2.0 * np.pi]))
        rad_ext = np.concatenate(([rad_val[-1]], rad_val, [rad_val[0]]))
        r_binned = np.interp(angulos_grilla, ang_ext, rad_ext)
    return r_binned


def radio_medio_A0(radios_por_medicion, angulos):
    """Modo 0 de Fourier: A_0 = (1/2π) ∫ R(θ) dθ (NaN si el contorno es inválido)."""
    d_theta = 2.0 * np.pi / radios_por_medicion.shape[1]
    A0 = np.full(radios_por_medicion.shape[0], np.nan)
    validos = np.all(np.isfinite(radios_por_medicion), axis=1)
    A0[validos] = radios_por_medicion[validos].sum(axis=1) * d_theta / (2.0 * np.pi)
    return A0


def filtrar_outliers(radios, ventana):
    mascara = np.isfinite(radios)
    idx = np.flatnonzero(mascara)
    if idx.size < 5:
        return mascara

    r_val = radios[idx]
    mediana = median_filter(r_val, size=ventana, mode="nearest")
    desv = np.abs(r_val - mediana)
    mad = median_filter(desv, size=ventana, mode="nearest")

    inicio_cola = np.flatnonzero(mediana <= RADIO_COLA_PROTEGIDA_MM)
    es_cola = (np.arange(r_val.size) >= inicio_cola[0]) if inicio_cola.size else np.zeros_like(r_val, dtype=bool)

    umbral = np.maximum(UMBRAL_MAD_OUTLIERS * 1.4826 * mad, UMBRAL_ABS_OUTLIER_MM)
    outliers = (desv > umbral) & ~es_cola
    mascara[idx[outliers]] = False
    return mascara


def procesar_experimento(cfg):
    """Devuelve t_val, r_val, pendiente, intercepto y el eje temporal para dibujar la recta."""
    ruta = Path(cfg["archivo"])
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {cfg['archivo']}")

    angulos = np.linspace(-np.pi, np.pi, NUM_ANGULOS, endpoint=False)
    escala_mm_px = 1.0 / cfg["pixeles_por_mm"]
    radios = []

    with np.load(ruta) as datos:
        if cfg["prefijo_claves"] is not None:
            claves = sorted(
                [k for k in datos.files if k.startswith(cfg["prefijo_claves"])],
                key=lambda k: int(k.split("_")[1]),
            )
        else:
            ignoradas = {"tiempos_s", "relacion_aspecto", "fps", "escala"}
            claves = sorted(
                [k for k in datos.files
                 if k not in ignoradas and datos[k].ndim == 2 and datos[k].shape[1] >= 2],
                key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 0,
            )
        if not claves:
            raise ValueError(f"No hay contornos 2D válidos. Claves: {datos.files}")

        tiempos_archivo = np.asarray(datos["tiempos_s"], dtype=float) if "tiempos_s" in datos.files else None

        for clave in claves:
            borde = datos[clave]
            if len(borde) >= 4:
                x_mm = borde[:, 0] * escala_mm_px
                y_mm = borde[:, 1] * escala_mm_px
                _, xc, yc = propiedades_poligono(x_mm, y_mm)
                radios.append(
                    contorno_a_polar_estable(x_mm, y_mm, xc, yc, angulos, SUAVIZADO_BORDE_PX)
                )
            else:
                radios.append(np.full(NUM_ANGULOS, np.nan))

    radios = np.asarray(radios)
    n = len(radios)

    # Eje temporal (misma lógica que cada código original)
    if tiempos_archivo is not None and len(tiempos_archivo) == n:
        t = tiempos_archivo
    elif cfg["duracion_segundos"] is not None and n > 1:
        t = np.arange(n) * (cfg["duracion_segundos"] / (n - 1))
    elif cfg["paso_frames"] is not None:
        t = np.arange(n) * cfg["paso_frames"] / float(cfg["fps"])
    else:
        t = np.arange(n) / float(cfg["fps"])

    # Recorte temporal (solo si corresponde)
    if cfg["tiempo_inicio_s"] is not None:
        m = np.isfinite(t) & (t >= cfg["tiempo_inicio_s"])
        if np.count_nonzero(m) < 10:
            raise ValueError("TIEMPO_INICIO_S deja menos de 10 mediciones.")
        t = t[m] - cfg["tiempo_inicio_s"]
        radios = radios[m]

    A0 = radio_medio_A0(radios, angulos)
    mascara_valida = filtrar_outliers(A0, cfg["ventana_outliers"]) & np.isfinite(t)
    t_val = t[mascara_valida]
    r_val = A0[mascara_valida]

    # Intervalo de ajuste
    if cfg["ajuste_inicio_s"] is not None and cfg["ajuste_fin_s"] is not None:
        m_aj = (t_val >= cfg["ajuste_inicio_s"]) & (t_val <= cfg["ajuste_fin_s"])
        t_aj, r_aj = t_val[m_aj], r_val[m_aj]
        if len(t_aj) < 10:
            raise ValueError("El intervalo de ajuste deja menos de 10 mediciones.")
        t_recta = np.linspace(
            cfg["ajuste_inicio_s"], max(cfg["ajuste_fin_s"], float(np.nanmax(t_val))), 500
        )
    else:
        t_aj, r_aj = t_val, r_val
        t_recta = t_val

    ajuste = linregress(t_aj, r_aj)
    return t_val, r_val, ajuste.slope, ajuste.intercept, t_recta


# ==============================================================================
# 3. GRÁFICO SUPERPUESTO
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)

for cfg in (CONFIG_AGUA, CONFIG_ALCOHOL):
    t_val, r_val, pend, interc, t_recta = procesar_experimento(cfg)
    print(f"{cfg['archivo']}: pendiente = {pend:.6g} mm/s, intercepto = {interc:.6g} mm")

    ax.plot(
        t_val, r_val, cfg["marcador_datos"], color=cfg["color_datos"],
        markersize=cfg["tam_marcador"], alpha=0.75, linestyle="None",
        label=cfg["etiqueta_datos"],
    )
    ax.plot(
        t_recta, interc + pend * t_recta, "-", color=cfg["color_ajuste"],
        linewidth=2, label=cfg["etiqueta_ajuste"],
    )

ax.set_xlabel("Tiempo (s)")
ax.set_ylabel(r"Radio medio $A_0$ (mm)")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="best")

plt.show()
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import spectrogram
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
# 1. PARÁMETROS DE CONFIGURACIÓN (Editar según el video / experimento)
# ==============================================================================
ARCHIVO_NPZ = "Tracking_IA_modo2_agua_4.npz"

FPS = 30.0                   # Fotogramas por segundo de la cámara
DURACION_SEGUNDOS = 82       # Si es None, usa FPS. Si pones un número (ej. 45.0), recalcula el dt real.
PIXELES_POR_MM = 7.5    # Escala espacial (px / mm)

NUM_ANGULOS = 256            # Puntos de grilla angular en [-pi, pi) para las integrales
MODO_MAXIMO = 8              # 8 primeros modos (n = 1..8) para el panel de barras
MODOS_SUPERPUESTOS = [2, 3, 4, 5, 6]  # Modos para evolución temporal, vs A0 y fases

# Limpieza de contorno y outliers
SUAVIZADO_BORDE_PX = 3
VENTANA_OUTLIERS = 31
UMBRAL_MAD_OUTLIERS = 5.0
UMBRAL_ABS_OUTLIER_MM = 0.15
RADIO_COLA_PROTEGIDA_MM = 2.5

# Espectrograma (gráfico 7)
VENTANA_ESPECTROGRAMA_S = 2.0   # Ventana temporal (s): más larga = mejor resolución en frecuencia, peor en tiempo
RANGO_DB_ESPECTROGRAMA = 40.0   # Rango dinámico mostrado (dB por debajo del máximo de cada panel)

# Exportación opcional de la animación
GUARDAR_VIDEO = False
NOMBRE_VIDEO = "analisis_modal_agua.mp4"


# ==============================================================================
# 2. FUNCIONES DE GEOMETRÍA E INTEGRACIÓN ESPECTRAL
# ==============================================================================
def propiedades_poligono(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Calcula área y centroide de área (xc, yc) exacto mediante Teorema de Green."""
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


def contorno_a_polar_estable(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    xc: float,
    yc: float,
    angulos_grilla: np.ndarray,
    suavizado_pts: int = 3,
) -> np.ndarray:
    """
    Convierte (x, y) a R(theta) uniforme manejando contornos no suaves o
    con múltiples valores de radio para un mismo ángulo theta.
    """
    if suavizado_pts > 1 and len(x_mm) > suavizado_pts * 2:
        x_s = uniform_filter1d(x_mm, size=suavizado_pts, mode="wrap")
        y_s = uniform_filter1d(y_mm, size=suavizado_pts, mode="wrap")
    else:
        x_s, y_s = x_mm, y_mm

    dx = x_s - xc
    dy = y_s - yc
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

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


def calcular_modos_fourier(
    radios_por_frame: np.ndarray,
    angulos: np.ndarray,
    modo_maximo: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula A_n(t) y phi_n(t) por integración trapezoidal periódica:
        R(theta, t) = sum_{n=0}^{N} A_n(t) cos(n*theta - phi_n(t))
    """
    num_frames, num_angulos = radios_por_frame.shape
    d_theta = 2.0 * np.pi / num_angulos

    amplitudes = np.full((modo_maximo + 1, num_frames), np.nan)
    fases = np.full((modo_maximo + 1, num_frames), np.nan)
    reconstruccion = np.full_like(radios_por_frame, np.nan)

    modos = np.arange(modo_maximo + 1)[:, np.newaxis]
    cos_base = np.cos(modos * angulos[np.newaxis, :])
    sin_base = np.sin(modos * angulos[np.newaxis, :])

    validos = np.all(np.isfinite(radios_por_frame), axis=1)
    R_val = radios_por_frame[validos]

    I_c = (R_val @ cos_base.T) * d_theta
    I_s = (R_val @ sin_base.T) * d_theta

    # Modo n = 0 (phi_0 = 0)
    A0 = I_c[:, 0] / (2.0 * np.pi)
    amplitudes[0, validos] = A0
    fases[0, validos] = 0.0

    # Modos n >= 1
    Am = np.hypot(I_c[:, 1:], I_s[:, 1:]) / np.pi
    phim = np.arctan2(I_s[:, 1:], I_c[:, 1:])

    amplitudes[1:, validos] = Am.T
    fases[1:, validos] = phim.T

    R_rec_val = (
        A0[:, np.newaxis]
        + (I_c[:, 1:] / np.pi) @ cos_base[1:, :]
        + (I_s[:, 1:] / np.pi) @ sin_base[1:, :]
    )
    reconstruccion[validos] = R_rec_val

    return amplitudes, fases, reconstruccion


def filtrar_outliers(radios: np.ndarray) -> np.ndarray:
    """Filtra saltos espurios del tracker respetando la caída final de evaporación."""
    mascara = np.isfinite(radios)
    idx = np.flatnonzero(mascara)
    if idx.size < 5:
        return mascara

    r_val = radios[idx]
    mediana = median_filter(r_val, size=VENTANA_OUTLIERS, mode="nearest")
    desv = np.abs(r_val - mediana)
    mad = median_filter(desv, size=VENTANA_OUTLIERS, mode="nearest")

    inicio_cola = np.flatnonzero(mediana <= RADIO_COLA_PROTEGIDA_MM)
    es_cola = (np.arange(r_val.size) >= inicio_cola[0]) if inicio_cola.size else np.zeros_like(r_val, dtype=bool)

    umbral = np.maximum(UMBRAL_MAD_OUTLIERS * 1.4826 * mad, UMBRAL_ABS_OUTLIER_MM)
    outliers = (desv > umbral) & ~es_cola
    mascara[idx[outliers]] = False
    return mascara


def calcular_espectrograma(
    t_arr: np.ndarray,
    y_arr: np.ndarray,
    fs: float,
    ventana_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Espectrograma (densidad espectral de potencia) de una serie y(t).
    Como el filtro de outliers deja huecos, primero se interpola linealmente
    sobre una grilla temporal uniforme de frecuencia de muestreo `fs`.
    Se resta la tendencia lineal en cada ventana para que la caída lenta
    del radio no domine el espectro en f ≈ 0.
    Devuelve (frecuencias [Hz], tiempos [s], PSD).
    """
    t_uni = np.arange(t_arr[0], t_arr[-1], 1.0 / fs)
    y_uni = np.interp(t_uni, t_arr, y_arr)
    nperseg = min(int(round(ventana_s * fs)), len(y_uni))
    f, tt, sxx = spectrogram(
        y_uni,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=int(0.875 * nperseg),
        nfft=4 * nperseg,
        detrend="linear",
        mode="psd",
    )
    return f, tt + t_uni[0], sxx


def error_pendiente_newey_west(t_arr: np.ndarray, res: np.ndarray, max_lag: int | None = None) -> tuple[float, float]:
    """
    Calcula el error estándar robusto de la pendiente (Newey-West HAC)
    ante heterocedasticidad y autocorrelación serial en los residuos.
    Retorna (stderr_hac, factor_inflacion_error).
    """
    n = len(t_arr)
    if max_lag is None:
        # Regla estándar de Newey-West (1994) para selección automática de rezagos
        max_lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))

    dt_centrado = t_arr - np.mean(t_arr)
    sxx = np.sum(dt_centrado ** 2)
    u = dt_centrado * res  # Score de cada observación

    gamma_0 = np.sum(u ** 2)
    varianza_score = gamma_0

    for lag in range(1, max_lag + 1):
        peso = 1.0 - lag / (max_lag + 1.0)
        gamma_lag = np.sum(u[lag:] * u[:-lag])
        varianza_score += 2.0 * peso * gamma_lag

    varianza_score = max(varianza_score, gamma_0)
    var_pendiente_hac = varianza_score / (sxx ** 2)
    stderr_hac = float(np.sqrt(var_pendiente_hac))

    var_pendiente_ols = (np.sum(res ** 2) / (n - 2)) / sxx
    factor_inflacion = float(np.sqrt(var_pendiente_hac / var_pendiente_ols))
    return stderr_hac, factor_inflacion


# ==============================================================================
# 3. CARGA DEL ARCHIVO ÚNICO Y CÁLCULO ESPECTRAL
# ==============================================================================
ruta_archivo = Path(ARCHIVO_NPZ)
if not ruta_archivo.exists():
    raise FileNotFoundError(f"No se encontró el archivo: {ARCHIVO_NPZ}")

angulos = np.linspace(-np.pi, np.pi, NUM_ANGULOS, endpoint=False)
escala_mm_px = 1.0 / PIXELES_POR_MM

areas_mm2 = []
radios_por_frame = []

with np.load(ruta_archivo) as datos:
    claves_ignoradas = {"tiempos_s", "relacion_aspecto", "fps", "escala"}
    claves = sorted(
        [
            k for k in datos.files
            if k not in claves_ignoradas and datos[k].ndim == 2 and datos[k].shape[1] >= 2
        ],
        key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 0,
    )
    if not claves:
        raise ValueError(f"No se encontraron contornos 2D válidos. Claves en el .npz: {datos.files}")

    tiempos_archivo = np.asarray(datos["tiempos_s"], dtype=float) if "tiempos_s" in datos.files else None

    for clave in claves:
        borde = datos[clave]
        if len(borde) >= 4:
            x_mm = borde[:, 0] * escala_mm_px
            y_mm = borde[:, 1] * escala_mm_px
            area, xc, yc = propiedades_poligono(x_mm, y_mm)
            r_theta = contorno_a_polar_estable(
                x_mm, y_mm, xc, yc, angulos, suavizado_pts=SUAVIZADO_BORDE_PX
            )
            areas_mm2.append(area)
            radios_por_frame.append(r_theta)
        else:
            areas_mm2.append(np.nan)
            radios_por_frame.append(np.full(NUM_ANGULOS, np.nan))

num_frames = len(areas_mm2)
areas_mm2 = np.asarray(areas_mm2)
radios_por_frame = np.asarray(radios_por_frame)

if tiempos_archivo is not None and len(tiempos_archivo) == num_frames:
    t = tiempos_archivo
    fps_efectivo = 1.0 / float(np.median(np.diff(t))) if num_frames > 1 else float(FPS)
    origen_tiempo = "tiempos_s del archivo"
elif DURACION_SEGUNDOS is not None and num_frames > 1:
    fps_efectivo = (num_frames - 1) / float(DURACION_SEGUNDOS)
    t = np.arange(num_frames) / fps_efectivo
    origen_tiempo = f"recalculado con DURACION_SEGUNDOS={DURACION_SEGUNDOS} s"
else:
    fps_efectivo = float(FPS)
    t = np.arange(num_frames) / fps_efectivo
    origen_tiempo = f"FPS fijo ({FPS} Hz)"

# Cálculo de amplitudes y fases
amplitudes_modales, fases_modales, radios_reconstruidos = calcular_modos_fourier(
    radios_por_frame, angulos, MODO_MAXIMO
)

A0 = amplitudes_modales[0]  # Modo 0: radio medio R_0(t)
mascara_valida = filtrar_outliers(A0) & np.isfinite(t)

# Desenrollado continuo de fases phi_n(t)
fases_desenrolladas = np.full_like(fases_modales, np.nan)
idx_validos = np.flatnonzero(mascara_valida)
for m in range(1, MODO_MAXIMO + 1):
    fases_desenrolladas[m, idx_validos] = np.unwrap(fases_modales[m, idx_validos])

# ------------------------------------------------------------------------------
# GRÁFICO 8: Evolución temporal del radio equivalente R(theta=0, t) y su FFT
# ------------------------------------------------------------------------------
idx_theta0 = int(np.argmin(np.abs(angulos)))  # Índice exacto correspondiente a theta = 0
r_eq = radios_por_frame[:, idx_theta0]

mascara_req = filtrar_outliers(r_eq) & np.isfinite(t) & np.isfinite(r_eq)
t_req = t[mascara_req]
r_req_val = r_eq[mascara_req]

# Interpolación a grilla temporal uniforme y remoción de tendencia lineal (evaporación) para la FFT
t_uni = np.arange(t_req[0], t_req[-1], 1.0 / fps_efectivo)
r_uni = np.interp(t_uni, t_req, r_req_val)

ajuste_req = linregress(t_uni, r_uni)
r_detrend = r_uni - (ajuste_req.intercept + ajuste_req.slope * t_uni)

ventana_fft = np.hanning(len(r_detrend))
espectro = np.fft.rfft(r_detrend * ventana_fft)
frecuencias_fft = np.fft.rfftfreq(len(r_detrend), d=1.0 / fps_efectivo)
amplitud_fft = 2.0 * np.abs(espectro) / np.sum(ventana_fft)

fig_req, (ax_req_t, ax_req_fft) = plt.subplots(2, 1, figsize=(10, 8))

# Panel superior: R(theta = 0, t) vs tiempo
ax_req_t.plot(
    t_req,
    r_req_val,
    color="#31688e",
    lw=1.2,
    label=r"Radio equivalente $R(\theta = 0, t)$",
)
ax_req_t.set_xlabel(r"Tiempo (s)")
ax_req_t.set_ylabel(r"Radio $R(\theta=0)$ (mm)")
ax_req_t.grid(True, linestyle="--", alpha=0.4)
ax_req_t.legend(loc="upper right")

# Panel inferior: Transformada de Fourier (espectro de amplitud)
ax_req_fft.plot(
    frecuencias_fft[1:],
    amplitud_fft[1:],
    color="#440154",
    lw=1.3,
    label=r"FFT de $R(\theta = 0, t)$ (sin tendencia)",
)
ax_req_fft.set_xlim(0, fps_efectivo / 2.0)
ax_req_fft.set_xlabel(r"Frecuencia (Hz)")
ax_req_fft.set_ylabel(r"Amplitud FFT (mm)")
ax_req_fft.grid(True, linestyle="--", alpha=0.4)
ax_req_fft.legend(loc="upper right")

fig_req.tight_layout()

plt.show()
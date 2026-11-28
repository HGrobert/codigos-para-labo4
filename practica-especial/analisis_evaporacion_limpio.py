from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import spectrogram
from scipy.stats import linregress

# Tamaño global de letra para todos los gráficos (incluye ejes, marcas y leyendas).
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
ARCHIVO_NPZ = "Tracking_IA_modo2_agua_1.npz"

FPS = 30.0                   # Fotogramas por segundo de la cámara
DURACION_SEGUNDOS = 50       # Si es None, usa FPS. Si pones un número (ej. 45.0), recalcula el dt real.
PIXELES_POR_MM = 16.1992     # Escala espacial (px / mm)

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


# ==============================================================================
# 4. AJUSTE LINEAL DEL RADIO (MODO 0) CON DIAGNÓSTICO DE AUTOCORRELACIÓN
# ==============================================================================
t_val = t[mascara_valida]
r_val = A0[mascara_valida]
N_val = len(t_val)
gl = N_val - 2

ajuste = linregress(t_val, r_val)
r_ajustado = ajuste.intercept + ajuste.slope * t_val
residuos = r_val - r_ajustado
r_cuadrado = ajuste.rvalue ** 2
ssr = float(np.sum(residuos ** 2))

# 1) Dispersión residual real del ajuste (a posteriori)
sigma_residual = float(np.sqrt(ssr / gl)) if gl > 0 else np.nan

# 2) Ruido instrumental de alta frecuencia (diferencias de 2do orden)
if N_val > 3:
    segunda_dif = r_val[2:] - 2.0 * r_val[1:-1] + r_val[:-2]
    sigma_inst = float(np.sqrt(np.sum(segunda_dif ** 2) / (6.0 * gl)))
    razon_dispersion = sigma_residual / sigma_inst
else:
    sigma_inst = np.nan
    razon_dispersion = np.nan

# 3) Diagnóstico de autocorrelación serial en los residuos
if N_val > 5:
    durbin_watson = float(np.sum(np.diff(residuos) ** 2) / ssr)
    rho_1 = float(np.corrcoef(residuos[:-1], residuos[1:])[0, 1])
    stderr_hac, factor_hac = error_pendiente_newey_west(t_val, residuos)
    n_efectivo = N_val / (factor_hac ** 2)
else:
    durbin_watson = np.nan
    rho_1 = np.nan
    stderr_hac = ajuste.stderr
    factor_hac = 1.0
    n_efectivo = float(N_val)

err_rel_ols = 100.0 * abs(ajuste.stderr / ajuste.slope)
err_rel_hac = 100.0 * abs(stderr_hac / ajuste.slope)

print("=" * 68)
print(f"AJUSTE LINEAL DEL RADIO MEDIO A_0(t) — {ARCHIVO_NPZ}")
print("=" * 68)
print(f"  Eje temporal:                  {origen_tiempo}")
print(f"  Frames válidos:                {N_val} / {num_frames} (N_eff ≈ {n_efectivo:.1f})")
print(f"  FPS efectivo:                  {fps_efectivo:.4f} Hz")
print("-" * 68)
print(f"  Pendiente (dR0/dt):            {ajuste.slope:.6g} mm/s")
print(f"    ± Error OLS (asume indep.):  {ajuste.stderr:.6g} mm/s  ({err_rel_ols:.2f}%)")
print(f"    ± Error HAC (Newey-West):    {stderr_hac:.6g} mm/s  ({err_rel_hac:.2f}%)")
print(f"  Intercepto R0(0):              {ajuste.intercept:.6g} ± {ajuste.intercept_stderr:.6g} mm")
print("-" * 68)
print(f"  R cuadrado (R²):               {r_cuadrado:.6f}")
print(f"  Suma residuos² (SSR):          {ssr:.6g} mm²")
print(f"  Dispersión residual (s_res):   {sigma_residual:.6g} mm")
print(f"  Ruido instrumental (σ_inst):   {sigma_inst:.6g} mm")
print(f"  Ratio s_res / σ_inst:          {razon_dispersion:.2f}x  (>1.5 indica curvatura/no-linealidad)")
print(f"  Autocorrelación lag-1 (ρ₁):    {rho_1:.4f}  (Durbin-Watson = {durbin_watson:.4f}; ideal = 2.0)")
print("=" * 68)


# ==============================================================================
# 5. GRÁFICOS SOLICITADOS (Paleta Viridis / Plasma)
# ==============================================================================
paleta_modos = plt.get_cmap("plasma")(np.linspace(0.1, 0.85, len(MODOS_SUPERPUESTOS)))

# ------------------------------------------------------------------------------
# GRÁFICOS 1 Y 2: Animación (Izquierda: Polar | Medio/Derecha: 8 primeros modos)
# ------------------------------------------------------------------------------
fig_anim = plt.figure(figsize=(13, 5.8))

ax_polar = fig_anim.add_subplot(1, 2, 1, projection="polar")
ax_polar.set_theta_direction(-1)  # Hace que theta crezca en sentido horario (eje Y hacia abajo, como en video)
ax_barras = fig_anim.add_subplot(1, 2, 2)

r_lim = float(np.nanpercentile(radios_por_frame, 99.5)) * 1.15
ax_polar.set_ylim(0, r_lim)
ax_polar.set_rlabel_position(135)
ax_polar.tick_params(axis="y", labelsize=10, pad=2)
linea_gota, = ax_polar.plot([], [], color="#440154", alpha=0.6, lw=2.5, label="Borde medido")
linea_suma, = ax_polar.plot([], [], color="#fdae61", lw=1.6, label=f"Suma modos 0–{MODO_MAXIMO}")
texto_info = ax_polar.text(
    0.02,
    0.98,
    "",
    transform=ax_polar.transAxes,
    fontsize=TAMANO_LETRA,
    fontweight="bold",
    ha="left",
    va="top",
)
ax_polar.legend(loc="lower right", bbox_to_anchor=(1.22, -0.12))

modos_8 = np.arange(1, MODO_MAXIMO + 1)
colores_8 = plt.get_cmap("viridis")(np.linspace(0.15, 0.9, len(modos_8)))
barras = ax_barras.bar(modos_8, np.zeros(len(modos_8)), color=colores_8, edgecolor="black", linewidth=0.5)
ax_barras.set_xticks(modos_8)
ax_barras.set_xlim(0.3, MODO_MAXIMO + 0.7)
amp_max_8 = max(float(np.nanmax(amplitudes_modales[1:, mascara_valida])), 1e-2)
ax_barras.set_ylim(0, amp_max_8 * 1.15)
ax_barras.set_xlabel("Modo espacial n")
ax_barras.set_ylabel(r"Amplitud A_n (mm)")
ax_barras.grid(axis="y", linestyle="--", alpha=0.4)


def actualizar_animacion(frame: int):
    ang_c = np.append(angulos, angulos[0])
    r_med_c = np.append(radios_por_frame[frame], radios_por_frame[frame, 0])
    r_rec_c = np.append(radios_reconstruidos[frame], radios_reconstruidos[frame, 0])

    linea_gota.set_data(ang_c, r_med_c)
    linea_suma.set_data(ang_c, r_rec_c)
    texto_info.set_text(f"t = {t[frame]:.2f} s   |   R₀ = {A0[frame]:.2f} mm")

    for barra, amp in zip(barras, amplitudes_modales[1:, frame]):
        barra.set_height(float(amp) if np.isfinite(amp) else 0.0)

    return (linea_gota, linea_suma, texto_info, *barras)


anim = animation.FuncAnimation(
    fig_anim,
    actualizar_animacion,
    frames=num_frames,
    interval=1000.0 / fps_efectivo,
    blit=False,
)
fig_anim.tight_layout()
if GUARDAR_VIDEO:
    anim.save(NOMBRE_VIDEO, writer="ffmpeg", fps=fps_efectivo, dpi=150)

# ------------------------------------------------------------------------------
# GRÁFICO 3: Amplitudes en función del tiempo (plot independiente)
# ------------------------------------------------------------------------------
fig_amp_t, ejes_amp = plt.subplots(len(MODOS_SUPERPUESTOS), 1, figsize=(10, 9), sharex=True)

for ax, m, col in zip(ejes_amp, MODOS_SUPERPUESTOS, paleta_modos):
    ax.plot(t_val, amplitudes_modales[m, mascara_valida], color=col, lw=1.1, label=f"Modo n = {m}")
    ax.set_ylabel(rf"$A_{m}$ (mm)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

ejes_amp[-1].set_xlabel(r"Tiempo (s)")
fig_amp_t.tight_layout()

# ------------------------------------------------------------------------------
# GRÁFICO 4: Modos 2, 3, 4, 5 y 6 superpuestos en función del Modo 0 (A_0)
# ------------------------------------------------------------------------------
fig_vs_a0, ax_vs_a0 = plt.subplots(figsize=(10, 6))

orden_a0 = np.argsort(r_val)
a0_ordenado = r_val[orden_a0]

for m, col in zip(MODOS_SUPERPUESTOS, paleta_modos):
    am_ordenado = amplitudes_modales[m, mascara_valida][orden_a0]
    ax_vs_a0.plot(
        a0_ordenado,
        am_ordenado,
        color=col,
        lw=1.1,
        alpha=0.85,
        label=f"Modo n = {m}",
    )

ax_vs_a0.set_xlabel(r"$A_0$ [Radio medio] (mm)")
ax_vs_a0.set_ylabel(r"Amplitud modal $A_n$ (mm)")
ax_vs_a0.invert_xaxis()  # Evaporación avanza de izquierda a derecha (radio decreciente)
ax_vs_a0.grid(True, linestyle="--", alpha=0.4)
ax_vs_a0.legend()
fig_vs_a0.tight_layout()

# ------------------------------------------------------------------------------
# GRÁFICO 5: Evolución del Modo 0 en función del tiempo + Ajuste Lineal
# ------------------------------------------------------------------------------
fig_modo0, ax_modo0 = plt.subplots(figsize=(10, 5.5))

ax_modo0.plot(
    t_val,
    r_val,
    marker=".",
    linestyle="None",
    markersize=3.5,
    color="#31688e",
    alpha=0.75,
    label=r"Datos experimentales $A_0(t)$",
)
ax_modo0.plot(
    t_val,
    r_ajustado,
    color="#d95f02",
    lw=2.0,
    label=(
        r"Ajuste lineal"
    ),
)
ax_modo0.set_xlabel(r"Tiempo (s)")
ax_modo0.set_ylabel(r"Amplitud Modo 0 / Radio medio (mm)")
ax_modo0.grid(True, linestyle="--", alpha=0.4)
ax_modo0.legend(loc="upper right")
fig_modo0.tight_layout()

# ------------------------------------------------------------------------------
# GRÁFICO EXTRA SOLICITADO: Residuos del ajuste lineal
# ------------------------------------------------------------------------------
fig_res, ax_res = plt.subplots(figsize=(10, 4.5))

ax_res.axhline(0.0, color="black", linestyle="--", lw=1.0)
ax_res.plot(
    t_val,
    residuos,
    marker=".",
    linestyle="None",
    markersize=3.5,
    color="#21918c",
    alpha=0.8,
    label=(
        f"Residuos"
    ),
)
ax_res.set_xlabel(r"Tiempo (s)")
ax_res.set_ylabel(r"Residuo (mm)")
ax_res.grid(True, linestyle="--", alpha=0.4)
ax_res.legend(loc="upper right")
fig_res.tight_layout()

# ------------------------------------------------------------------------------
# GRÁFICO 6: Evolución de las fases phi_n(t) en función del tiempo
# ------------------------------------------------------------------------------
fig_fases, ejes_fases = plt.subplots(len(MODOS_SUPERPUESTOS), 1, figsize=(10, 9), sharex=True)
fig_fases.suptitle(r"Evolución de la fase $\phi_n(t)$ en función del tiempo")

for ax, m, col in zip(ejes_fases, MODOS_SUPERPUESTOS, paleta_modos):
    ax.plot(t_val, fases_desenrolladas[m, mascara_valida], color=col, lw=1.1, label=f"Fase $\\phi_{m}(t)$")
    ax.set_ylabel(rf"$\phi_{m}$ (rad)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

ejes_fases[-1].set_xlabel(r"Tiempo (s)")
fig_fases.tight_layout()

# ------------------------------------------------------------------------------
# GRÁFICO 7: Espectrogramas (columna izq.: A_n(t) | columna der.: A_n·cos(φ_n), con signo)
# ------------------------------------------------------------------------------
fig_esp, ejes_esp = plt.subplots(
    len(MODOS_SUPERPUESTOS), 2, figsize=(14, 11), sharex=True, sharey=True, squeeze=False
)
fig_esp.suptitle(
    f"Espectrogramas de los modos (ventana {VENTANA_ESPECTROGRAMA_S:g} s, "
    f"Nyquist = {fps_efectivo / 2:.1f} Hz)"
)

titulos_col = ["$A_n(t)$ (módulo)", "$A_n\\cos\\phi_n$ (proyección con signo)"]
for fila, m in enumerate(MODOS_SUPERPUESTOS):
    senales = (
        amplitudes_modales[m, mascara_valida],
        amplitudes_modales[m, mascara_valida] * np.cos(fases_modales[m, mascara_valida]),
    )
    for col_idx, y_senal in enumerate(senales):
        ax = ejes_esp[fila, col_idx]
        f_esp, t_esp, sxx = calcular_espectrograma(
            t_val, y_senal, fps_efectivo, VENTANA_ESPECTROGRAMA_S
        )
        sxx_db = 10.0 * np.log10(sxx + 1e-20)
        vmax = float(np.nanmax(sxx_db))
        im = ax.pcolormesh(
            t_esp, f_esp, sxx_db,
            cmap="viridis", shading="auto",
            vmin=vmax - RANGO_DB_ESPECTROGRAMA, vmax=vmax,
        )
        ax.set_ylim(0, fps_efectivo / 2)
        ax.set_ylabel(f"Modo {m}\nf (Hz)")
        if fila == 0:
            ax.set_title(titulos_col[col_idx])
        fig_esp.colorbar(im, ax=ax, pad=0.01, label="dB")

for ax in ejes_esp[-1, :]:
    ax.set_xlabel("Tiempo (s)")
fig_esp.tight_layout()

plt.show()
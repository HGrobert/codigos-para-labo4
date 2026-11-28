from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import median_filter, uniform_filter1d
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
# 1. PARÁMETROS DE CONFIGURACIÓN
# ==============================================================================
ARCHIVO_NPZ = "Tracking_IA_Evaporacion_agua_hasta_desaparecer_bis.npz"

# Solo se usan si el .npz NO trae la clave "tiempos_s" (archivos viejos o de otro tracking):
FPS = 30.0                   # Fotogramas por segundo de la cámara
PASO_FRAMES = 30             # Cada cuántos fotogramas se midió (30 -> 1 medición por segundo)

PIXELES_POR_MM = 17.0793     # Escala espacial (px / mm)

# Recorte temporal: se descartan los datos con t < TIEMPO_INICIO_S y ese instante pasa a ser t = 0.
# Poner None para no recortar.
TIEMPO_INICIO_S = 200.0
TIEMPO_INICIO_AJUSTE_S = 0.0
TIEMPO_FIN_AJUSTE_S = 150.0

NUM_ANGULOS = 256            # Puntos de grilla angular en [-pi, pi) para las integrales
MODO_MAXIMO = 8              # 8 primeros modos (n = 1..8) para el panel de barras
MODOS_SUPERPUESTOS = [2, 3, 4, 5, 6]  # Modos para evolución temporal, vs A0 y fases

# Limpieza de contorno y outliers (la ventana está en MEDICIONES, no en frames de video)
SUAVIZADO_BORDE_PX = 3
VENTANA_OUTLIERS = 9
UMBRAL_MAD_OUTLIERS = 5.0
UMBRAL_ABS_OUTLIER_MM = 0.15
RADIO_COLA_PROTEGIDA_MM = 2.5

# Animación: velocidad de reproducción en mediciones por segundo (no es tiempo real)
FPS_ANIMACION = 10.0
GUARDAR_VIDEO = False
NOMBRE_VIDEO = "animacion_gota_modos.mp4"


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
    radios_por_medicion: np.ndarray,
    angulos: np.ndarray,
    modo_maximo: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula A_n(t) y phi_n(t) por integración trapezoidal periódica:
        R(theta, t) = sum_{n=0}^{N} A_n(t) cos(n*theta - phi_n(t))
    """
    num_med, num_angulos = radios_por_medicion.shape
    d_theta = 2.0 * np.pi / num_angulos

    amplitudes = np.full((modo_maximo + 1, num_med), np.nan)
    fases = np.full((modo_maximo + 1, num_med), np.nan)
    reconstruccion = np.full_like(radios_por_medicion, np.nan)

    modos = np.arange(modo_maximo + 1)[:, np.newaxis]
    cos_base = np.cos(modos * angulos[np.newaxis, :])
    sin_base = np.sin(modos * angulos[np.newaxis, :])

    validos = np.all(np.isfinite(radios_por_medicion), axis=1)
    R_val = radios_por_medicion[validos]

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


# ==============================================================================
# 3. CARGA DEL ARCHIVO Y CÁLCULO ESPECTRAL
# ==============================================================================
ruta_archivo = Path(ARCHIVO_NPZ)
if not ruta_archivo.exists():
    raise FileNotFoundError(f"No se encontró el archivo: {ARCHIVO_NPZ}")

angulos = np.linspace(-np.pi, np.pi, NUM_ANGULOS, endpoint=False)
escala_mm_px = 1.0 / PIXELES_POR_MM

areas_mm2 = []
radios_por_medicion = []

with np.load(ruta_archivo) as datos:
    claves = sorted(
        [k for k in datos.files if k.startswith("arr_")],
        key=lambda k: int(k.split("_")[1]),
    )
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
            radios_por_medicion.append(r_theta)
        else:
            areas_mm2.append(np.nan)
            radios_por_medicion.append(np.full(NUM_ANGULOS, np.nan))

num_med = len(areas_mm2)
areas_mm2 = np.asarray(areas_mm2)
radios_por_medicion = np.asarray(radios_por_medicion)

if tiempos_archivo is not None and len(tiempos_archivo) == num_med:
    t = tiempos_archivo
    origen_tiempo = "tiempos_s del archivo"
else:
    t = np.arange(num_med) * PASO_FRAMES / float(FPS)
    origen_tiempo = f"calculado con PASO_FRAMES={PASO_FRAMES} y FPS={FPS}"
    if tiempos_archivo is not None:
        print("Aviso: 'tiempos_s' no coincide en longitud con los contornos; se recalcula el tiempo.")

# Recorte temporal: se eliminan las mediciones anteriores a TIEMPO_INICIO_S (el tracker falló ahí)
# y el eje de tiempo se desplaza para que TIEMPO_INICIO_S sea el nuevo t = 0.
if TIEMPO_INICIO_S is not None:
    mascara_recorte = np.isfinite(t) & (t >= TIEMPO_INICIO_S)
    if np.count_nonzero(mascara_recorte) < 10:
        raise ValueError(
            f"TIEMPO_INICIO_S={TIEMPO_INICIO_S} s deja menos de 10 mediciones "
            f"(el eje temporal va de {np.nanmin(t):.2f} a {np.nanmax(t):.2f} s)."
        )
    t = t[mascara_recorte] - TIEMPO_INICIO_S
    areas_mm2 = areas_mm2[mascara_recorte]
    radios_por_medicion = radios_por_medicion[mascara_recorte]
    num_med = len(t)
    origen_tiempo += f" | recortado: t ≥ {TIEMPO_INICIO_S:g} s pasa a ser t = 0"

dt_medio = float(np.median(np.diff(t))) if num_med > 1 else np.nan

amplitudes_modales, fases_modales, radios_reconstruidos = calcular_modos_fourier(
    radios_por_medicion, angulos, MODO_MAXIMO
)

A0 = amplitudes_modales[0]
mascara_valida = filtrar_outliers(A0) & np.isfinite(t)

# Desenrollado continuo de fases phi_n(t)
fases_desenrolladas = np.full_like(fases_modales, np.nan)
idx_validos = np.flatnonzero(mascara_valida)
for m in range(1, MODO_MAXIMO + 1):
    fases_desenrolladas[m, idx_validos] = np.unwrap(fases_modales[m, idx_validos])


# ==============================================================================
# 4. AJUSTE LINEAL DEL RADIO (MODO 0) CON DIAGNÓSTICO DE AUTOCORRELACIÓN
# ==============================================================================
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

    # Varianza de lag 0 (White)
    gamma_0 = np.sum(u ** 2)
    varianza_score = gamma_0

    # Suma ponderada de autocovarianzas con kernel de Bartlett
    for lag in range(1, max_lag + 1):
        peso = 1.0 - lag / (max_lag + 1.0)
        gamma_lag = np.sum(u[lag:] * u[:-lag])
        varianza_score += 2.0 * peso * gamma_lag

    # Evitar varianza negativa en muestras patológicas
    varianza_score = max(varianza_score, gamma_0)
    var_pendiente_hac = varianza_score / (sxx ** 2)
    stderr_hac = float(np.sqrt(var_pendiente_hac))

    var_pendiente_ols = (np.sum(res ** 2) / (n - 2)) / sxx
    factor_inflacion = float(np.sqrt(var_pendiente_hac / var_pendiente_ols))
    return stderr_hac, factor_inflacion


t_val = t[mascara_valida]
r_val = A0[mascara_valida]

mascara_ajuste = (
    np.isfinite(t_val)
    & np.isfinite(r_val)
    & (t_val >= TIEMPO_INICIO_AJUSTE_S)
    & (t_val <= TIEMPO_FIN_AJUSTE_S)
)
t_ajuste = t_val[mascara_ajuste]
r_ajuste = r_val[mascara_ajuste]
N_val = len(t_val)
N_ajuste = len(t_ajuste)
if N_ajuste < 10:
    raise ValueError(
        f"El intervalo de ajuste {TIEMPO_INICIO_AJUSTE_S:g}-{TIEMPO_FIN_AJUSTE_S:g} s "
        f"deja menos de 10 mediciones (N={N_ajuste})."
    )
gl = N_ajuste - 2

ajuste = linregress(t_ajuste, r_ajuste)
r_ajustado = ajuste.intercept + ajuste.slope * t_ajuste
residuos = r_ajuste - r_ajustado
r_cuadrado = ajuste.rvalue ** 2
ssr = float(np.sum(residuos ** 2))

# 1) Dispersión residual real del ajuste (a posteriori)
sigma_residual = float(np.sqrt(ssr / gl)) if gl > 0 else np.nan

# 2) Ruido instrumental de alta frecuencia (diferencias de 2do orden)
if N_ajuste > 3:
    segunda_dif = r_ajuste[2:] - 2.0 * r_ajuste[1:-1] + r_ajuste[:-2]
    sigma_inst = float(np.sqrt(np.sum(segunda_dif ** 2) / (6.0 * gl)))
    razon_dispersion = sigma_residual / sigma_inst
else:
    sigma_inst = np.nan
    razon_dispersion = np.nan

# 3) Diagnóstico de autocorrelación serial en los residuos
if N_ajuste > 5:
    durbin_watson = float(np.sum(np.diff(residuos) ** 2) / ssr)
    rho_1 = float(np.corrcoef(residuos[:-1], residuos[1:])[0, 1])
    stderr_hac, factor_hac = error_pendiente_newey_west(t_ajuste, residuos)
    n_efectivo = N_ajuste / (factor_hac ** 2)
else:
    durbin_watson = np.nan
    rho_1 = np.nan
    stderr_hac = ajuste.stderr
    factor_hac = 1.0
    n_efectivo = float(N_ajuste)

err_rel_ols = 100.0 * abs(ajuste.stderr / ajuste.slope)
err_rel_hac = 100.0 * abs(stderr_hac / ajuste.slope)

print("=" * 68)
print(f"AJUSTE LINEAL DEL RADIO MEDIO A_0(t) — {ARCHIVO_NPZ}")
print("=" * 68)
print(f"  Eje temporal:                  {origen_tiempo}")
print(f"  Intervalo de ajuste:           {TIEMPO_INICIO_AJUSTE_S:g}-{TIEMPO_FIN_AJUSTE_S:g} s")
print(f"  Intervalo entre medidas:       {dt_medio:.4g} s")
print(f"  Mediciones válidas:            {N_val} / {num_med} (N_eff ≈ {n_efectivo:.1f})")
print(f"  Mediciones usadas en ajuste:   {N_ajuste}")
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
# 5. VISUALIZACIÓN EN VENTANAS INDEPENDIENTES
# ==============================================================================

# --- FIGURA 1: Ajuste lineal de A0(t) (estática) ---
fig_ajuste, ax_a0 = plt.subplots(figsize=(9, 4.5), constrained_layout=True)

ax_a0.plot(t_val, r_val, "o", color="steelblue", markersize=4, alpha=0.75, label="Datos $A_0(t)$")
etiqueta_ajuste = (
    f"Ajuste lineal"
)
t_extrapolado = np.linspace(
    TIEMPO_INICIO_AJUSTE_S,
    max(TIEMPO_FIN_AJUSTE_S, float(np.nanmax(t_val))),
    500,
)
r_extrapolado = ajuste.intercept + ajuste.slope * t_extrapolado
ax_a0.plot(t_extrapolado, r_extrapolado, "r-", linewidth=2, label=etiqueta_ajuste)

ax_a0.set_xlabel("Tiempo (s)")
ax_a0.set_ylabel(r"Radio medio $A_0$ (mm)")
ax_a0.grid(True, linestyle="--", alpha=0.4)
ax_a0.legend(loc="best")

# --- FIGURA 2: Evolución temporal de amplitudes modales An(t) (estática) ---
fig_modos, ax_modos = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
for m in MODOS_SUPERPUESTOS:
    if m <= MODO_MAXIMO:
        ax_modos.plot(t_val, amplitudes_modales[m, mascara_valida], linewidth=1.4, label=f"Modo $n={m}$")

ax_modos.set_title("Evolución Temporal de Amplitudes Modales $A_n(t)$")
ax_modos.set_xlabel("Tiempo (s)")
ax_modos.set_ylabel(r"Amplitud $A_n$ (mm)")
ax_modos.grid(True, linestyle="--", alpha=0.4)
ax_modos.legend(loc="best", ncol=2)


# --- FIGURA 3: Evolución de fases desenrolladas phi_n(t) (estática) ---
fig_fases, ax_fases = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
for m in MODOS_SUPERPUESTOS:
    if m <= MODO_MAXIMO:
        ax_fases.plot(t_val, fases_desenrolladas[m, mascara_valida], linewidth=1.4, label=f"Modo $n={m}$")

ax_fases.set_title("Evolución Temporal de Fases Desenrolladas $\\phi_n(t)$")
ax_fases.set_xlabel("Tiempo (s)")
ax_fases.set_ylabel(r"Fase $\phi_n$ (rad)")
ax_fases.grid(True, linestyle="--", alpha=0.4)
ax_fases.legend(loc="best", ncol=2)


# --- FIGURA 4: Amplitudes modales normalizadas respecto a A0(t) (estática) ---
# Nota: MODOS_SUPERPUESTOS indicaba "vs A0" en tu configuración inicial
fig_norm, ax_norm = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
for m in MODOS_SUPERPUESTOS:
    if m <= MODO_MAXIMO:
        ratio_an_a0 = amplitudes_modales[m, mascara_valida] / r_val
        ax_norm.plot(t_val, ratio_an_a0, linewidth=1.4, label=f"$A_{m} / A_0$")

ax_norm.set_title("Deformación Relativa: Amplitudes Modales Normalizadas $A_n(t) / A_0(t)$")
ax_norm.set_xlabel("Tiempo (s)")
ax_norm.set_ylabel(r"Amplitud relativa $A_n / A_0$")
ax_norm.grid(True, linestyle="--", alpha=0.4)
ax_norm.legend(loc="best", ncol=2)


# --- FIGURA 5: Animación independiente (Contorno polar + Espectro de barras) ---
fig_anim, (ax_gota, ax_barras) = plt.subplots(
    1, 2, figsize=(11, 5), subplot_kw={"projection": None}, constrained_layout=True
)
# Reemplazar el subplot izquierdo por proyección polar
ax_gota.remove()
ax_gota = fig_anim.add_subplot(1, 2, 1, projection="polar")

ax_gota.set_title("Contorno Medido vs. Reconstrucción Fourier", pad=12)
r_max_global = np.nanmax(radios_por_medicion[mascara_valida]) * 1.15
ax_gota.set_ylim(0, r_max_global)

angulos_cerrados = np.append(angulos, angulos[0])
linea_medida, = ax_gota.plot([], [], "k.", markersize=3.5, alpha=0.65, label="Contorno medido")
linea_recons, = ax_gota.plot([], [], "r-", linewidth=1.8, label=f"Suma modos 0..{MODO_MAXIMO}")
ax_gota.legend(loc="upper right")

ax_barras.set_title("Espectro Modal Instantáneo $A_n(t)$")
modos_barras = np.arange(1, MODO_MAXIMO + 1)
barras = ax_barras.bar(modos_barras, np.zeros_like(modos_barras, dtype=float), color="teal", alpha=0.85)
amp_max_modos = np.nanmax(amplitudes_modales[1:, mascara_valida]) * 1.15
ax_barras.set_ylim(0, amp_max_modos if np.isfinite(amp_max_modos) and amp_max_modos > 0 else 0.5)
ax_barras.set_xticks(modos_barras)
ax_barras.set_xlabel("Modo $n$")
ax_barras.set_ylabel("Amplitud $A_n$ (mm)")
ax_barras.grid(True, axis="y", linestyle="--", alpha=0.4)

titulo_anim = fig_anim.suptitle(
    "", fontsize=TAMANO_LETRA, fontweight="bold"
)


def actualizar_frame(k_idx: int):
    idx_real = idx_validos[k_idx]
    t_actual = t[idx_real]

    r_med_cerrado = np.append(radios_por_medicion[idx_real], radios_por_medicion[idx_real, 0])
    r_rec_cerrado = np.append(radios_reconstruidos[idx_real], radios_reconstruidos[idx_real, 0])
    linea_medida.set_data(angulos_cerrados, r_med_cerrado)
    linea_recons.set_data(angulos_cerrados, r_rec_cerrado)

    for barra, m in zip(barras, modos_barras):
        barra.set_height(amplitudes_modales[m, idx_real])

    titulo_anim.set_text(f"t = {t_actual:.2f} s  (Medición {k_idx + 1}/{N_val})")
    return linea_medida, linea_recons, *barras, titulo_anim


ani = animation.FuncAnimation(
    fig_anim,
    actualizar_frame,
    frames=N_val,
    interval=1000.0 / FPS_ANIMACION,
    blit=False,
)

if GUARDAR_VIDEO:
    ani.save(NOMBRE_VIDEO, fps=FPS_ANIMACION, dpi=150)
    print(f"Video guardado en: {NOMBRE_VIDEO}")

plt.show()
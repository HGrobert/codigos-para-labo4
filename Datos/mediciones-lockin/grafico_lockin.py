import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.optimize import curve_fit

ARCHIVOS = ['barrido_lockin', 'barrido_lockin_fino', 'barrido_lockin_fino_fino']
R_r = 10e3  # Resistencia de carga fija [Ω]

# Parámetros iniciales: [R, L, C, C2, Cr]
p0 = np.array([23e3, 404.0, 0.025e-12, 3.18e-12, 100e-12])

# Límites físicos: (min, max)
bounds_physical = (
    np.array([1e2, 1e-1, 1e-15, 1e-15, 1e-12]),
    np.array([1e6, 1e4, 1e-9, 1e-9, 1e-6])
)
def modelo_log(f, R_ohm, L_H, C_pF, C2_pF, R2_val=10e3):
    R = R_ohm
    L = L_H
    C = C_pF * 1e-12
    C2 = C2_pF * 1e-12
    
    w = 2 * np.pi * f
    
    # Admitancias
    Y_m = 1.0 / (R + 1j * (w * L - 1.0 / (w * C)))
    Y_p = 1j * w * C2
    
    Y_pzt = Y_m + Y_p
    T = (R2_val * Y_pzt) / (1.0 + R2_val * Y_pzt)
    
    # Retornamos log10 para igualar el peso de residuos
    return np.log10(np.abs(T))

def modelo_fase(f, R_ohm, L_H, C_pF, C2_pF, R2_val=10e3):
    R = R_ohm
    L = L_H
    C = C_pF * 1e-12
    C2 = C2_pF * 1e-12
    
    w = 2 * np.pi * f
    
    # Admitancias
    Y_m = 1.0 / (R + 1j * (w * L - 1.0 / (w * C)))
    Y_p = 1j * w * C2
    
    Y_pzt = Y_m + Y_p
    T = (R2_val * Y_pzt) / (1.0 + R2_val * Y_pzt)
    
    # Retornamos la fase en radianes
    return np.angle(T)

def transfer_complex(omega, R, L, C, C2, R_r, C_r):
    """Función de transferencia compleja H(ω) = z_r / (z + z_r)"""
    # Impedancia del brazo PZT: Z_pzt = R + j(ωL - 1/(ωC))
    Z_pzt = R + 1j * (omega * L - 1 / (omega * C))
    # Paralelo Z_pzt || C2
    Y = 1 / Z_pzt + 1j * omega * C2
    z = 1 / Y
    # Paralelo R_r || C_r
    z_r = 1 / (1 / R_r + 1j * omega * C_r)
    # Divisor de tensión
    return z_r / (z + z_r)

def transfer_magnitude(omega, R, L, C, C2, C_r):
    """Módulo de H(ω): |H(ω)|"""
    return np.abs(transfer_complex(omega, R, L, C, C2, R_r, C_r))

def transfer_phase(omega, R, L, C, C2, C_r):
    """Fase de H(ω): ∠H(ω) en radianes"""
    return np.angle(transfer_complex(omega, R, L, C, C2, R_r, C_r))

def phase_difference(phi_model, phi_data):
    """Diferencia angular correcta entre dos fases (siempre en [-π, π])"""
    return np.angle(np.exp(1j * (phi_model - phi_data)))

def physical_to_log(p):
    """Convierte parámetros físicos a escala logarítmica (log10)"""
    return np.log10(p)

def log_to_physical(x):
    """Convierte parámetros log10 a unidades físicas"""
    return 10**x

def calculate_errors(result, p_values):
    """Calcula errores de parámetros a partir del jacobiano (en escala log10)"""
    # Matriz de covarianza en escala log10
    J = result.jac
    try:
        cov = np.linalg.inv(J.T @ J)
        errors_log = np.sqrt(np.diag(cov))
    except:
        errors_log = np.full_like(p_values, np.inf)
    
    # Convertir errores a escala física: error_p ≈ p * ln(10) * error_log10
    errors_physical = np.abs(p_values * np.log(10) * errors_log)
    return errors_physical

def format_with_error(value, error):
    """Formatea un valor con su error redondeado a 2 cifras significativas"""
    if np.isinf(error) or np.isnan(error):
        return f"{value:.6e} +/- inf"
    if error == 0:
        return f"{value:.6e} +/- 0"
    
    # Redondear error a 2 cifras significativas
    order = np.floor(np.log10(np.abs(error)))
    error_rounded = np.round(error / 10**order, 1) * 10**order
    
    # Redondear valor al mismo orden de magnitud del error
    value_rounded = np.round(value / error_rounded) * error_rounded
    
    return f"{value:.6e} +/- {error_rounded:.2e}"

def format_two_significant(value):
    """Formatea un valor con dos cifras significativas."""
    if np.isinf(value) or np.isnan(value):
        return "infinito"
    return f"{value:.2g}"

print("\nCargando datos...")
data_list = [pd.read_csv(f"{nombre}.csv") for nombre in ARCHIVOS]
for nombre in ARCHIVOS:
    print(f"  - {nombre}.csv")

# Combinar, eliminar duplicados y ordenar
df_merged = pd.concat(data_list, ignore_index=True)
df_merged = df_merged.drop_duplicates(subset=['Frecuencia']).sort_values('Frecuencia').reset_index(drop=True)

# Extraer datos
frec = df_merged['Frecuencia'].to_numpy(dtype=float)
transf = np.abs(df_merged['R'].to_numpy(dtype=float)) * np.sqrt(2)  # T = |R| × √2
fase_deg = df_merged['theta'].to_numpy(dtype=float)  # Fase en grados
fase_rad = np.deg2rad(fase_deg)  # Fase en radianes
omega = 2 * np.pi * frec  # Frecuencia angular

# Limpieza de datos (eliminar valores inválidos)
mask = (np.isfinite(frec) & np.isfinite(transf) & np.isfinite(fase_rad) & (frec > 0) & (transf > 0))
frec, transf, fase_rad, fase_deg, omega = frec[mask], transf[mask], fase_rad[mask], fase_deg[mask], omega[mask]

print(f"\nPuntos de datos: {len(frec)}")
print(f"Frecuencia: {frec.min():.2f} - {frec.max():.2f} Hz")
print(f"Magnitud: {transf.min():.3e} - {transf.max():.3e}")

def model_magnitude_log(x, omega):
    """Modelo de magnitud con parámetros en escala log10"""
    R, L, C, C2, C_r = log_to_physical(x)
    return transfer_magnitude(omega, R, L, C, C2, C_r)

def model_phase_log(x, omega):
    """Modelo de fase con parámetros en escala log10"""
    R, L, C, C2, C_r = log_to_physical(x)
    return transfer_phase(omega, R, L, C, C2, C_r)

def residuals_magnitude(x, omega, transf_data):
    """Residuo para ajuste de magnitud (escala logarítmica)"""
    T_model = model_magnitude_log(x, omega)
    T_model = np.maximum(T_model, 1e-300)  # Evitar log(0)
    return (np.log(T_model) - np.log(transf_data)) / sigma_log_mag

def residuals_joint(x, omega, transf_data, fase_data):
    """Residuo combinado de magnitud y fase"""
    T_model = model_magnitude_log(x, omega)
    T_model = np.maximum(T_model, 1e-300)
    residual_mag = (np.log(T_model) - np.log(transf_data)) / sigma_log_mag
    
    phi_model = model_phase_log(x, omega)
    residual_phase = phase_difference(phi_model, fase_data) / sigma_phase
    
    return np.concatenate([residual_mag, residual_phase])

# Pesos para el ajuste
sigma_log_mag = 0.05  # Error relativo de magnitud (~5%)
sigma_phase_deg = 3.0  # Error de fase (3 grados)
sigma_phase = np.deg2rad(sigma_phase_deg)

x0 = physical_to_log(p0)
bounds_log = (physical_to_log(bounds_physical[0]), physical_to_log(bounds_physical[1]))

# Modelo inicial
T_initial = transfer_magnitude(omega, *p0)
phi_initial = transfer_phase(omega, *p0)

print("\n" + "=" * 70)
print("STAGE 1 - AJUSTE DE MAGNITUD")
print("=" * 70)

result_mag = least_squares(
    residuals_magnitude, x0,
    args=(omega, transf),
    bounds=bounds_log,
    max_nfev=50000, x_scale='jac',
    ftol=1e-12, xtol=1e-12, gtol=1e-12,
    verbose=0
)

p_mag = log_to_physical(result_mag.x)
R_mag, L_mag, C_mag, C2_mag, Cr_mag = p_mag

# Calcular errores
errors_mag = calculate_errors(result_mag, p_mag)
err_R_mag, err_L_mag, err_C_mag, err_C2_mag, err_Cr_mag = errors_mag

print(f"\nParámetros obtenidos para la trasferencia:")
print(f"  R   = {format_with_error(R_mag, err_R_mag)} Ohm")
print(f"  L   = {format_with_error(L_mag, err_L_mag)} H")
print(f"  C   = {format_with_error(C_mag, err_C_mag)} F")
print(f"  C2  = {format_with_error(C2_mag, err_C2_mag)} F")
print(f"  Cr  = {format_with_error(Cr_mag, err_Cr_mag)} F")
print(f"  Rr  = {R_r:.8e} Ohm (fijo)")

T_mag_fit = transfer_magnitude(omega, *p_mag)
phi_mag_fit = transfer_phase(omega, *p_mag)

print("\n" + "=" * 70)
print("STAGE 2 - AJUSTE CONJUNTO MAGNITUD + FASE")
print("=" * 70)

result_joint = least_squares(
    residuals_joint,
    result_mag.x,  # Comenzar desde resultado de Stage 1
    args=(omega, transf, fase_rad),
    bounds=bounds_log,
    max_nfev=50000, x_scale='jac',
    ftol=1e-12, xtol=1e-12, gtol=1e-12,
    verbose=0
)

p_joint = log_to_physical(result_joint.x)
R_fit, L_fit, C_fit, C2_fit, Cr_fit = p_joint

# Calcular errores
errors_joint = calculate_errors(result_joint, p_joint)
err_R_fit, err_L_fit, err_C_fit, err_C2_fit, err_Cr_fit = errors_joint

print(f"\nParámetros obtenidos (ajuste conjunto):")
print(f"  R   = {format_with_error(R_fit, err_R_fit)} Ohm")
print(f"  L   = {format_with_error(L_fit, err_L_fit)} H")
print(f"  C   = {format_with_error(C_fit, err_C_fit)} F")
print(f"  C2  = {format_with_error(C2_fit, err_C2_fit)} F")
print(f"  Cr  = {format_with_error(Cr_fit, err_Cr_fit)} F")
print(f"  Rr  = {R_r:.8e} Ohm (fijo)")

T_fit = transfer_magnitude(omega, *p_joint)
phi_fit = transfer_phase(omega, *p_joint)

# Residuos de magnitud
mag_residuals = transf - T_mag_fit
mag_residuals_relative = (transf - T_fit) / transf

# Residuos de fase
phase_residuals_rad = phase_difference(phi_fit, fase_rad)
phase_residuals_deg = np.rad2deg(phase_residuals_rad)

# Frecuencia de resonancia y antiresonancia
C_eq = (C_fit * C2_fit) / (C_fit + C2_fit)  # Capacitancia equivalente en serie
f0 = 1 / (2 * np.pi * np.sqrt(L_fit * C_fit))  # Frecuencia de resonancia
f_anti = 1 / (2 * np.pi * np.sqrt(L_fit * C_eq))  # Frecuencia de antiresonancia

print(f"\nFrecuencia de resonancia (LC) : {f0:.4f} Hz")
print(f"Frecuencia de antiresonancia  : {f_anti:.4f} Hz")

err_transf = 0.01 * transf  # 1% de la lectura

# Incertidumbres de fase (en grados)
# Usando 0.2° como error típico
err_fase_deg = 0.2 * np.ones_like(fase_deg)  # 0.2 grados constante

R2_VALOR = 10e3

idx_max = np.argmax(transf)
idx_min = np.argmin(transf)

fs_est = frec[idx_max]
fp_est = frec[idx_min]
T_max = transf[idx_max]

nivel_media_potencia = T_max / np.sqrt(2)
indices_izquierda = np.flatnonzero(transf[:idx_max] <= nivel_media_potencia)
indices_derecha = np.flatnonzero(transf[idx_max + 1:] <= nivel_media_potencia)

if len(indices_izquierda) and len(indices_derecha):
    indice_izquierda = int(indices_izquierda[-1])
    indice_derecha = int(idx_max + 1 + indices_derecha[0])
    frecuencia_inferior = frec[indice_izquierda] + (
        (nivel_media_potencia - transf[indice_izquierda])
        * (frec[indice_izquierda + 1] - frec[indice_izquierda])
        / (transf[indice_izquierda + 1] - transf[indice_izquierda])
    )
    frecuencia_superior = frec[indice_derecha - 1] + (
        (nivel_media_potencia - transf[indice_derecha - 1])
        * (frec[indice_derecha] - frec[indice_derecha - 1])
        / (transf[indice_derecha] - transf[indice_derecha - 1])
    )
    ancho_media_potencia = frecuencia_superior - frecuencia_inferior
    factor_calidad = fs_est / ancho_media_potencia
    print("\nEstimación del factor de calidad por ancho de banda (-3 dB):")
    print(f"  Nivel al 70.7% de transferencia = {nivel_media_potencia:.6g}")
    print(f"  Cruce inferior = {frecuencia_inferior:.4f} Hz")
    print(f"  Cruce superior = {frecuencia_superior:.4f} Hz")
    print(f"  Ancho de banda = {ancho_media_potencia:.4f} Hz")
    print(f"  Q = f_pico / ancho de banda = {factor_calidad:.4g}")
else:
    print("\nNo se pudo estimar Q: falta un cruce al 70.7% a uno de los lados del pico.")

T_base = (transf[0] + transf[-1]) / 2.0
f_base = (frec[0] + frec[-1]) / 2.0

C2_0_farads = T_base / (2 * np.pi * f_base * R2_VALOR)
C_0_farads = C2_0_farads * ((fp_est / fs_est)**2 - 1.0)
L_0_henrys = 1.0 / ((2 * np.pi * fs_est)**2 * C_0_farads)
R_0_ohms = R2_VALOR * ((1.0 / T_max) - 1.0)

p0 = [
    R_0_ohms,           # R en Ω
    L_0_henrys,         # L en H
    C_0_farads * 1e12,  # C en pF
    C2_0_farads * 1e12  # C2 en pF
]

# Cotas ampliadas para permitir L ~ 500H y C2 ~ pF
limites_inf = [1.0,   1.0,    1e-6, 1e-3]
limites_sup = [1e6, 5000.0, 100.0,  1000.0]

popt, pcov = curve_fit(
    lambda f, R, L, C, C2: modelo_log(f, R, L, C, C2, R2_val=R2_VALOR),
    frec,
    np.log10(transf), # Ajuste sobre log10
    p0=p0,
    bounds=(limites_inf, limites_sup),
    maxfev=100000
)

R_fit, L_fit, C_fit_pF, C2_fit_pF = popt
errores = np.sqrt(np.diag(pcov))

print("--- PARÁMETROS OPTIMIZADOS ---")
print(f"R  = {R_fit:.4f} +/- {errores[0]:.4f} Ohm")
print(f"L  = {L_fit:.4f} +/- {errores[1]:.4f} H")
print(f"C  = {C_fit_pF:.6f} +/- {errores[2]:.6f} pF")
print(f"C2 = {C2_fit_pF:.4f} +/- {errores[3]:.4f} pF")

f_fit = np.linspace(np.min(frec), np.max(frec), 5000)

log_T_fit = modelo_log(f_fit, *popt, R2_val=R2_VALOR)
T_fit = 10**log_T_fit # Revertimos el logaritmo para graficar
fase_fit = modelo_fase(f_fit, *popt, R2_val=R2_VALOR)

# Evaluar el modelo en los puntos de datos original para los residuos
T_fit_data = modelo_log(frec, *popt, R2_val=R2_VALOR)
T_fit_data = 10**T_fit_data
fase_fit_data = modelo_fase(frec, *popt, R2_val=R2_VALOR)
fase_alternativa_deg = np.rad2deg(phi_fit)
fase_original_deg = np.rad2deg(fase_fit)
fase_alternativa_asintotica = np.mean(fase_alternativa_deg[-100:])
fase_original_asintotica = np.mean(fase_original_deg[-100:])
fase_alternativa_minima = np.min(fase_alternativa_deg)
fase_original_minima = np.min(fase_original_deg)

error_fase_fit = fase_rad - fase_fit_data
error_fase_fit_deg = np.degrees(error_fase_fit)
error_transf_fit = transf - T_fit_data
limite_inferior = 50000
limite_superior = 50400
paso_frecuencia = (f_anti - f0) / 4
primer_tick = f0 - np.ceil((f0 - limite_inferior) / paso_frecuencia) * paso_frecuencia
ultimo_tick = f0 + np.ceil((limite_superior - f0) / paso_frecuencia) * paso_frecuencia
frecuencias_marcadas = np.arange(
    primer_tick,
    ultimo_tick + paso_frecuencia / 2,
    paso_frecuencia,
)
etiquetas_frecuencia = [f"{frecuencia / 1000:.2f}" for frecuencia in frecuencias_marcadas]

fig = plt.figure(figsize=(10, 6))
gs = fig.add_gridspec(2, 1, hspace=0.2, top=0.90, bottom=0.11)

# Crear subplots con gridspec
ax_mag = fig.add_subplot(gs[0, 0])
ax_phase = fig.add_subplot(gs[1, 0], sharex=ax_mag)

# --- MAGNITUD (con barras de error) ---
ax_mag.errorbar(frec, transf, yerr=err_transf, fmt='o', color='grey', 
                ecolor='grey', markerfacecolor='none', alpha=0.8, elinewidth=1, capsize=3, markersize=4, label='Datos lock-in')
ax_mag.plot(frec, T_mag_fit, color='red', linewidth=2, label='Modelo real')
ax_mag.plot(f_fit, T_fit, color='blue', linestyle='--', linewidth=2, label='Modelo ideal')
ax_mag.set_yscale('log')
ax_mag.set_ylabel('Transferencia', fontsize=14, fontweight='bold')
ax_mag.grid(True, which='both', linestyle='--', alpha=0.5)
ax_mag.set_xlim(limite_inferior, limite_superior)
ax_mag.axvline(f0, color='k', linestyle='--', linewidth=2)
ax_mag.axvline(f_anti, color='k', linestyle='--', linewidth=2)
ax_mag.annotate(r'Resonancia', xy=(f0, 0.95), xycoords=('data', 'axes fraction'),
                xytext=(f0, 1.08), textcoords=('data', 'axes fraction'),
                ha='center', va='bottom', color='k', fontsize=12, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='k'))
ax_mag.annotate(r'Antiresonancia', xy=(f_anti, 0.95), xycoords=('data', 'axes fraction'),
                xytext=(f_anti, 1.08), textcoords=('data', 'axes fraction'),
                ha='center', va='bottom', color='k', fontsize=12, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='k'))
leyenda_transferencia = ax_mag.legend(fontsize=12)
plt.setp(leyenda_transferencia.get_texts(), fontweight='bold')

# --- FASE (con barras de error) ---
ax_phase.errorbar(frec, fase_deg, yerr=err_fase_deg, fmt='o', color='grey', 
                  ecolor='grey', markerfacecolor='none', alpha=0.6, elinewidth=1, capsize=3, markersize=4, label='Datos lock-in')
ax_phase.plot(frec, np.rad2deg(phi_fit), color='red', linestyle='-', linewidth=2, label='Modelo real')
ax_phase.plot(f_fit, np.rad2deg(fase_fit), color='blue', linestyle='--', linewidth=2, label='Modelo ideal')
ax_phase.set_ylabel('Fase (°)', fontsize=14, fontweight='bold')
ax_phase.set_xlim(limite_inferior, limite_superior)
ax_phase.set_ylim(-120, 100)
ax_phase.grid(True, linestyle='--', alpha=0.5)
ax_phase.axvline(f0, color='k', linestyle='--', linewidth=2)
ax_phase.axvline(f_anti, color='k', linestyle='--', linewidth=2)
ax_phase.axhline(fase_alternativa_asintotica, color='red', linestyle=':',
                 linewidth=1.5)
ax_phase.axhline(fase_original_asintotica, color='blue', linestyle=':',
                 linewidth=1.5)
ax_phase.axhline(fase_alternativa_minima, color='red', linestyle=':',
                 linewidth=1.2)
ax_phase.axhline(fase_original_minima, color='blue', linestyle=':',
                 linewidth=1.2)
ticks_fase = np.unique(np.round(np.concatenate([
    ax_phase.get_yticks(),
    [fase_alternativa_asintotica, fase_original_asintotica,
     fase_alternativa_minima, fase_original_minima],
])))
ticks_fase = ticks_fase[~np.isclose(ticks_fase, 75)]
ax_phase.set_yticks(ticks_fase)
colores_ticks_fase = ['black'] * len(ticks_fase)
for nivel, color in [
    (fase_alternativa_asintotica, 'blue'),
    (fase_alternativa_minima, 'blue'),
    (fase_original_asintotica, 'red'),
    (fase_original_minima, 'red'),
]:
    indices_nivel = np.flatnonzero(np.isclose(ticks_fase, np.round(nivel)))
    for indice in indices_nivel:
        colores_ticks_fase[indice] = color
ax_phase.set_yticklabels([
    f'{valor:.1f}' if color == 'black' else ''
    for valor, color in zip(ticks_fase, colores_ticks_fase)
])
for etiqueta, color in zip(ax_phase.get_yticklabels(), colores_ticks_fase):
    etiqueta.set_color(color)
indices_derecha = [
    indice for indice, color in enumerate(colores_ticks_fase)
    if color != 'black'
]

ax_phase_derecha = ax_phase.twinx()
ax_phase_derecha.set_ylim(ax_phase.get_ylim())
ax_phase_derecha.set_yticks(ticks_fase[indices_derecha])
ax_phase_derecha.set_yticklabels(
    [f'{ticks_fase[indice]:.1f}' for indice in indices_derecha]
)
for etiqueta, indice in zip(
    ax_phase_derecha.get_yticklabels(), indices_derecha
):
    etiqueta.set_color(colores_ticks_fase[indice])
ax_phase_derecha.tick_params(axis='y', labelsize=12, right=True, left=False)
ax_phase_derecha.tick_params(axis='x', bottom=False, labelbottom=False)
ax_phase_derecha.grid(False)

ax_phase.set_xticks(frecuencias_marcadas, labels=etiquetas_frecuencia)
ax_phase.tick_params(axis='x', labelbottom=True)
plt.setp(ax_mag.get_xticklabels(), visible=False)
ax_phase.set_xlabel('Frecuencia (kHz)', fontsize=14, fontweight='bold')
for axis in (ax_mag, ax_phase, ax_phase_derecha):
    axis.minorticks_on()
    axis.tick_params(axis='both', which='major', length=8, width=1.5)
    axis.tick_params(axis='both', which='minor', length=5, width=1.2)

for axis in (ax_mag, ax_phase):
    axis.tick_params(axis='both', labelsize=12)
    plt.setp(axis.get_xticklabels() + axis.get_yticklabels(), fontweight='bold')

fig.subplots_adjust(bottom=0.15)
fig.savefig('grafico_lockin.png', dpi=400, bbox_inches='tight')
plt.show()
print(len(frec))
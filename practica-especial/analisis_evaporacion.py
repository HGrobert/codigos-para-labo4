import glob

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import linregress

FPS = 30.0
PIXELES_POR_MM_1_4 = 5.9751
PIXELES_POR_MM_5_8 = 7.5187
VENTANA_FILTRO_OUTLIERS = 31
UMBRAL_MAD_OUTLIERS = 5.0
UMBRAL_ABSOLUTO_OUTLIER_MM = 0.15
# La cola queda protegida desde que la mediana local baja de este radio.
RADIO_COLA_PROTEGIDA_MM = 2.5
PATRON_ARCHIVOS = "Tracking_IA_evaporacion_alcohol_*.npz"
NUM_ANGULOS = 128
MODO_MAXIMO = 8
VENTANA_FFT = 256


def calcular_area_shoelace(x: np.ndarray, y: np.ndarray) -> float:
    return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))#1/2 suma (xi * yi+1 - xi+1 * yi). np.roll permuta los elemntos del vector


def estimar_desplazamiento_temporal(
    tiempos: np.ndarray,
    radios_medios: np.ndarray,
    grupos: np.ndarray,
) -> float:
    """Estima el offset por medianas temporales en bins del rango común de radios."""
    mascara_1_4 = (grupos == 1) & np.isfinite(radios_medios)
    mascara_5_8 = (grupos == 2) & np.isfinite(radios_medios)
    radios_1_4 = radios_medios[mascara_1_4]
    radios_5_8 = radios_medios[mascara_5_8]
    if radios_1_4.size == 0 or radios_5_8.size == 0:
        raise ValueError("Se necesitan datos válidos de ambos grupos para alinearlos.")

    radio_minimo = max(
        float(np.percentile(radios_1_4, 5)),
        float(np.percentile(radios_5_8, 5)),
    )
    radio_maximo = min(
        float(np.percentile(radios_1_4, 95)),
        float(np.percentile(radios_5_8, 95)),
    )
    if radio_minimo >= radio_maximo:
        raise ValueError("Los grupos 1–4 y 5–8 no tienen un rango de radios compartido.")

    bordes = np.linspace(radio_minimo, radio_maximo, 65)
    desplazamientos = []
    for indice, (limite_inferior, limite_superior) in enumerate(
        zip(bordes[:-1], bordes[1:])
    ):
        ultimo_intervalo = indice == len(bordes) - 2
        limite_superior_inclusivo = (
            radios_medios <= limite_superior
            if ultimo_intervalo
            else radios_medios < limite_superior
        )
        en_intervalo = (
            (radios_medios >= limite_inferior)
            & limite_superior_inclusivo
        )
        muestras_1_4 = mascara_1_4 & en_intervalo
        muestras_5_8 = mascara_5_8 & en_intervalo
        if np.count_nonzero(muestras_1_4) >= 2 and np.count_nonzero(muestras_5_8) >= 2:
            desplazamientos.append(
                float(np.median(tiempos[muestras_1_4]))
                - float(np.median(tiempos[muestras_5_8]))
            )

    if len(desplazamientos) < 3:
        raise ValueError(
            "No hay suficientes radios coincidentes para estimar el desplazamiento temporal."
        )
    return float(np.median(desplazamientos))


def crear_mascara_sin_outliers(
    radios: np.ndarray,
    grupos: np.ndarray,
) -> np.ndarray:
    """Marca outliers respecto a la mediana local, excepto los puntos de la cola."""
    mascara = np.isfinite(radios)
    for grupo in (1, 2):
        indices = np.flatnonzero(mascara & (grupos == grupo))
        if indices.size == 0:
            continue
        radios_grupo = radios[indices]
        mediana_local = median_filter(
            radios_grupo,
            size=VENTANA_FILTRO_OUTLIERS,
            mode="nearest",
        )
        desviacion_local = np.abs(radios_grupo - mediana_local)
        mad_local = median_filter(
            desviacion_local,
            size=VENTANA_FILTRO_OUTLIERS,
            mode="nearest",
        )
        inicio_cola = np.flatnonzero(
            mediana_local <= RADIO_COLA_PROTEGIDA_MM
        )
        if inicio_cola.size:
            es_cola = np.arange(radios_grupo.size) >= inicio_cola[0]
        else:
            es_cola = np.zeros(radios_grupo.size, dtype=bool)
        umbral = np.maximum(
            UMBRAL_MAD_OUTLIERS * 1.4826 * mad_local,
            UMBRAL_ABSOLUTO_OUTLIER_MM,
        )
        es_outlier = (desviacion_local > umbral) & ~es_cola
        mascara[indices[es_outlier]] = False
    return mascara


archivos = sorted(
    glob.glob(PATRON_ARCHIVOS),
    key=lambda archivo: int(archivo.rsplit("_", 1)[1].split(".")[0]),
)  # glob.glob busca todos los archivos que coincidan con el patron Tracking_IA_evaporacion_alcohol_*.
if not archivos:
    raise FileNotFoundError(f"No se encontraron archivos: {PATRON_ARCHIVOS}") #En caso de que no se encuentren archivos, te lanza un error indicando que no se encontraron archivos con la ruta especifica

angulos = np.linspace(-np.pi, np.pi, NUM_ANGULOS, endpoint=False) #define angulos entre -pi y pi equiespaciados NUM_ANGULOS. endpoint=False significa que el valor final no se incluye en el array, por lo que el último valor será ligeramente menor que pi. Esto es útil para evitar la duplicación de puntos en un círculo completo.
areas_mm2 = []
radios_por_frame = []
grupo_por_frame = []

for archivo in archivos:
    numero_archivo = int(archivo.rsplit("_", 1)[1].split(".")[0])
    if 1 <= numero_archivo <= 4:
        grupo = 1
        pixeles_por_mm = PIXELES_POR_MM_1_4
    elif 5 <= numero_archivo <= 8:
        grupo = 2
        pixeles_por_mm = PIXELES_POR_MM_5_8
    else:
        raise ValueError(f"El archivo no pertenece a los grupos 1–4 o 5–8: {archivo}")

    with np.load(archivo) as datos: #carga de archivos y datos
        claves = sorted(datos.files, key=lambda clave: int(clave.split("_")[1]))#Esto es para ordenar numericamente los nobres de las matrices que contiene las coordenadas del contorno
        for clave in claves: #Para todos los archivos ya ordenados...
            borde = datos[clave] #Ej de el archivo n aisla la matriz m, que es el borde
            radios = np.full(NUM_ANGULOS, np.nan) #crea un array de radios con tamaño NUM_ANGULOS y lo llena con nan (nada)
            if len(borde) >= 3:
                x_px, y_px = borde[:, 0], borde[:, 1] #aqui separa y ordena las coordenadas de los puntos que conforman el borde en pixeles.
                area_px2 = calcular_area_shoelace(x_px, y_px) #aplica el teorema de green para calcular el area.
                escala_mm_px = 1.0 / pixeles_por_mm
                areas_mm2.append(area_px2 * escala_mm_px**2) # es lo mismo que longitud * pixel^2, para convertir a mm^2. Se agrega a la lista de areas_mm2

                x_mm = x_px * escala_mm_px #conversion de escala
                y_mm = y_px * escala_mm_px #lo mismo
                xc, yc = np.mean(x_mm), np.mean(y_mm) #calcula el centro de forma aproximada 
                radio = np.hypot(x_mm - xc, y_mm - yc) #calcula el radio, np.hypot es equivalente a sqrt(x^2 + y^2) pero más estable numéricamente.
                theta = np.arctan2(y_mm - yc, x_mm - xc) #esto es para en angulo y se usa np.artan2 para evitar los infinitos.

                orden = np.argsort(theta) #np.argsort ordena los indices de theta de mayor a menor para tener todo de manera coherente
                theta_ordenado, radio_ordenado = theta[orden], radio[orden] #aqui se guardan los radios y angulos ya ordenados seguna lo definido arriaba
                theta_unico, indices = np.unique(theta_ordenado, return_index=True) #para eliminar duplicados
                radio_unico = radio_ordenado[indices] #solo deja los radios que corresponden a los angulos no duplicados

                if len(theta_unico) >= 3:
                    theta_ext = np.concatenate(
                        ([theta_unico[-1] - 2 * np.pi], theta_unico, [theta_unico[0] + 2 * np.pi])
                    )
                    radio_ext = np.concatenate(([radio_unico[-1]], radio_unico, [radio_unico[0]])) #revisar esta parte que está rara
                    radios = np.interp(angulos, theta_ext, radio_ext) # y esta también, interpola los radios para que coincidan con los angulos definidos al principio ¿por que?
            else:
                areas_mm2.append(np.nan)

            radios_por_frame.append(radios)
            grupo_por_frame.append(grupo)

num_frames = len(areas_mm2)
t = np.arange(num_frames) / FPS #define la escala de tiempo
areas_mm2 = np.asarray(areas_mm2)
radios_por_frame = np.asarray(radios_por_frame)
grupo_por_frame = np.asarray(grupo_por_frame)
radio_equivalente_area = np.sqrt(areas_mm2 / np.pi)
radio_medio_por_frame = np.nanmean(radios_por_frame, axis=1)
desplazamiento_tiempo = estimar_desplazamiento_temporal(
    t,
    radio_medio_por_frame,
    grupo_por_frame,
)
t[grupo_por_frame == 2] += desplazamiento_tiempo
print(f"Desplazamiento temporal aplicado a los archivos 5–8: {desplazamiento_tiempo:.3f} s")
inicio_grupo_por_frame = np.zeros(num_frames, dtype=int)
for indice_frame in range(1, num_frames):
    inicio_grupo_por_frame[indice_frame] = (
        indice_frame
        if grupo_por_frame[indice_frame] != grupo_por_frame[indice_frame - 1]
        else inicio_grupo_por_frame[indice_frame - 1]
    )

colores_grupo = {1: "steelblue", 2: "darkorange"}
nombres_grupo = {1: "Archivos 1–4", 2: "Archivos 5–8"}
mascara_sin_outliers = crear_mascara_sin_outliers(
    radio_equivalente_area,
    grupo_por_frame,
)
for grupo in (1, 2):
    cantidad_outliers = np.count_nonzero(
        (grupo_por_frame == grupo)
        & np.isfinite(radio_equivalente_area)
        & ~mascara_sin_outliers
    )
    print(f"Puntos de ruido excluidos ({nombres_grupo[grupo]}): {cantidad_outliers}")

mascara_datos_validos = mascara_sin_outliers & np.isfinite(t)
mascara_ajuste = (grupo_por_frame == 1) & mascara_datos_validos
if np.count_nonzero(mascara_ajuste) < 3:
    raise ValueError("No hay suficientes datos válidos para ajustar los archivos 1–4.")

ajuste = linregress(t[mascara_ajuste], radio_equivalente_area[mascara_ajuste])
radio_equivalente_ajustada = np.full(num_frames, np.nan)
residuos = np.full(num_frames, np.nan)
# Ambos grupos se comparan contra la tendencia inicial para mostrar la ruptura.
radio_equivalente_ajustada[mascara_datos_validos] = (
    ajuste.intercept + ajuste.slope * t[mascara_datos_validos]
)
residuos[mascara_datos_validos] = (
    radio_equivalente_area[mascara_datos_validos]
    - radio_equivalente_ajustada[mascara_datos_validos]
)

mascaras_grupo = {
    grupo: (grupo_por_frame == grupo) & mascara_datos_validos
    for grupo in (1, 2)
}
espectro_radial = np.fft.rfft(radios_por_frame, axis=1)
amplitud_modo_cero_por_frame = (
    np.abs(espectro_radial[:, 0]) / NUM_ANGULOS
)
rmse_residuos = {
    grupo: float(np.sqrt(np.mean(residuos[mascara] ** 2)))
    for grupo, mascara in mascaras_grupo.items()
}
cantidad_ajuste = int(np.count_nonzero(mascara_ajuste))
desviacion_residual = float(
    np.sqrt(np.sum(residuos[mascara_ajuste] ** 2) / (cantidad_ajuste - 2))
)

print(f"Ajuste lineal del radio equivalente del área ({nombres_grupo[1]})")
print(f"  Pendiente:                    {ajuste.slope:.6g} mm/s")
print(f"  Intercepto:                   {ajuste.intercept:.6g} mm")
print(f"  R-cuadrado:                   {ajuste.rvalue**2:.6g}")
print(f"  Valor p:                      {ajuste.pvalue}")
print(f"  Error estandar de pendiente:  {ajuste.stderr:.6g} mm/s")
print(f"  RMSE de residuos 1–4:         {rmse_residuos[1]:.6g} mm")
print(f"  RMSE de residuos 5–8:         {rmse_residuos[2]:.6g} mm")
print(f"  Desviacion residual 1–4:      {desviacion_residual:.6g} mm")
print(f"  Fotogramas del ajuste:        {cantidad_ajuste}")

fig_area, ax_area = plt.subplots(figsize=(10, 6))
for grupo in (1, 2):
    mascara_grupo = mascaras_grupo[grupo]
    ax_area.plot(
        t[mascara_grupo],
        radio_equivalente_area[mascara_grupo],
        marker="." if grupo == 1 else "x",
        linestyle="None",
        color="steelblue",
        markersize=3 if grupo == 1 else 2,
        label=f"Datos {nombres_grupo[grupo]}",
    )

tiempo_ajuste = np.linspace(
    float(np.min(t[mascara_datos_validos])),
    float(np.max(t[mascara_datos_validos])),
    200,
)
radio_ajustado = ajuste.intercept + ajuste.slope * tiempo_ajuste
ax_area.plot(
    tiempo_ajuste,
    radio_ajustado,
    color="darkorange",
    linewidth=2,
    label=f"Ajuste lineal {nombres_grupo[1]}",
)
ax_area.set_ylabel("Radio (mm)")
ax_area.set_xlabel("Tiempo (s)")
ax_area.grid(True, linestyle="--", alpha=0.5)
ax_area.legend()
fig_area.tight_layout()

fig_residuos, ax_residuos = plt.subplots(figsize=(10, 5))
ax_residuos.axhline(0, color="black", linestyle=":", linewidth=1)
for grupo in (1, 2):
    mascara_grupo = mascaras_grupo[grupo]
    ax_residuos.plot(
        t[mascara_grupo],
        residuos[mascara_grupo],
        marker="." if grupo == 1 else "x",
        linestyle="None",
        color="teal",
        markersize=3 if grupo == 1 else 2,
        label=nombres_grupo[grupo],
    )
ax_residuos.set_xlabel("Tiempo (s)")
ax_residuos.set_ylabel("Residuo del radio (mm)")
ax_residuos.grid(True, linestyle="--", alpha=0.5)
ax_residuos.legend()
fig_residuos.tight_layout()

fig_estadisticos, ax_estadisticos = plt.subplots(figsize=(10, 3))
fig_estadisticos.suptitle("Estadísticos del ajuste lineal")
ax_estadisticos.axis("off")
ax_estadisticos.text(
    0.02,
    0.95,
    (
        f"Ajuste {nombres_grupo[1]}: pendiente={ajuste.slope:.5g} mm/s, "
        f"intercepto={ajuste.intercept:.5g} mm, R²={ajuste.rvalue**2:.5g}, "
        f"p={ajuste.pvalue:.4g}, error estándar={ajuste.stderr:.4g} mm/s, "
        f"N={cantidad_ajuste}\n\n"
        f"Residuos respecto a ese ajuste: RMSE {nombres_grupo[1]}="
        f"{rmse_residuos[1]:.4g} mm; RMSE {nombres_grupo[2]}="
        f"{rmse_residuos[2]:.4g} mm\n"
        f"Desviación residual {nombres_grupo[1]}={desviacion_residual:.4g} mm"
    ),
    va="top",
    wrap=True,
    fontsize="medium",
)
fig_estadisticos.tight_layout()

# MODO_MAXIMO = 13
# modos = np.arange(0, MODO_MAXIMO + 1)

# # 1. FFT Espacial COMPLETA (sin restar la media, para preservar el Modo 0 y 1)
# espectro_espacial = np.fft.rfft(radios_por_frame, axis=1)

# # 2. Reconstrucción Superpuesta (Suma exacta de Modos 0 a 13 vía Transformada Inversa)
# espectro_truncado = np.zeros_like(espectro_espacial)
# espectro_truncado[:, :MODO_MAXIMO + 1] = espectro_espacial[:, :MODO_MAXIMO + 1]
# radios_reconstruidos = np.fft.irfft(espectro_truncado, n=NUM_ANGULOS, axis=1)

# # 3. Cálculo riguroso de Amplitudes Modales
# amplitudes_modales = (2.0 / NUM_ANGULOS) * np.abs(espectro_espacial[:, :MODO_MAXIMO + 1].T)
# amplitudes_modales[0, :] /= 2.0  # El modo 0 no lleva el factor 2 de simetría hermitiana

# modos_graficar = np.arange(2, 7)
# fases_modales = np.unwrap(
#     np.angle(espectro_espacial[:, modos_graficar]),
#     axis=0,
# ).T
# # Corrige el origen angular para expresar la fase en cos(n * theta + fase).
# fases_modales -= modos_graficar[:, np.newaxis] * angulos[0]


# fig_anim = plt.figure(figsize=(16, 6))
# fig_anim.suptitle(f"Reconstrucción (Modos 0-{MODO_MAXIMO}), Amplitudes y FFT Temporal")

# ax_contorno = fig_anim.add_subplot(1, 3, 1, projection="polar")
# ax_modos = fig_anim.add_subplot(1, 3, 2)
# ax_fft = fig_anim.add_subplot(1, 3, 3)

# # PANEL 1
# radio_maximo = float(np.nanmax(radios_por_frame))
# ax_contorno.set_ylim(0, radio_maximo * 1.1)
# ax_contorno.set_title("Datos Reales vs Reconstrucción")
# linea_contorno, = ax_contorno.plot([], [], color="gray", alpha=0.5, linewidth=3, label="Datos Crudos")
# linea_reconstruccion, = ax_contorno.plot([], [], color="darkorange", linewidth=1.5, label="Suma Modos 0-13")
# ax_contorno.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1), fontsize="small")

# # PANEL 2
# colores = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, len(modos)))
# barras = ax_modos.bar(modos, np.zeros(len(modos)), color=colores)
# ax_modos.set_xticks(modos)
# ax_modos.set_xlim(-0.7, MODO_MAXIMO + 0.7)
# ax_modos.set_yscale("log") # OJO: Sin esto, el Modo 0 invisibiliza al resto
# ax_modos.set_ylim(1e-4, max(float(np.max(amplitudes_modales)), 1e-2) * 1.5)
# ax_modos.set_xlabel("Modo Espacial n")
# ax_modos.set_ylabel("Amplitud (mm) [Escala Log]")
# ax_modos.set_title("Amplitudes Modales Espaciales")
# ax_modos.grid(axis="y", linestyle="--", alpha=0.5)

# # PANEL 3
# frecuencias = np.fft.rfftfreq(VENTANA_FFT, d=1.0 / FPS)
# lineas_fft = [
#     ax_fft.plot(frecuencias, np.zeros_like(frecuencias), color=color, label=f"n={modo}")[0]
#     for modo, color in zip(modos, colores)
# ]
# ax_fft.set_xlim(0, FPS / 2.0)

# #Aqui se saca el modo cero porque si no los otros no se ven
# limite_y_fft = max(float(np.max(amplitudes_modales[2:, :])) * 1.5, 1e-3)
# ax_fft.set_ylim(0, limite_y_fft)
# ax_fft.set_xlabel("Frecuencia (Hz)")
# ax_fft.set_ylabel("Amplitud (mm)")
# ax_fft.set_title(f"FFT temporal (ventana de {VENTANA_FFT / FPS:.1f} s)")
# ax_fft.grid(True, linestyle="--", alpha=0.5)
# ax_fft.legend(fontsize="x-small", loc="upper right", ncol=2)

# def actualizar(frame: int):
#     # 1. Actualización de contornos
#     linea_contorno.set_data(angulos, radios_por_frame[frame])
#     linea_reconstruccion.set_data(angulos, radios_reconstruidos[frame])
    
#     # 2. Actualización de barras modales
#     for barra, amplitud in zip(barras, amplitudes_modales[:, frame]):
#         barra.set_height(max(amplitud, 1e-5)) # Evita error de log(0)

#     # 3. Actualización de FFT Temporal
#     inicio = max(inicio_grupo_por_frame[frame], frame + 1 - VENTANA_FFT)
#     senales = amplitudes_modales[:, inicio : frame + 1]
#     cantidad = senales.shape[1]
    
#     ventana = np.hanning(cantidad) if cantidad > 2 else np.ones(cantidad)
#     senales_centradas = senales - np.mean(senales, axis=1, keepdims=True)
    
#     espectros = np.abs(np.fft.rfft(senales_centradas * ventana, n=VENTANA_FFT, axis=1))
#     espectros *= 2.0 / np.sum(ventana)
#     espectros[:, 0] *= 0.5
#     if VENTANA_FFT % 2 == 0:
#         espectros[:, -1] *= 0.5
        
#     for linea, espectro in zip(lineas_fft, espectros):
#         linea.set_ydata(espectro)

#     return (linea_contorno, linea_reconstruccion, *barras, *lineas_fft)

# # animacion = animation.FuncAnimation(
# #     fig_anim,
# #     actualizar,
# #     frames=num_frames,
# #     interval=1000.0 / FPS,
# #     repeat=False,
# #     blit=False, # Blit apagado previene colapsos con la escala logarítmica
# # )

# # animacion.save(
# #     "evaporacion_agua_2.mp4",
# #     writer="ffmpeg",
# #     fps=FPS,
# #     dpi=150,
# # )

# fig_amplitudes, ejes_amplitudes = plt.subplots(
#     len(modos_graficar),
#     1,
#     figsize=(10, 10),
#     sharex=True,
# )
# fig_amplitudes.suptitle("Evolución temporal de las amplitudes modales")
# for eje, modo in zip(ejes_amplitudes, modos_graficar):
#     for grupo in (1, 2):
#         mascara_grupo = grupo_por_frame == grupo
#         eje.plot(
#             t[mascara_grupo],
#             amplitudes_modales[modo, mascara_grupo],
#             color=colores_grupo[grupo],
#             label=nombres_grupo[grupo],
#         )
#     eje.set_ylabel("Amplitud (mm)")
#     eje.set_title(f"Modo {modo}")
#     eje.grid(True, linestyle="--", alpha=0.5)
#     eje.legend(fontsize="small")
# ejes_amplitudes[-1].set_xlabel("Tiempo (s)")
# fig_amplitudes.tight_layout(rect=(0, 0, 1, 0.97))

# fig_fases, ejes_fases = plt.subplots(
#     len(modos_graficar),
#     1,
#     figsize=(10, 10),
#     sharex=True,
# )
# fig_fases.suptitle("Evolución temporal de la fase modal")
# intervalo_ajuste_fase = (t >= 0.0) & (t <= 60.0)
# for eje, modo, fase in zip(ejes_fases, modos_graficar, fases_modales):
#     for grupo in (1, 2):
#         mascara_grupo = grupo_por_frame == grupo
#         eje.plot(
#             t[mascara_grupo],
#             fase[mascara_grupo],
#             color=colores_grupo[grupo],
#             label=nombres_grupo[grupo],
#         )
#         mascara_ajuste = mascara_grupo & intervalo_ajuste_fase
#         if 3 <= modo <= 6 and np.count_nonzero(mascara_ajuste) >= 2:
#             ajuste_fase = linregress(t[mascara_ajuste], fase[mascara_ajuste])
#             fase_ajustada = (
#                 ajuste_fase.intercept + ajuste_fase.slope * t[mascara_ajuste]
#             )
#             eje.plot(
#                 t[mascara_ajuste],
#                 fase_ajustada,
#                 color=colores_grupo[grupo],
#                 linestyle="--",
#                 label=(
#                     f"Ajuste 0–60 s {nombres_grupo[grupo]} "
#                     f"(pendiente={ajuste_fase.slope:.4g} rad/s)"
#                 ),
#             )
#     eje.set_ylabel("Fase (rad)")
#     eje.set_title(f"Modo {modo}")
#     eje.grid(True, linestyle="--", alpha=0.5)
#     eje.legend(fontsize="small")
# ejes_fases[-1].set_xlabel("Tiempo (s)")
# fig_fases.tight_layout(rect=(0, 0, 1, 0.97))

# amplitud_modo_5 = amplitudes_modales[5, :]

# fig_radio_amplitud, ax_radio_amplitud = plt.subplots(figsize=(9, 5))
# for grupo in (1, 2):
#     mascara_grupo = grupo_por_frame == grupo
#     indices_radio_medio = np.flatnonzero(mascara_grupo)
#     indices_radio_medio = indices_radio_medio[
#         np.argsort(radio_medio_por_frame[indices_radio_medio])
#     ]
#     indices_radio_area = np.flatnonzero(
#         mascara_grupo & np.isfinite(radio_equivalente_area)
#     )
#     indices_radio_area = indices_radio_area[
#         np.argsort(radio_equivalente_area[indices_radio_area])
#     ]
#     ax_radio_amplitud.plot(
#         radio_medio_por_frame[indices_radio_medio],
#         amplitud_modo_5[indices_radio_medio],
#         color=colores_grupo[grupo],
#         label=f"Radio medio del contorno, {nombres_grupo[grupo]}",
#     )
#     ax_radio_amplitud.plot(
#         radio_equivalente_area[indices_radio_area],
#         amplitud_modo_5[indices_radio_area],
#         color=colores_grupo[grupo],
#         linestyle="--",
#         label=f"Radio equivalente del área, {nombres_grupo[grupo]}",
#     )
# ax_radio_amplitud.set_xlabel("Radio (mm)")
# ax_radio_amplitud.set_ylabel("Amplitud del modo 5 (mm)")
# ax_radio_amplitud.set_title("Amplitud del modo 5 vs. radio")
# ax_radio_amplitud.grid(True, linestyle="--", alpha=0.5)
# ax_radio_amplitud.legend()

fig_comparacion, ax_comparacion = plt.subplots(figsize=(11, 6))
fig_comparacion.suptitle("Radio equivalente y amplitud del modo 0 en el tiempo")
for grupo in (1, 2):
    mascara_grupo = (
        mascaras_grupo[grupo]
        & np.isfinite(amplitud_modo_cero_por_frame)
    )
    marcador = "." if grupo == 1 else "x"
    ax_comparacion.plot(
        t[mascara_grupo],
        radio_equivalente_area[mascara_grupo],
        marker=marcador,
        linestyle="None",
        color="steelblue",
        markersize=3 if grupo == 1 else 2,
        label=f"Radio desde el área, {nombres_grupo[grupo]}",
    )
    ax_comparacion.plot(
        t[mascara_grupo],
        amplitud_modo_cero_por_frame[mascara_grupo],
        marker=marcador,
        linestyle="None",
        color="darkorange",
        markersize=3 if grupo == 1 else 2,
        label=f"Amplitud modo 0, {nombres_grupo[grupo]}",
    )
ax_comparacion.set_xlabel("Tiempo (s)")
ax_comparacion.set_ylabel("Radio / amplitud (mm)")
ax_comparacion.grid(True, linestyle="--", alpha=0.5)
ax_comparacion.legend()
fig_comparacion.tight_layout()

plt.show()

import glob
from pathlib import Path
import numpy as np

# ==============================================================================
# CONFIGURACIÓN DEL MERGE
# ==============================================================================
PATRON_ENTRADA = "Tracking_IA_evaporacion_alcohol_*.npz"
ARCHIVO_SALIDA = "Tracking_IA_evaporacion_alcoholA_COMPLETO.npz"

# Opcional: filtrar qué números de archivo incluir (ej. range(1, 5) para 1..4)
# Si es None, fusiona todos los archivos que coincidan con el patrón.
RANGO_ARCHIVOS = range(5, 9)  # Ejemplo: range(1, 5)


# ==============================================================================
# EJECUCIÓN DEL MERGE
# ==============================================================================
def extraer_indice_final(nombre_archivo: str) -> int:
    """Extrae el número final del nombre (ej. 'archivo_12.npz' -> 12)."""
    return int(Path(nombre_archivo).stem.rsplit("_", 1)[1])


def extraer_indice_clave(clave: str) -> int:
    """Extrae el número de frame de la clave interna (ej. 'frame_45' -> 45)."""
    partes = clave.split("_")
    return int(partes[1]) if len(partes) > 1 and partes[1].isdigit() else 0


archivos = sorted(glob.glob(PATRON_ENTRADA), key=extraer_indice_final)

# Evitar incluir el propio archivo de salida si ya existe y coincide con el patrón
archivos = [f for f in archivos if Path(f).name != Path(ARCHIVO_SALIDA).name]

if RANGO_ARCHIVOS is not None:
    archivos = [f for f in archivos if extraer_indice_final(f) in RANGO_ARCHIVOS]

if not archivos:
    raise FileNotFoundError(f"No se encontraron archivos con el patrón: {PATRON_ENTRADA}")

diccionario_unificado = {}
indice_global = 0

print("Iniciando fusión de archivos .npz:")
for ruta in archivos:
    with np.load(ruta) as datos:
        claves_ordenadas = sorted(datos.files, key=extraer_indice_clave)
        cantidad_local = len(claves_ordenadas)

        for clave in claves_ordenadas:
            diccionario_unificado[f"frame_{indice_global}"] = datos[clave]
            indice_global += 1

    print(f"  + {Path(ruta).name}: {cantidad_local} fotogramas agregados")

# Guardar de forma comprimida (mantiene compatibilidad total con tu código principal)
np.savez_compressed(ARCHIVO_SALIDA, **diccionario_unificado)

print("-" * 55)
print(f"Merge completado exitosamente: {ARCHIVO_SALIDA}")
print(f"Total de fotogramas unificados: {indice_global}")
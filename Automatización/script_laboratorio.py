import pyvisa

def paso1_identificacion(rm):
    while True:
        recursos = rm.list_resources()
def paso1_identificacion(rm):
    while True:
        recursos = rm.list_resources()
        if not recursos:
            print("\n[Paso 1] No se encontraron equipos conectados.")
        else:
            print(f"\n[Paso 1] Se encontraron {len(recursos)} equipos conectados:")
            for i, res in enumerate(recursos):
                print(f"  [{i}] {res}")
        
        accion = input("¿Desea avanzar (A) o volver a escanear (E)?: ").strip().upper()
        if accion == 'A':
            if recursos: return recursos
            else: print("No se puede avanzar sin equipos en el bus.")

def paso2_asignacion(rm, recursos):
    equipos_asignados = {}
    conteo_nombres_base = {} 
    
    for res in recursos:
        while True:
            inst = None
            try:
                inst = rm.open_resource(res)
                inst.timeout = 2000
                idn = inst.query('*IDN?').strip()
                
                campos_idn = idn.split(',')
                nombre_base = 'desconocido'
                marca, modelo = "Desconocida", "Desconocido"
                
                if len(campos_idn) >= 2:
                    marca, modelo = campos_idn[0].strip().upper(), campos_idn[1].strip().upper()
                    
                    if any(x in modelo for x in ['AFG', 'AWG']): nombre_base = 'fungen'
                    elif any(x in modelo for x in ['TDS', 'TBS', 'DPO', 'MSO', 'DSO']): nombre_base = 'osci'
                    elif 'SR830' in modelo: nombre_base = 'lock'
                    elif '34401' in modelo:
                        nombre_base = 'mult'
                        if 'HEWLETT-PACKARD' in marca or 'HP' in marca: print(f"\n[INFO] Multímetro antiguo (HP) en {res}.")
                        elif 'AGILENT' in marca: print(f"\n[INFO] Multímetro moderno (Agilent) en {res}.")
                    elif 'B29' in modelo: nombre_base = 'smu'
                else:
                    if 'SR830' in idn.upper(): nombre_base = 'lock'
                
                print(f"\nRecurso: {res}")
                if nombre_base == 'desconocido': print(f"Equipo desconocido: {idn}")
                else: print(f"Equipo reconocido temporalmente como '{nombre_base}'")
                
                accion = input("¿Confirmar (C), reintentar (R) o nombrar manualmente (M)?: ").strip().upper()
                
                if accion in ['C', 'M']:
                    if accion == 'M': nombre_base = input("Ingrese el nombre base: ").strip()
                    
                    if nombre_base in conteo_nombres_base:
                        conteo_nombres_base[nombre_base] += 1
                        nombre_final = f"{nombre_base}_{conteo_nombres_base[nombre_base]}"
                        if conteo_nombres_base[nombre_base] == 2 and nombre_base in equipos_asignados:
                            equipos_asignados[f"{nombre_base}_1"] = equipos_asignados.pop(nombre_base)
                            print(f"  [Aviso] El equipo anterior se renombró a '{nombre_base}_1'.")
                    else:
                        conteo_nombres_base[nombre_base] = 1
                        nombre_final = nombre_base
                    
                    equipos_asignados[nombre_final] = inst
                    print(f"  -> Guardado como: {nombre_final}")
                    break
                elif accion == 'R':
                    inst.close()
                    continue
            except pyvisa.errors.VisaIOError:
                print(f"Error al leer {res}.")
                if input("¿Manual (M) o ignorar (I)?: ").strip().upper() == 'M':
                    equipos_asignados[input("Nombre final: ").strip()] = inst 
                else: inst.close()
                break
    return equipos_asignados

def paso3_prueba(equipos):
    print("\n[Paso 3] Iniciando pruebas de comunicación específica...")
    for nombre, inst in equipos.items():
        if nombre.startswith('osci'): comando = '*TST?'
        elif nombre.startswith('fungen') or nombre.startswith('smu'): comando = 'OUTP?'
        elif nombre.startswith('lock'): comando = 'OUTX?'
        elif nombre.startswith('mult'): comando = 'SYST:ERR?' 
        else: comando = '*IDN?' 
            
        try: print(f"[EXITO] {nombre} respondió a '{comando}': {inst.query(comando).strip()}")
        except pyvisa.errors.VisaIOError: print(f"[ERROR] '{nombre}' no respondió al comando {comando}.")

def guardar_configuracion(equipos, nombre_archivo="config_equipos.py"):
    """Escribe el archivo de enlace instanciando las clases directamente con el string de dirección."""
    print(f"\n[Guardado] Generando archivo de enlace: {nombre_archivo}...")
    try:
        with open(nombre_archivo, "w") as f:
            f.write("# Archivo autogenerado de hardware\n\n")
            f.write("from clases_lab import MultimetroB2900A, FuenteAlimentacion\n\n")
            
            for nombre, inst in equipos.items():
                direccion = inst.resource_name
                
                if nombre.startswith('mult'):
                    f.write(f"{nombre} = MultimetroB2900A('{direccion}')\n")
                elif 'fuente' in nombre:
                    f.write(f"{nombre} = FuenteAlimentacion('{direccion}')\n")
                elif nombre.startswith('osci'):
                    f.write(f"{nombre} = TDS1002B('{direccion}')\n")
                else:
                    # Equipos sin clase definida quedan como variables de texto para manejo manual
                    f.write(f"{nombre}_addr = '{direccion}'\n")
                
        print("[EXITO] Archivo generado exitosamente.")
    except IOError as e:
        print(f"[ERROR] Fallo de escritura: {e}")

def main():
    rm = pyvisa.ResourceManager()
    recursos = paso1_identificacion(rm)
    equipos = paso2_asignacion(rm, recursos)
    paso3_prueba(equipos)
    guardar_configuracion(equipos)
    print("\nInicialización del laboratorio finalizada.")
    for inst in equipos.values(): inst.close()


def main():
    identificar_equipos()

if __name__ == "__main__":
    main()
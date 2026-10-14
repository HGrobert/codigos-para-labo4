import time
import csv
import os
from datetime import datetime

class ExperimentoBarrido:
    def __init__(self, smu, nombre_archivo_base, limite_voltaje=6.0, tolerancia_T=0.2, tiempo_muestreo=1):
        """
        Configura el experimento y prepara un archivo CSV seguro.
        """
        self.smu = smu
        self.limite_voltaje = limite_voltaje
        self.tolerancia_T = tolerancia_T
        self.tiempo_muestreo = tiempo_muestreo
        
        # [Probable] Evita sobrescribir datos generando un nombre único si el archivo ya existe
        if os.path.exists(f"{nombre_archivo_base}.csv"):
            marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.nombre_archivo = f"{nombre_archivo_base}_{marca_tiempo}.csv"
        else:
            self.nombre_archivo = f"{nombre_archivo_base}.csv"
            
        with open(self.nombre_archivo, mode='w', newline='') as archivo:
            writer = csv.writer(archivo)
            writer.writerow(['Tiempo_s', 'Voltaje_V', 'Corriente_A', 'T_Caliente_K', 'T_Frio_K'])

    def _guardar_lectura(self, tiempo, voltaje, corriente, t_caliente, t_frio):
        """Añade una fila de datos al disco sin cargar el archivo completo en RAM."""
        with open(self.nombre_archivo, mode='a', newline='') as archivo:
            writer = csv.writer(archivo)
            writer.writerow([tiempo, voltaje, corriente, t_caliente, t_frio])

    def ejecutar(self, corrientes_barrido, func_medir_frio, func_medir_caliente, temp_emergencia=338):
        """
        Ejecuta el barrido.
        Parámetros:
        - func_medir_frio: Función/Método que retorna el float de la temperatura fría.
        - func_medir_caliente: Función/Método que retorna el float de la temperatura caliente.
        """
        self.smu.write(':SOUR1:FUNC:MODE CURR')
        self.smu.write(f':SENS1:VOLT:PROT {self.limite_voltaje}')
        
        ti = time.time()
        
        try:
            for i_curr in corrientes_barrido:
                self.smu.write(f':SOUR1:CURR {i_curr}')
                # Activa la salida si no estaba activa
                self.smu.write(':OUTP ON') 
                
                T_caliente_prev = 0 
                
                while True:
                    time.sleep(self.tiempo_muestreo)
                    
                    corriente = float(self.smu.query(':MEAS:CURR:DC?'))
                    voltaje = float(self.smu.query(':MEAS:VOLT:DC?'))
                    
                    # Llamada a las funciones inyectadas
                    T_frio = func_medir_frio()
                    T_caliente = func_medir_caliente()
                    
                    tiempo_actual = time.time() - ti
                    self._guardar_lectura(tiempo_actual, voltaje, corriente, T_caliente, T_frio)
                    
                    if T_caliente > temp_emergencia:
                        print('¡TEMPERATURA CRÍTICA! Abortando ensayo de emergencia...')
                        return  # El bloque finally apagará la fuente automáticamente
                        
                    if T_caliente_prev != 0 and abs(T_caliente - T_caliente_prev) < self.tolerancia_T:
                        break 
                        
                    T_caliente_prev = T_caliente
                    
        except Exception as e:
            # Captura errores de PyVISA, desconexiones, o divisiones por cero en tus funciones térmicas
            print(f"Error crítico durante la ejecución: {e}")
            raise
            
        finally:
            # [Seguro] Este bloque se ejecuta SIEMPRE: éxito, error o interrupción manual.
            self.smu.write(':OUTP OFF')
            print(f"Fuente apagada por seguridad. Datos salvados en '{self.nombre_archivo}'.")


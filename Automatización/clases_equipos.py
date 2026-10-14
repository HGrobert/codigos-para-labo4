import pyvisa as visa
import numpy as np

class AFG3021B:
    
    def __init__(self, name):
        self._generador = visa.ResourceManager().open_resource(name)
        print(self._generador.query('*IDN?'))
        
        #Activa la salida
        self._generador.write('OUTPut1:STATe on')
        # self.setFrequency(1000)
        
    def __del__(self):
        self._generador.close()
        
    def setFrequency(self, freq):
        self._generador.write(f'FREQ {freq}')
        
    def getFrequency(self):
        return self._generador.query_ascii_values('FREQ?')
        
    def setAmplitude(self, freq):
        print('falta')
        
    def getAmplitude(self):
        print('falta')
        return 0

class TDS1002B:
    """Clase para el manejo osciloscopio TDS2000 usando PyVISA de interfaz
    """
    
    def __init__(self, name):
        self._osci = visa.ResourceManager().open_resource(name)
        print(self._osci.query("*IDN?"))

    	#Configuración de curva
        
        # Modo de transmision: Binario positivo.
        self._osci.write('DAT:ENC RPB') 
        # 1 byte de dato. Con RPB 127 es la mitad de la pantalla
        self._osci.write('DAT:WID 1')
        # La curva mandada inicia en el primer dato
        self._osci.write("DAT:STAR 1") 
        # La curva mandada finaliza en el último dato
        self._osci.write("DAT:STOP 2500") 

        #Adquisición por sampleo
        self._osci.write("ACQ:MOD SAMP")
				
        #Bloquea el control del osciloscopio
        self._osci.write("LOC")
    	
    def __del__(self):
        self._osci.close()			

    def config(self):
        #Seteo de canal
        self.set_channel(channel=1, scale=20e-3)
        self.set_channel(channel=2, scale=20e-3)
        self.set_time(scale=1e-3, zero=0)

    def unlock(self):
         #Desbloquea el control del osciloscopio
        self._osci.write("UNLOC")

    def set_channel(self, channel, scale, zero=0):
    	#if coup != "DC" or coup != "AC" or coup != "GND":
    	    #coup = "DC"
    	#self._osci.write("CH{0}:COUP ".format(canal) + coup) #Acoplamiento DC
    	#self._osci.write("CH{0}:PROB 
        self._osci.write("CH{0}:SCA {1}".format(channel, scale))
        self._osci.write("CH{0}:POS {1}".format(channel, zero))
	
    def get_channel(self, channel):
        return self._osci.query("CH{0}?".format(channel))
		
    def set_time(self, scale, zero=0):
        self._osci.write("HOR:SCA {0}".format(scale))
        self._osci.write("HOR:POS {0}".format(zero))	
	
    def get_time(self):
        return self._osci.query("HOR?")
	
    def read_data(self, channel):
        # Hace aparecer el canal en pantalla. Por si no está habilitado
        self._osci.write("SEL:CH{0} ON".format(channel)) 
        # Selecciona el canal
        self._osci.write("DAT:SOU CH{0}".format(channel)) 
    	#xze primer punto de la waveform
    	#xin intervalo de sampleo
    	#ymu factor de escala vertical
    	#yoff offset vertical
        xze, xin, yze, ymu, yoff = self._osci.query_ascii_values('WFMPRE:XZE?;XIN?;YZE?;YMU?;YOFF?;', 
                                                                 separator=';') 
        data = (self._osci.query_binary_values('CURV?', datatype='B', 
                                               container=np.array) - yoff) * ymu + yze        
        tiempo = xze + np.arange(len(data)) * xin
        return tiempo, data
    
    def get_range(self, channel):
        xze, xin, yze, ymu, yoff = self._osci.query_ascii_values('WFMPRE:XZE?;XIN?;YZE?;YMU?;YOFF?;', 
                                                                 separator=';')         
        rango = (np.array((0, 255))-yoff)*ymu +yze
        return rango
    
    def get_measure(self):
        self._osci.write("DAT:SOU CH{0}".format(1))
        v1 = float(self._osci.query('MEASU:MEAS1:VAL?'))
        self._osci.write("DAT:SOU CH{0}".format(1))
        v2 = float(self._osci.query('MEASU:MEAS2:VAL?'))
        return v1, v2
    
    def transferencia(self):
        self._osci.write("DAT:SOU CH{0}".format(1))
        v1 = float(self._osci.query('MEASU:MEAS1:VAL?'))
        self._osci.write("DAT:SOU CH{0}".format(1))
        v2 = float(self._osci.query('MEASU:MEAS2:VAL?'))
        return v2/v1


class MultimetroB2900A:
    def __init__(self, name):
        """
        Inicializa la clase abriendo el recurso PyVISA a partir del string de dirección.
        """
        self.instrument = visa.ResourceManager().open_resource(name)
        self._load_tc_data()

    def _load_tc_data(self):
        # Carga el archivo CSV en memoria una sola vez
        data = np.loadtxt('termocupla_k_mv2T.csv', delimiter=',')
        self.temperature_vals = data[:, 0]  # K
        self.voltage_vals = data[:, 1]      # mV

    def tc_k_volt2temp_interp(self, mv_val):
        """Interpola el voltaje a temperatura usando las matrices en memoria."""
        return np.interp(mv_val, self.voltage_vals, self.temperature_vals)

    def obtener_temperatura_k(self, num_muestras=3):
        """
        Toma N mediciones secuenciales, las promedia y devuelve la temperatura en Kelvin.
        """
        suma_mv = 0.0

        for _ in range(num_muestras):
            # Lectura del instrumento en V, conversión a mV
            voltaje_v = float(self.instrument.query('MEAS:VOLT:DC?'))
            suma_mv += voltaje_v * 1000.0

        promedio_mv = suma_mv / num_muestras
        return self.tc_k_volt2temp_interp(promedio_mv)

class FuenteAlimentacion:
    def __init__(self, name):
        """
        Inicializa la clase abriendo el recurso PyVISA a partir del string de dirección.
        """
        self.instrument = visa.ResourceManager().open_resource(name)
        # Limpia registros de error internos del instrumento al inicio
        self.instrument.write('*CLS') 

    def configurar_salida(self, voltaje_v, limite_corriente_a):
        """Ajusta el nivel de voltaje de salida y la protección/límite de corriente."""
        self.instrument.write(f'VOLTage {voltaje_v}')
        self.instrument.write(f'CURRent {limite_corriente_a}')

    def activar_salida(self, estado: bool):
        """Enciende o apaga la etapa de potencia de la fuente."""
        if estado:
            self.instrument.write('OUTPut ON')
        else:
            self.instrument.write('OUTPut OFF')

    def medir_parametros(self, num_muestras=5):
        """
        Toma N mediciones secuenciales, las promedia para mitigar la fluctuación 
        de los últimos decimales, y retorna Voltaje, Corriente y Potencia.
        """
        suma_v = 0.0
        suma_i = 0.0

        for _ in range(num_muestras):
            v_val = float(self.instrument.query('MEASure:VOLTage?'))
            i_val = float(self.instrument.query('MEASure:CURRent?'))
            
            suma_v += v_val
            suma_i += i_val

        promedio_v = suma_v / num_muestras
        promedio_i = suma_i / num_muestras
        potencia_w = promedio_v * promedio_i

        return promedio_v, promedio_i, potencia_w
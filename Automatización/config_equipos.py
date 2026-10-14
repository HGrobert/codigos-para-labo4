# Archivo autogenerado de hardware

from clases_lab import MultimetroB2900A, FuenteAlimentacion

fungen_addr = 'USB0::0x0699::0x0346::C034165::INSTR'
osci = TDS1002B('USB0::0x0957::0x17A6::MY51360211::INSTR')
fuente = FuenteAlimentacion('GPIB0::8::INSTR')
mult_1 = MultimetroB2900A('GPIB0::22::INSTR')
mult_2 = MultimetroB2900A('GPIB0::23::INSTR')

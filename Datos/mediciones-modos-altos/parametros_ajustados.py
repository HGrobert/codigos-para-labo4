import numpy as np
import matplotlib.pyplot as plt

fs = np.array([50096.113, 150156.427, 248286.690, 349165.877])
fp = np.array([50284.052, 150220.160, 248323.463, 349193.664])

C = np.array([0.0184937209, 0.00147948038, 0.000406746495, 0.000212545793]) * 1e-12

C2 = np.array([2.4602, 1.7425, 1.3731, 1.3353]) * 1e-12 

fp_c = fs * np.sqrt(1 + C / C2)
diferencia = fp - fs
print(fs)
for i in range(len(fs)-1):
    tamaño = fs[i+1] - fs[i]
    print(tamaño)
    
plt.plot(fp, fp_c, 'o', color='blue', markersize=4, label='comparación')
plt.xlabel('f_p [Hz]')
plt.ylabel('f_{p,c} [Hz]')
plt.title('Comparación de frecuencias')
plt.legend()
#plt.show()
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

video_path = 'VID_20261028_151957.mp4'

if not os.path.exists(video_path):
    print(f"Error: No se encontró el archivo {video_path}.")
    exit()

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

x_roi, y_roi, w_roi, h_roi = 200, 200, 90, 90 
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

registro_ar = []
registro_areas = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    img_resized = cv2.resize(frame, (500, 500))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    roi_gray = gray[y_roi:y_roi+h_roi, x_roi:x_roi+w_roi]
    roi_blurred = cv2.medianBlur(roi_gray, 7)
    
    mascara_adaptativa = cv2.adaptiveThreshold(
        roi_blurred, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        blockSize=21, 
        C=4 
    )
    
    mascara_limpia = cv2.morphologyEx(mascara_adaptativa, cv2.MORPH_OPEN, kernel)
    mascara_limpia = cv2.morphologyEx(mascara_limpia, cv2.MORPH_CLOSE, kernel)
    
    contornos, _ = cv2.findContours(mascara_limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    mapa_calor = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    cv2.rectangle(mapa_calor, (x_roi, y_roi), (x_roi+w_roi, y_roi+h_roi), (0, 0, 255), 1)

    contornos_validos = [c for c in contornos if 100 < cv2.contourArea(c) < 5000]

    if contornos_validos:
        contorno_anillo = max(contornos_validos, key=cv2.contourArea)
        
        # --- NUEVO: RELLENADO SÓLIDO ---
        # Creamos una máscara local para rellenar la gota y obtener su forma sólida real
        mascara_solida = np.zeros_like(roi_gray)
        cv2.drawContours(mascara_solida, [contorno_anillo], -1, 255, thickness=cv2.FILLED)
        
        # Extraemos el contorno final de esta máscara sólida
        contornos_solidos, _ = cv2.findContours(mascara_solida, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contorno_gota = contornos_solidos[0]
        
        x, y, w, h = cv2.boundingRect(contorno_gota)
        area = cv2.contourArea(contorno_gota)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        registro_ar.append(aspect_ratio)
        registro_areas.append(area)

        contorno_gota_global = contorno_gota + np.array([x_roi, y_roi])
        epsilon = 0.007 * cv2.arcLength(contorno_gota_global, True)
        contorno_suave = cv2.approxPolyDP(contorno_gota_global, epsilon, True)

        cv2.drawContours(mapa_calor, [contorno_suave], -1, (255, 255, 255), 2)
        
        # Visualizamos la máscara rellena en lugar del anillo hueco
        cv2.imshow("Mascara Solida ROI", mascara_solida)
    else:
        registro_ar.append(np.nan)
        registro_areas.append(np.nan)
        cv2.imshow("Mascara Solida ROI", np.zeros_like(roi_gray))

    cv2.imshow("Tracking Dinamico", mapa_calor)
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if len(registro_ar) > 10:
    ar_array = np.array(registro_ar)
    nans, x_idx = np.isnan(ar_array), lambda z: z.nonzero()[0]
    if np.any(nans):
        ar_array[nans] = np.interp(x_idx(nans), x_idx(~nans), ar_array[~nans])

    ar_fluctuacion = ar_array - np.mean(ar_array)

    N = len(ar_fluctuacion)
    T = 1.0 / fps
    yf = np.fft.fft(ar_fluctuacion)
    xf = np.fft.fftfreq(N, T)[:N//2]
    amplitud = 2.0/N * np.abs(yf[0:N//2])

    plt.figure(figsize=(10, 4))
    plt.plot(xf, amplitud, color='g')
    plt.title('Espectro de Frecuencias de la Relación de Aspecto (Gota Sólida)')
    plt.xlabel('Frecuencia (Hz)')
    plt.ylabel('Amplitud')
    plt.xlim(0, fps/2)
    plt.grid(True)
    plt.show()
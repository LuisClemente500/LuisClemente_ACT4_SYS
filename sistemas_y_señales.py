# Luis Clemente
# Actividad formativa 4 – Implementación y análisis de un sistema de modulación en amplitud
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

#1. Parámetros básicos
fs = 500_000 #Hz, frecuencia de muestreo
t_len = 0.01 #s, duración total
t = np.arange(0, t_len, 1/fs) #vector de tiempo

#Señal de mensaje (baja frecuencia)
f_msg = 1_000 #Hz
msg = np.sin(2*np.pi*f_msg*t) #tono puro
msg_amp = 1.0                             

#Portadora (alta frecuencia)
f_carrier = 50_000      # Hz
carrier = np.cos(2*np.pi*f_carrier*t)

#2. Modulación AM 
m_index = 0.7 #índice de modulación (0 < m < 1)
am_signal = (1 + m_index * msg_amp * msg) * carrier

#3. Añadir ruido blanco 
snr_db = 20 #relación señal-ruido en dB
#Potencia de señal y ruido
sig_power = np.mean(am_signal**2)
noise_power = sig_power / (10**(snr_db/10))
noise = np.random.normal(scale=np.sqrt(noise_power), size=len(t))
am_noisy = am_signal + noise

#4. FFT para dominio de frecuencia
def plot_fft(signal, title):
    N = len(signal)
    yf = np.abs(fft(signal)) / N
    xf = fftfreq(N, 1/fs)
    #Solo positiva
    idx = xf >= 0
    plt.plot(xf[idx], yf[idx])
    plt.title(title)
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("|X(f)|")
    plt.xlim(0, 100_000)
    plt.grid(True)

#5. Gráficas
plt.figure(figsize=(10, 8))

plt.subplot(3, 1, 1)
plt.plot(t[:2000], msg[:2000])
plt.title("Señal de mensaje (1 kHz)")
plt.ylabel("Amplitud")

plt.subplot(3, 1, 2)
plt.plot(t[:2000], am_signal[:2000])
plt.title("Señal AM (tiempo)")
plt.ylabel("Amplitud")

plt.subplot(3, 1, 3)
plt.plot(t[:2000], am_noisy[:2000])
plt.title(f"Señal AM con ruido (SNR ≈ {snr_db} dB)")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plot_fft(am_signal, "Espectro de la señal AM (sin ruido)")
plt.show()

plt.figure(figsize=(8, 6))
plot_fft(am_noisy, "Espectro de la señal AM con ruido")
plt.show()

"""Generador de datos sintéticos de IANBA.

Crea, para cada sesión:
  - 63 variables de tamizaje (SNAP-IV, AQ-10, altas capacidades, DSTJ),
  - 10 landmarks de postura (x, y, z, visibilidad),
  - una serie temporal de sensores (acelerómetro y giroscopio, 50 muestras a 10 Hz).

Cada perfil modifica las distribuciones, y por eso el modelo tiene algo que aprender.
Guarda los resultados como CSV en la carpeta de datos (por ejemplo, en Drive).
"""
import os
import math
import numpy as np
import pandas as pd
import config

PROB_PERFIL = [0.35, 0.18, 0.20, 0.12, 0.15]

# Probabilidad de cada respuesta según el perfil: P(respuesta | perfil)
P_SNAP = {'Típico': [.40, .30, .20, .10], 'TEA': [.30, .30, .25, .15], 'TDAH': [.08, .17, .30, .45],
          'ACI': [.35, .30, .22, .13], 'DYA': [.25, .30, .25, .20]}
P_AQ = {'Típico': [.38, .30, .20, .12], 'TEA': [.08, .17, .30, .45], 'TDAH': [.28, .30, .24, .18],
        'ACI': [.30, .30, .24, .16], 'DYA': [.30, .30, .24, .16]}
P_ALTAS = {'Típico': [.30, .30, .25, .15], 'TEA': [.30, .30, .25, .15], 'TDAH': [.30, .30, .25, .15],
           'ACI': [.05, .13, .30, .52], 'DYA': [.35, .30, .22, .13]}
# DSTJ: (tiempo cuentas, tiempo copia, dígitos inversos, coordinación, errores de lectura)
DSTJ = {'Típico': (50, 65, 5, 15, 3), 'TEA': (55, 75, 5, 11, 3), 'TDAH': (65, 85, 4, 12, 5),
        'ACI': (35, 45, 7, 19, 1), 'DYA': (70, 90, 4, 12, 8)}
# Movimiento: (ruido m/s², amplitud de oscilación m/s², frecuencia Hz)
SENSOR = {'Típico': (0.30, 0.10, 0.8), 'TEA': (0.30, 0.90, 2.0), 'TDAH': (0.80, 0.30, 1.2),
          'ACI': (0.25, 0.10, 0.8), 'DYA': (0.35, 0.15, 1.0)}
# Intensidad de la inquietud postural
MOV = {'Típico': 1.0, 'TEA': 1.15, 'TDAH': 1.8, 'ACI': 0.9, 'DYA': 1.0}

# Postura de referencia (x, y) en coordenadas de imagen 0-1
POSE_BASE = {'nariz': (0.50, 0.20), 'oreja_izq': (0.46, 0.20), 'oreja_der': (0.54, 0.20),
             'hombro_izq': (0.40, 0.35), 'hombro_der': (0.60, 0.35),
             'codo_izq': (0.36, 0.50), 'codo_der': (0.64, 0.50),
             'muneca_izq': (0.38, 0.64), 'muneca_der': (0.62, 0.64), 'cadera_izq': (0.44, 0.70)}


def _serie_sensores(rng, perfil):
    """Serie (T, 6): a(t) = g + ruido + A·sen(2πft + φ). Es física de movimiento oscilatorio."""
    ruido, amp, freq = SENSOR[perfil]
    t = np.arange(config.N_MUESTRAS_SERIE) * config.DT
    fase = rng.uniform(0, 2 * math.pi)
    osc = amp * np.sin(2 * math.pi * freq * t + fase)
    n = config.N_MUESTRAS_SERIE
    ax = rng.normal(0, ruido, n) + 0.6 * osc
    ay = config.G + rng.normal(0, ruido, n) + osc
    az = 0.3 + rng.normal(0, ruido, n)
    gx = rng.normal(0, ruido * 0.6, n) + 0.5 * osc
    gy = rng.normal(0, ruido * 0.6, n)
    gz = rng.normal(0, ruido * 0.5, n) + 0.3 * osc
    return np.round(np.column_stack([ax, ay, az, gx, gy, gz]), 4)


def _landmarks(rng, perfil):
    """Postura base + ruido + inclinación global (rotación de ángulo φ alrededor del centro)."""
    m = MOV[perfil]
    phi = rng.normal(0, 0.03 * m)
    c, s = math.cos(phi), math.sin(phi)
    fila = {}
    for idx, nombre in config.LANDMARKS:
        x0, y0 = POSE_BASE[nombre]
        xr = 0.5 + (x0 - 0.5) * c - (y0 - 0.5) * s
        yr = 0.5 + (x0 - 0.5) * s + (y0 - 0.5) * c
        fila[f'lm_{idx}_{nombre}_x'] = round(float(xr + rng.normal(0, 0.012 * m)), 4)
        fila[f'lm_{idx}_{nombre}_y'] = round(float(yr + rng.normal(0, 0.012 * m)), 4)
        fila[f'lm_{idx}_{nombre}_z'] = round(float(rng.normal(0, 0.05 * m)), 4)
        fila[f'lm_{idx}_{nombre}_vis'] = round(float(rng.uniform(0.72, 0.99)), 3)
    return fila


def generar_dataset(n_muestras=400, semilla=42, perfil=None, prefijo='SUBJ'):
    """Devuelve (df_sesiones, df_series). Si perfil es None, se sortea con PROB_PERFIL."""
    rng = np.random.default_rng(semilla)
    filas, bloques, ids_serie = [], [], []
    for i in range(1, n_muestras + 1):
        p = perfil if perfil else str(rng.choice(config.PERFILES, p=PROB_PERFIL))
        id_ses = f'SES_{i:04d}'
        fila = {'id_sesion': id_ses, 'id_sujeto': f'{prefijo}_{i:04d}', 'perfil_sintetico': p}

        for s in range(1, 19):
            fila[f'snap_item_{s:02d}'] = int(rng.choice([0, 1, 2, 3], p=P_SNAP[p]))
        for q in range(1, 11):
            fila[f'aq10_item_{q:02d}'] = int(rng.choice([1, 2, 3, 4], p=P_AQ[p]))
        for a in range(1, 31):
            fila[f'altas_cap_item_{a:02d}'] = int(rng.choice([1, 2, 3, 4], p=P_ALTAS[p]))
        cuentas, copia, digitos, coord, errores = DSTJ[p]
        fila['dstj_tiempo_cuentas'] = round(float(np.clip(rng.normal(cuentas, 10), 15, 120)), 2)
        fila['dstj_tiempo_copia'] = round(float(np.clip(rng.normal(copia, 12), 20, 140)), 2)
        fila['dstj_digitos_inversos'] = int(np.clip(round(rng.normal(digitos, 1.2)), 2, 9))
        fila['dstj_coordinacion'] = int(np.clip(round(rng.normal(coord, 3)), 5, 25))
        fila['dstj_errores_lectura'] = int(np.clip(round(rng.normal(errores, 1.8)), 0, 12))

        fila.update(_landmarks(rng, p))
        filas.append(fila)
        bloques.append(_serie_sensores(rng, p))
        ids_serie.extend([id_ses] * config.N_MUESTRAS_SERIE)

    df_ses = pd.DataFrame(filas)
    df_ser = pd.DataFrame(np.vstack(bloques), columns=config.COLUMNAS_SERIE)
    df_ser.insert(0, 't', np.tile(np.arange(config.N_MUESTRAS_SERIE) * config.DT, n_muestras))
    df_ser.insert(0, 'id_sesion', ids_serie)
    return df_ses, df_ser


def guardar_dataset(df_ses, df_ser, carpeta, nombre='referencia'):
    df_ses.to_csv(os.path.join(carpeta, f'{nombre}_sesiones.csv'), index=False, encoding='utf-8')
    df_ser.to_csv(os.path.join(carpeta, f'{nombre}_series.csv'), index=False, encoding='utf-8')


def dataset_existe(carpeta, nombre='referencia'):
    return (os.path.isfile(os.path.join(carpeta, f'{nombre}_sesiones.csv'))
            and os.path.isfile(os.path.join(carpeta, f'{nombre}_series.csv')))


def cargar_dataset(carpeta, nombre='referencia'):
    df_ses = pd.read_csv(os.path.join(carpeta, f'{nombre}_sesiones.csv'), encoding='utf-8')
    df_ser = pd.read_csv(os.path.join(carpeta, f'{nombre}_series.csv'), encoding='utf-8')
    return df_ses, df_ser


if __name__ == '__main__':
    rutas = config.preparar_carpetas()
    ses, ser = generar_dataset()
    guardar_dataset(ses, ser, rutas['datos'])
    print(f"Sesiones: {ses.shape} · Series: {ser.shape} · guardado en {rutas['datos']}")
    print(ses['perfil_sintetico'].value_counts().to_string())

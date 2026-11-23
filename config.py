"""Configuración central de IANBA: rutas, perfiles, columnas y constantes.

Todos los módulos importan de aquí, así un cambio (por ejemplo la carpeta de Drive)
se hace en un solo lugar.
"""
import os

# ---------------------------------------------------------------- perfiles
PERFILES = ['Típico', 'TEA', 'TDAH', 'ACI', 'DYA']
MODALIDADES = ['Tamizajes', 'Sensores', 'Postura']

# Indicador de tamizaje que mejor representa a cada perfil (para el grado UCA)
INDICADOR_CLAVE = {'TEA': 'AQ-10', 'TDAH': 'SNAP-IV',
                   'ACI': 'Altas capacidades', 'DYA': 'DSTJ errores de lectura'}
NOMBRES_INDICADORES = ['SNAP-IV', 'AQ-10', 'Altas capacidades', 'DSTJ errores de lectura']

# ---------------------------------------------------------------- columnas
COLUMNAS_TAMIZAJE = (
    [f'snap_item_{i:02d}' for i in range(1, 19)]
    + [f'aq10_item_{i:02d}' for i in range(1, 11)]
    + [f'altas_cap_item_{i:02d}' for i in range(1, 31)]
    + ['dstj_tiempo_cuentas', 'dstj_tiempo_copia', 'dstj_digitos_inversos',
       'dstj_coordinacion', 'dstj_errores_lectura']
)                                                   # 63 variables

LANDMARKS = [(0, 'nariz'), (7, 'oreja_izq'), (8, 'oreja_der'), (11, 'hombro_izq'),
             (12, 'hombro_der'), (13, 'codo_izq'), (14, 'codo_der'),
             (15, 'muneca_izq'), (16, 'muneca_der'), (23, 'cadera_izq')]
COLUMNAS_LANDMARKS = [f'lm_{i}_{n}_{c}' for i, n in LANDMARKS for c in ('x', 'y', 'z', 'vis')]  # 40

COLUMNAS_SERIE = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']   # acelerómetro (m/s²) y giroscopio (rad/s)
N_MUESTRAS_SERIE = 50                                    # muestras por sesión
DT = 0.1                                                 # s entre muestras (10 Hz)
G = 9.81                                                 # m/s²

# ---------------------------------------------------------------- datos y modelo
SEMILLA = 42
N_REFERENCIA = 1000      # sesiones sintéticas de referencia (70 % entrenamiento, 20 % validación, 10 % prueba)
PROPORCIONES = (0.70, 0.20, 0.10)
N_VENTANAS = 5                                   # ventanas de la serie de sensores (1 token por ventana)
TAM_VENTANA = N_MUESTRAS_SERIE // N_VENTANAS     # 10 muestras = 1 s
D_LATENTE = 16                                   # tamaño de cada ficha (token)

# ---------------------------------------------------------------- carpetas
def carpeta_base():
    """Prioridad: variable IANBA_CARPETA, luego Drive montado en Colab, luego carpeta local."""
    ruta = os.environ.get('IANBA_CARPETA')
    if ruta:
        return ruta
    for raiz in ('/content/drive/My Drive', '/content/drive/MyDrive'):   # Drive montado en Colab
        if os.path.isdir(raiz):
            return os.path.join(raiz, 'IA', 'IANBA')
    return os.path.join(os.getcwd(), 'ianba_datos')


def preparar_carpetas(base=None):
    base = base or carpeta_base()
    rutas = {'base': base, 'datos': os.path.join(base, 'datos'),
             'borrador': os.path.join(base, 'borrador'),      # gráficas de la corrida en curso
             'corridas': os.path.join(base, 'corridas')}      # una subcarpeta por corrida guardada
    for ruta in rutas.values():
        os.makedirs(ruta, exist_ok=True)
    return rutas

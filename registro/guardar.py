"""Guardado de corridas.

Cada corrida que nos gusta se guarda en su propia carpeta dentro de  <carpeta base>/corridas/:

    <nombre>_s<semilla>_<fecha-hora>/
        encoder.npz        pesos del encoder (fichas + atención + clasificador)
        escalador.npz      μ y σ de las columnas y del bloque latente (de entrenamiento)
        cabezas.joblib     las 5 cabezas ajustadas y los meta-modelos del apilado
        tabla_salidas.csv  métricas de las 57 salidas
        config.json        semilla, fichas, hiperparámetros, parámetros, umbrales de grados
        graficas/          todas las gráficas de ESTA corrida

y se agrega una línea a  corridas/registro_corridas.csv  (la bitácora de todas las corridas).
Los .joblib son pickles: carga solo archivos que hayas generado tú.
"""
import os
import re
import csv
import json
import shutil
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import config
from modelo.arquitectura import EncoderMultitoken

CAMPOS_REGISTRO = ['fecha', 'nombre', 'semilla', 'mejor_salida', 'err_val', 'err_test', 'parametros', 'carpeta']


def slug(texto):
    return re.sub(r'[^a-zA-Z0-9]+', '_', texto).strip('_').lower() or 'corrida'


def pedir_nombre(sugerido='corrida'):
    """Pregunta el nombre de la carpeta de la corrida (Enter = el sugerido)."""
    try:
        texto = input(f"Nombre de la corrida [{sugerido}]: ").strip()
    except EOFError:
        texto = ''
    return texto or sugerido


def crear_carpeta_corrida(rutas, nombre, semilla):
    base = os.path.join(rutas['corridas'], f"{slug(nombre)}_s{semilla}_{datetime.now():%Y%m%d-%H%M}")
    carpeta, k = base, 2
    while os.path.exists(carpeta):
        carpeta = f'{base}_{k}'
        k += 1
    os.makedirs(carpeta)
    return carpeta


def guardar_corrida(rutas, nombre, sistema, hist=None, extra=None):
    """Guarda modelo, cabezas, métricas y gráficas juntos. Devuelve la carpeta creada."""
    carpeta = crear_carpeta_corrida(rutas, nombre, sistema['semilla'])
    sistema['red'].guardar(os.path.join(carpeta, 'encoder.npz'))
    np.savez(os.path.join(carpeta, 'escalador.npz'), mu=sistema['mu'], sd=sistema['sd'],
             zmu=sistema['zmu'], zsd=sistema['zsd'])
    joblib.dump({'heads': sistema['heads'], 'meta': sistema['meta']}, os.path.join(carpeta, 'cabezas.joblib'))
    sistema['tabla'].to_csv(os.path.join(carpeta, 'tabla_salidas.csv'), index=False, encoding='utf-8')

    cfg = {'nombre': nombre, 'fecha': datetime.now().isoformat(timespec='seconds'), 'semilla': sistema['semilla'],
           'perfiles': config.PERFILES, 'proporciones': list(config.PROPORCIONES),
           'd_latente': sistema['red'].d, 'n_fichas': sistema['red'].N, 'fichas': sistema['red'].tokens,
           'parametros_encoder': sistema['red'].n_parametros(), 'umbrales_grados': sistema['umbrales'],
           'mejor_epoca': (hist or {}).get('mejor_epoca'), **(extra or {})}
    with open(os.path.join(carpeta, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)

    if os.path.isdir(rutas['borrador']):
        shutil.copytree(rutas['borrador'], os.path.join(carpeta, 'graficas'))

    mejor = sistema['tabla'].iloc[0]
    registro = os.path.join(rutas['corridas'], 'registro_corridas.csv')
    nuevo = not os.path.isfile(registro)
    with open(registro, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_REGISTRO)
        if nuevo:
            w.writeheader()
        w.writerow({'fecha': cfg['fecha'], 'nombre': nombre, 'semilla': sistema['semilla'],
                    'mejor_salida': mejor['salida'], 'err_val': round(float(mejor['err_val']), 4),
                    'err_test': round(float(mejor['err_test']), 4), 'parametros': cfg['parametros_encoder'],
                    'carpeta': os.path.basename(carpeta)})
    return carpeta


def listar_corridas(rutas):
    ruta = os.path.join(rutas['corridas'], 'registro_corridas.csv')
    return pd.read_csv(ruta) if os.path.isfile(ruta) else pd.DataFrame(columns=CAMPOS_REGISTRO)


def cargar_corrida(carpeta):
    """Reconstruye el sistema guardado, listo para evaluar casos nuevos."""
    esc = np.load(os.path.join(carpeta, 'escalador.npz'))
    cab = joblib.load(os.path.join(carpeta, 'cabezas.joblib'))
    with open(os.path.join(carpeta, 'config.json'), encoding='utf-8') as f:
        cfg = json.load(f)
    return {'red': EncoderMultitoken.cargar(os.path.join(carpeta, 'encoder.npz')),
            'mu': esc['mu'], 'sd': esc['sd'], 'zmu': esc['zmu'], 'zsd': esc['zsd'],
            'heads': cab['heads'], 'meta': cab['meta'],
            'tabla': pd.read_csv(os.path.join(carpeta, 'tabla_salidas.csv')),
            'umbrales': cfg['umbrales_grados'], 'semilla': cfg['semilla'], 'tokens': cfg['fichas']}

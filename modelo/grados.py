"""Índice global y grados I, II y III por percentil.

Los grados son una POSICIÓN RELATIVA frente a la población sintética de referencia, no una
severidad clínica: con cortes en los percentiles 50, 75 y 92, la mitad de cualquier grupo
cae en "Grado I" y cerca del 8 % en "Grado III" por construcción. Los umbrales se calculan
solo con las filas de entrenamiento y deben validarse con especialistas antes de usarse.
"""
import numpy as np
import config

PERCENTILES = (50, 75, 92)
ETIQUETAS = {'TEA': 'TEA', 'TDAH': 'TDAH', 'ACI': 'Altas capacidades', 'DYA': 'Dificultades de aprendizaje'}


def puntajes(df):
    """Puntaje bruto por condición para cada fila de df."""
    suma = lambda pref: df[[c for c in df.columns if c.startswith(pref)]].sum(axis=1).values
    return {'TEA': suma('aq10_'), 'TDAH': suma('snap_'), 'ACI': suma('altas_cap_'),
            'DYA': df['dstj_tiempo_copia'].values + 5 * df['dstj_errores_lectura'].values}


def calcular_umbrales(df_entrenamiento):
    return {c: [float(np.percentile(v, p)) for p in PERCENTILES] for c, v in puntajes(df_entrenamiento).items()}


def grado(valor, cortes):
    if valor >= cortes[2]:
        return 'Grado III'
    if valor >= cortes[1]:
        return 'Grado II'
    if valor >= cortes[0]:
        return 'Grado I'
    return 'Sin indicadores'


def evaluar_grados(df_caso, umbrales, probs_red):
    """Índice global = (1 − P(Típico))·100 y grado relativo de cada condición, para la primera fila."""
    p = puntajes(df_caso)
    return {'indice_neurodivergencia_pct': float((1.0 - probs_red[config.PERFILES.index('Típico')]) * 100),
            'grados': {c: {'puntaje': float(p[c][0]), 'grado': grado(float(p[c][0]), umbrales[c])}
                       for c in umbrales}}

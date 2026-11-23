"""Preparación de datos: fichas (tokens), partición 70/20/10 y escalado por columna.

Orden correcto:  1) separar filas  →  2) calcular μ y σ de cada columna SOLO con entrenamiento
                 3) aplicar z = (x − μ)/σ a entrenamiento, validación y prueba.
"""
import numpy as np
import config
from modelo.arquitectura import (caracteristicas_geometricas, caracteristicas_ventana,
                                 NOMBRES_VENTANA, NOMBRES_GEOMETRICAS)


def construir_matriz(df_ses, df_ser):
    """Devuelve X (n, F) sin escalar, la lista de fichas y los nombres de columna."""
    bloques, tokens, nombres = [], [], []
    pos = 0

    def agregar(nombre, grupo, M, cols):
        nonlocal pos
        bloques.append(M)
        tokens.append({'nombre': nombre, 'grupo': grupo, 'inicio': pos, 'fin': pos + M.shape[1]})
        nombres.extend(cols)
        pos += M.shape[1]

    # 1) Tamizajes: una ficha por instrumento
    for nombre, pref in [('SNAP-IV', 'snap_'), ('AQ-10', 'aq10_'), ('Altas cap.', 'altas_cap_'), ('DSTJ', 'dstj_')]:
        cols = [c for c in config.COLUMNAS_TAMIZAJE if c.startswith(pref)]
        agregar(nombre, 'Tamizajes', df_ses[cols].values.astype(float), cols)

    # 2) Sensores: una ficha por ventana de la serie temporal
    series = {i: g[config.COLUMNAS_SERIE].values for i, g in df_ser.groupby('id_sesion', sort=False)}
    for w in range(config.N_VENTANAS):
        M = np.array([caracteristicas_ventana(series[i], w) for i in df_ses['id_sesion']])
        agregar(f'Ventana {w + 1}', 'Sensores', M, [f'v{w + 1}_{n}' for n in NOMBRES_VENTANA])

    # 3) Postura: una ficha por landmark + una de geometría corporal
    for idx, nom in config.LANDMARKS:
        cols = [f'lm_{idx}_{nom}_{c}' for c in ('x', 'y', 'z', 'vis')]
        agregar(nom, 'Postura', df_ses[cols].values.astype(float), cols)
    geo = np.array([caracteristicas_geometricas(f) for f in df_ses.to_dict('records')])
    agregar('Geometría', 'Postura', geo, NOMBRES_GEOMETRICAS)

    return np.hstack(bloques), tokens, nombres


def dividir_estratificado(y, proporciones=config.PROPORCIONES, semilla=config.SEMILLA):
    """Separa FILAS completas, manteniendo la proporción de cada perfil en los tres grupos."""
    rng = np.random.default_rng(semilla)
    tr, va, te = [], [], []
    for clase in np.unique(y):
        idx = np.where(y == clase)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(proporciones[0] * n))
        n_va = int(round(proporciones[1] * n))
        tr.extend(idx[:n_tr]); va.extend(idx[n_tr:n_tr + n_va]); te.extend(idx[n_tr + n_va:])
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


class Conjunto:
    """Contenedor simple con todo lo necesario para entrenar y evaluar."""


def preparar_conjunto(df_ses, df_ser, semilla=config.SEMILLA):
    X_raw, tokens, nombres = construir_matriz(df_ses, df_ser)
    y = np.array([config.PERFILES.index(p) for p in df_ses['perfil_sintetico']])
    idx_tr, idx_va, idx_te = dividir_estratificado(y, config.PROPORCIONES, semilla)

    mu = X_raw[idx_tr].mean(axis=0)                       # solo entrenamiento
    sd = X_raw[idx_tr].std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)

    c = Conjunto()
    c.df_ses, c.X_raw, c.X, c.y = df_ses, X_raw, (X_raw - mu) / sd, y
    c.tokens, c.nombres, c.mu, c.sd = tokens, nombres, mu, sd
    c.idx_tr, c.idx_va, c.idx_te = idx_tr, idx_va, idx_te
    c.semilla = semilla
    return c


def transformar_casos(df_ses, df_ser, mu, sd):
    """Escala casos nuevos con los μ y σ guardados del entrenamiento."""
    X_raw, _, _ = construir_matriz(df_ses, df_ser)
    return (X_raw - mu) / sd

"""Salidas compuestas: combinaciones de las 5 cabezas base.

Con 5 cabezas hay 2⁵ − 5 − 1 = 26 combinaciones de 2 a 5 miembros. Se arman DOS bloques:

  Voto suave   p = (1/m)·Σ p_i               promedio de las probabilidades de los m miembros
  Apilado      meta-regresión logística entrenada con las probabilidades FUERA DE MUESTRA
               (validación cruzada de 5 pliegues sobre entrenamiento) de los m miembros

Total: 5 base + 26 voto + 26 apilado (+ la cabeza softmax de la red, que se agrega aparte).
Todo se ajusta con entrenamiento; validación sirve para elegir y prueba para reportar.
"""
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import config
from modelo.cabezas import NOMBRES_CABEZAS, ABREV, construir_cabezas


def todas_las_combinaciones(nombres=NOMBRES_CABEZAS):
    out = []
    for k in range(2, len(nombres) + 1):
        out.extend(combinations(nombres, k))
    return out


def etiqueta_combo(combo):
    return '+'.join(ABREV[n] for n in combo)


class Salidas:
    """Guarda, para cada salida, sus predicciones en validación y prueba y sus métricas."""

    def __init__(self, y_va, y_te):
        self.y_va, self.y_te = y_va, y_te
        self.pred_va, self.pred_te, self.filas = {}, {}, []

    def agregar(self, nombre, bloque, miembros, proba_va, proba_te):
        pv, pt = proba_va.argmax(1), proba_te.argmax(1)
        self.pred_va[nombre], self.pred_te[nombre] = pv, pt
        self.filas.append({
            'salida': nombre, 'bloque': bloque, 'miembros': len(miembros),
            'err_val': float(np.mean(pv != self.y_va)), 'err_test': float(np.mean(pt != self.y_te)),
            'f1_val': float(f1_score(self.y_va, pv, average='macro', zero_division=0)),
            'f1_test': float(f1_score(self.y_te, pt, average='macro', zero_division=0))})

    def tabla(self):
        # desempate SOLO con validación (F1) y, si empatan, la salida más simple: la prueba nunca decide el orden
        return (pd.DataFrame(self.filas)
                .sort_values(['err_val', 'f1_val', 'miembros'], ascending=[True, False, True], kind='stable')
                .reset_index(drop=True))


def ajustar_cabezas(Ztr, ytr, semilla=config.SEMILLA):
    cabezas = construir_cabezas(semilla, probabilidad=True)
    for clf in cabezas.values():
        clf.fit(Ztr, ytr)
    return cabezas


def probas_oof(Ztr, ytr, semilla=config.SEMILLA, k=5):
    """Probabilidades fuera de muestra de cada cabeza sobre entrenamiento (para el apilado)."""
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
    return {n: cross_val_predict(clf, Ztr, ytr, cv=cv, method='predict_proba')
            for n, clf in construir_cabezas(semilla, probabilidad=True).items()}


def evaluar_salidas(Zva, Zte, ytr, yva, yte, cabezas, oof, red_proba_va=None, red_proba_te=None):
    """Arma la tabla de 5 base + 26 voto + 26 apilado (+ la red). Devuelve (Salidas, metas)."""
    sal = Salidas(yva, yte)
    Pva = {n: c.predict_proba(Zva) for n, c in cabezas.items()}
    Pte = {n: c.predict_proba(Zte) for n, c in cabezas.items()}
    if red_proba_va is not None:
        sal.agregar('Red (cabeza softmax)', 'Red', ('Red',), red_proba_va, red_proba_te)
    for n in NOMBRES_CABEZAS:
        sal.agregar(n, 'Base', (n,), Pva[n], Pte[n])
    metas = {}
    for combo in todas_las_combinaciones():
        et = etiqueta_combo(combo)
        sal.agregar(f'Voto: {et}', 'Voto suave', combo,
                    np.mean([Pva[n] for n in combo], axis=0), np.mean([Pte[n] for n in combo], axis=0))
        meta = LogisticRegression(max_iter=3000).fit(np.hstack([oof[n] for n in combo]), ytr)
        metas[combo] = meta
        sal.agregar(f'Apilado: {et}', 'Apilado', combo,
                    meta.predict_proba(np.hstack([Pva[n] for n in combo])),
                    meta.predict_proba(np.hstack([Pte[n] for n in combo])))
    return sal, metas


def mapa_combos():
    """Nombre de cada salida compuesta → tupla de cabezas que la forman."""
    mapa = {}
    for combo in todas_las_combinaciones():
        mapa[f'Voto: {etiqueta_combo(combo)}'] = combo
        mapa[f'Apilado: {etiqueta_combo(combo)}'] = combo
    return mapa

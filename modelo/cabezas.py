"""Cabezas de salida sobre el bloque latente y sus curvas de comparación.

    datos → 20 fichas → atención → BLOQUE LATENTE (320 números) ─┬→ SVM (RBF)
                                                                  ├→ Regresión logística
                                                                  ├→ Random Forest
                                                                  ├→ k-NN
                                                                  ├→ MLP
                                                                  └→ cabeza softmax de la propia red

Todas las cabezas ven el MISMO bloque latente, así que la comparación es justa.
Curvas (como en el ejemplo de la materia):
  - error vs tamaño del entrenamiento: en cada tamaño se REENTRENA el encoder y las cabezas;
  - error vs complejidad: un hiperparámetro por cabeza (gamma, C, max_depth, k, hidden_units).
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import config
from modelo.entrenar import entrenar_encoder

NOMBRES_CABEZAS = ['SVM (RBF)', 'Regresión logística', 'Random Forest', 'k-NN', 'MLP']
ABREV = {'SVM (RBF)': 'SVM', 'Regresión logística': 'LR', 'Random Forest': 'RF', 'k-NN': 'kNN', 'MLP': 'MLP'}
NOMBRE_RED = 'Red (cabeza softmax)'


def construir_cabezas(semilla=config.SEMILLA, probabilidad=True):
    return {
        'SVM (RBF)': SVC(kernel='rbf', C=1.0, gamma='scale', probability=probabilidad, random_state=semilla),
        'Regresión logística': LogisticRegression(max_iter=3000, C=1.0),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=semilla, n_jobs=1),
        'k-NN': KNeighborsClassifier(n_neighbors=7),
        'MLP': MLPClassifier(hidden_layer_sizes=(32,), max_iter=600, random_state=semilla),
    }


def estandarizar_latente(Z_tr, *otros):
    """z = (Z − μ)/σ con μ y σ de entrenamiento. Devuelve (Z_tr', otros'..., mu, sd)."""
    mu, sd = Z_tr.mean(axis=0), Z_tr.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return ((Z_tr - mu) / sd, *[(Z - mu) / sd for Z in otros], mu, sd)


def error(y, pred):
    return float(np.mean(np.asarray(y) != np.asarray(pred)))


def subconjunto_estratificado(y, idx, fraccion, rng):
    if fraccion >= 1.0:
        return idx
    elegidos = []
    for c in np.unique(y[idx]):
        ii = idx[y[idx] == c]
        k = min(len(ii), max(3, int(round(fraccion * len(ii)))))
        elegidos.extend(rng.choice(ii, size=k, replace=False))
    return np.array(sorted(elegidos))


# ================================================================ error vs tamaño del entrenamiento
def curvas_error_vs_tamano(datos, fracciones=(0.1, 0.2, 0.35, 0.5, 0.75, 1.0), semilla=7,
                           epocas=250, verbose=True):
    """Devuelve {nombre: {sizes, train, val, test}} (error = 1 − exactitud)."""
    rng = np.random.default_rng(semilla)
    nombres = NOMBRES_CABEZAS + [NOMBRE_RED]
    res = {n: {'sizes': [], 'train': [], 'val': [], 'test': []} for n in nombres}
    y = datos.y
    for f in fracciones:
        idx = subconjunto_estratificado(y, datos.idx_tr, f, rng)
        red, _ = entrenar_encoder(datos.tokens, datos.X, y, idx, datos.idx_va, epocas=epocas, semilla=semilla)
        Z = {k: red.latente(datos.X[i]) for k, i in (('tr', idx), ('va', datos.idx_va), ('te', datos.idx_te))}
        Ztr, Zva, Zte, _, _ = estandarizar_latente(Z['tr'], Z['va'], Z['te'])
        etiquetas = {'tr': y[idx], 'va': y[datos.idx_va], 'te': y[datos.idx_te]}
        for nombre, clf in construir_cabezas(semilla, probabilidad=False).items():
            clf.fit(Ztr, etiquetas['tr'])
            for clave, M in (('train', Ztr), ('val', Zva), ('test', Zte)):
                k = {'train': 'tr', 'val': 'va', 'test': 'te'}[clave]
                res[nombre][clave].append(error(etiquetas[k], clf.predict(M)))
            res[nombre]['sizes'].append(len(idx))
        for clave, k, i in (('train', 'tr', idx), ('val', 'va', datos.idx_va), ('test', 'te', datos.idx_te)):
            res[NOMBRE_RED][clave].append(error(y[i], red.proba(datos.X[i]).argmax(1)))
        res[NOMBRE_RED]['sizes'].append(len(idx))
        if verbose:
            print(f"  tamaño {len(idx):4d} listo (error val de la red: {res[NOMBRE_RED]['val'][-1]:.3f})")
    return res


# ================================================================ error vs complejidad
def _cabeza_con_parametro(nombre, valor, semilla):
    if nombre == 'SVM (RBF)':
        return 'gamma', SVC(kernel='rbf', C=1.0, gamma=valor, random_state=semilla)
    if nombre == 'Regresión logística':
        return 'C', LogisticRegression(max_iter=3000, C=valor)
    if nombre == 'Random Forest':
        return 'max_depth', RandomForestClassifier(n_estimators=100, max_depth=int(valor), random_state=semilla)
    if nombre == 'k-NN':
        return 'k', KNeighborsClassifier(n_neighbors=int(valor))
    return 'hidden_units', MLPClassifier(hidden_layer_sizes=(int(valor),), max_iter=500, random_state=semilla)


REJILLAS = {'SVM (RBF)': np.logspace(-5, -1, 8), 'Regresión logística': np.logspace(-4, 2, 8),
            'Random Forest': [1, 2, 3, 4, 6, 8, 12, 16], 'k-NN': [1, 3, 5, 9, 15, 25, 41, 61],
            'MLP': [2, 4, 8, 16, 32, 64, 128, 256]}


def curvas_complejidad(Ztr, ytr, Zva, yva, Zte, yte, semilla=config.SEMILLA, verbose=True):
    """Devuelve {nombre: {param, values, train, val, test}} y muestra el mejor valor según VALIDACIÓN."""
    res = {}
    for nombre in NOMBRES_CABEZAS:
        tr, va, te, valores = [], [], [], list(REJILLAS[nombre])
        for v in valores:
            pname, clf = _cabeza_con_parametro(nombre, v, semilla)
            clf.fit(Ztr, ytr)
            tr.append(error(ytr, clf.predict(Ztr)))
            va.append(error(yva, clf.predict(Zva)))
            te.append(error(yte, clf.predict(Zte)))
        res[nombre] = {'param': pname, 'values': valores, 'train': tr, 'val': va, 'test': te}
        mejor = int(np.argmin(va))
        if verbose:
            print(f"  {nombre:22s} -> mejor {pname} = {valores[mejor]:<10g} (error val = {va[mejor]:.3f})")
    return res

"""Entrenamiento del encoder multitoken.

Optimización: descenso de gradiente con momento
        v ← β·v − η·∇L        θ ← θ + v
Parada temprana: se vigila la pérdida de VALIDACIÓN (filas que nunca modifican los pesos) y se
conserva el θ de la época donde L_val fue mínima. La prueba no se toca durante el entrenamiento.
"""
import numpy as np
import config
from modelo.arquitectura import EncoderMultitoken


def exactitud(red, X, y):
    return float((red.proba(X).argmax(axis=1) == y).mean())


def entrenar_encoder(tokens, X, y, idx_tr, idx_va, epocas=300, lr=0.05, beta=0.9, paciencia=40,
                     semilla=7, d=config.D_LATENTE, verbose=False):
    """Devuelve (red, historial). La red queda con los pesos de la mejor época de validación."""
    red = EncoderMultitoken(tokens, d=d, n_clases=len(config.PERFILES), semilla=semilla)
    vel = {k: np.zeros_like(v) for k, v in red.p.items()}
    Xtr, ytr, Xva, yva = X[idx_tr], y[idx_tr], X[idx_va], y[idx_va]

    hist = {'loss_tr': [], 'loss_va': [], 'acc_tr': [], 'acc_va': []}
    mejor, mejor_p, mejor_ep, sin_mejora = np.inf, red.copiar_parametros(), 0, 0
    for ep in range(1, epocas + 1):
        P, cache = red.adelante(Xtr)
        grad = red.atras(cache, ytr)
        for k in red.p:
            vel[k] = beta * vel[k] - lr * grad[k]
            red.p[k] = red.p[k] + vel[k]

        Ptr = red.proba(Xtr)
        Pva = red.proba(Xva)
        l_tr, l_va = red.entropia(Ptr, ytr), red.entropia(Pva, yva)
        hist['loss_tr'].append(l_tr); hist['loss_va'].append(l_va)
        hist['acc_tr'].append(float((Ptr.argmax(1) == ytr).mean()))
        hist['acc_va'].append(float((Pva.argmax(1) == yva).mean()))

        if l_va < mejor - 1e-5:
            mejor, mejor_p, mejor_ep, sin_mejora = l_va, red.copiar_parametros(), ep, 0
        else:
            sin_mejora += 1
        if verbose and (ep == 1 or ep % 25 == 0):
            print(f"  época {ep:3d} | L_train {l_tr:.4f} | L_val {l_va:.4f} | exactitud val {hist['acc_va'][-1]*100:.1f}%")
        if sin_mejora >= paciencia:
            break
    red.p = mejor_p
    hist['mejor_epoca'] = mejor_ep
    hist['epocas_corridas'] = len(hist['loss_tr'])
    return red, hist


def verificar_gradiente(red, X, y, n_pruebas=4, h=1e-5, semilla=0):
    """Compara ∂L/∂θ analítico (retropropagación) con la diferencia central [L(θ+h) − L(θ−h)] / 2h."""
    rng = np.random.default_rng(semilla)
    _, cache = red.adelante(X)
    g = red.atras(cache, y)
    peor = 0.0
    for nombre in red.p:
        for _ in range(n_pruebas):
            idx = tuple(int(rng.integers(0, s)) for s in red.p[nombre].shape)
            original = red.p[nombre][idx]
            red.p[nombre][idx] = original + h
            l_mas = red.perdida(red.proba(X), y)
            red.p[nombre][idx] = original - h
            l_menos = red.perdida(red.proba(X), y)
            red.p[nombre][idx] = original
            numerico = (l_mas - l_menos) / (2 * h)
            peor = max(peor, abs(numerico - g[nombre][idx]) / max(1e-8, abs(numerico) + abs(g[nombre][idx])))
    return peor

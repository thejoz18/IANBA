"""Arquitectura de IANBA: encoder multitoken con atención (numpy).

Cada fuente de datos se convierte en fichas (tokens) con significado propio:
    Tamizajes  4 fichas  SNAP-IV, AQ-10, Altas capacidades, DSTJ
    Sensores   5 fichas  una por ventana de 1 s de la serie de acelerómetro/giroscopio
    Postura   11 fichas  10 landmarks (x, y, z, visibilidad) + 1 ficha de geometría corporal
Total: 20 fichas de 16 números. La atención decide cuánto escucha cada ficha a las demás.

GEOMETRÍA  ángulos entre vectores, distancias y asimetrías de la postura; producto punto Q·Kᵀ.
FÍSICA I   |a| = √(ax²+ay²+az²), velocidad angular |ω|, energía ½·I·ω² (I = 1), jerk = d|a|/dt.
CÁLCULO    gradiente ∇L, derivadas de ReLU y softmax, regla de la cadena escrita a mano
           (sin integrales: la derivada de una serie se aproxima con diferencias finitas).
"""
import json
import math
import numpy as np
import config

NOMBRES_VENTANA = ['acel_media', 'acel_desv', 'jerk_medio', 'omega_medio', 'omega_max', 'energia_rot']
NOMBRES_GEOMETRICAS = ['dist_hombros', 'asim_hombros', 'angulo_codo_izq', 'angulo_codo_der',
                       'incl_cabeza_deg', 'incl_hombros_deg', 'prop_nariz', 'asim_brazos']
INDICE_LANDMARK = {nombre: idx for idx, nombre in config.LANDMARKS}


# ================================================================ GEOMETRÍA
def angulo_entre(u, v):
    """θ = arccos( u·v / (‖u‖‖v‖) ), en grados."""
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _punto(fila, nombre):
    idx = INDICE_LANDMARK[nombre]
    return np.array([fila[f'lm_{idx}_{nombre}_x'], fila[f'lm_{idx}_{nombre}_y']])


def caracteristicas_geometricas(fila):
    """8 medidas de postura a partir de los landmarks (distancias, ángulos y asimetrías)."""
    hi, hd = _punto(fila, 'hombro_izq'), _punto(fila, 'hombro_der')
    ci, cd = _punto(fila, 'codo_izq'), _punto(fila, 'codo_der')
    mi, md = _punto(fila, 'muneca_izq'), _punto(fila, 'muneca_der')
    oi, od = _punto(fila, 'oreja_izq'), _punto(fila, 'oreja_der')
    nariz = _punto(fila, 'nariz')
    dist_h = float(np.linalg.norm(hi - hd))
    medio = (hi + hd) / 2
    return np.array([
        dist_h,
        abs(hi[1] - hd[1]),
        angulo_entre(hi - ci, mi - ci),
        angulo_entre(hd - cd, md - cd),
        math.degrees(math.atan2(od[1] - oi[1], od[0] - oi[0])),
        math.degrees(math.atan2(hd[1] - hi[1], hd[0] - hi[0])),
        float(np.linalg.norm(nariz - medio)) / dist_h,
        abs(float(np.linalg.norm(hi - mi)) - float(np.linalg.norm(hd - md))),
    ])


# ================================================================ FÍSICA
def caracteristicas_ventana(serie, ventana):
    """6 magnitudes físicas de una ventana de la serie (T, 6) = [ax, ay, az, gx, gy, gz]."""
    a0 = ventana * config.TAM_VENTANA
    seg = serie[a0:a0 + config.TAM_VENTANA]
    acel, giro = seg[:, :3], seg[:, 3:]
    mag_a = np.sqrt((acel ** 2).sum(axis=1))             # |a|
    mag_w = np.sqrt((giro ** 2).sum(axis=1))             # |ω|
    jerk = np.abs(np.diff(mag_a)) / config.DT            # d|a|/dt por diferencias finitas
    return np.array([mag_a.mean() - config.G, mag_a.std(), jerk.mean(),
                     mag_w.mean(), mag_w.max(), 0.5 * float((mag_w ** 2).mean())])


def calcular_indicadores(df_ses):
    """Sumas de cada escala por sesión. Devuelve dict nombre → arreglo."""
    suma = lambda pref: df_ses[[c for c in df_ses.columns if c.startswith(pref)]].sum(axis=1).values
    return {'SNAP-IV': suma('snap_'), 'AQ-10': suma('aq10_'), 'Altas capacidades': suma('altas_cap_'),
            'DSTJ errores de lectura': df_ses['dstj_errores_lectura'].values.astype(float)}


# ================================================================ CÁLCULO: funciones y derivadas
def relu(u):
    """ReLU(u) = máx(0, u);  d/du = 1 si u > 0, 0 si no."""
    return np.maximum(0.0, u)


def softmax(z):
    """softmax(z)_i = e^{z_i} / Σ_j e^{z_j}  (se resta el máximo por estabilidad numérica)."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class EncoderMultitoken:
    """Fichas → atención escalada entre las N fichas → clasificador softmax.

    t_i = ReLU(x_i·W_i + b_i)                  (una proyección propia por ficha, d = 16)
    Q = T·Wq, K = T·Wk, V = T·Wv               (T = N fichas apiladas)
    A = softmax(Q·Kᵀ / √d),  C = A·V           (matriz de atención N×N)
    z = vec(C)                                 (bloque latente de N·d números)
    P = softmax(z·Wc + bc)                     (probabilidad por perfil)
    L = −(1/B)·Σ log P[y] + (λ/2)·Σ‖W‖²       (entropía cruzada + regularización L2)
    """

    def __init__(self, tokens, d=config.D_LATENTE, n_clases=5, semilla=7, l2=1e-3):
        rng = np.random.default_rng(semilla)
        self.tokens, self.d, self.l2, self.n_clases = tokens, d, l2, n_clases
        self.N = len(tokens)
        self.p = {}
        for i, t in enumerate(tokens):
            n_in = t['fin'] - t['inicio']
            self.p[f'W{i}'] = rng.normal(0, math.sqrt(2.0 / n_in), (n_in, d))
            self.p[f'b{i}'] = np.zeros(d)
        for nombre in ('Wq', 'Wk', 'Wv'):
            self.p[nombre] = rng.normal(0, 1.0 / math.sqrt(d), (d, d))
        self.p['Wc'] = rng.normal(0, 1.0 / math.sqrt(self.N * d), (self.N * d, n_clases))
        self.p['bc'] = np.zeros(n_clases)

    def n_parametros(self):
        return int(sum(v.size for v in self.p.values()))

    # ---------------------------------------------------------- hacia adelante
    def adelante(self, X):
        p, d, N = self.p, self.d, self.N
        B = X.shape[0]
        U = [X[:, t['inicio']:t['fin']] @ p[f'W{i}'] + p[f'b{i}'] for i, t in enumerate(self.tokens)]
        T = np.stack([relu(u) for u in U], axis=1)                     # (B, N, d)
        Q, K, V = T @ p['Wq'], T @ p['Wk'], T @ p['Wv']
        S = (Q @ K.transpose(0, 2, 1)) / math.sqrt(d)                  # (B, N, N)
        A = softmax(S)
        C = A @ V
        F = C.reshape(B, N * d)                                        # bloque latente
        P = softmax(F @ p['Wc'] + p['bc'])
        return P, {'X': X, 'U': U, 'T': T, 'Q': Q, 'K': K, 'V': V, 'A': A, 'F': F, 'P': P}

    def entropia(self, P, y):
        return float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))

    def perdida(self, P, y):
        reg = 0.5 * self.l2 * sum(float((w ** 2).sum()) for k, w in self.p.items() if k.startswith('W'))
        return self.entropia(P, y) + float(reg)

    # ---------------------------------------------------------- hacia atrás (regla de la cadena)
    def atras(self, cache, y):
        """Gradiente ∂L/∂θ de cada parámetro, de la salida hacia la entrada."""
        p, d, N = self.p, self.d, self.N
        B = len(y)
        g = {}
        P, A, Q, K, V, T = (cache[k] for k in ('P', 'A', 'Q', 'K', 'V', 'T'))
        Y = np.zeros_like(P)
        Y[np.arange(B), y] = 1.0

        dZ = (P - Y) / B                                    # ∂L/∂z para softmax + entropía cruzada
        g['Wc'] = cache['F'].T @ dZ
        g['bc'] = dZ.sum(axis=0)
        dC = (dZ @ p['Wc'].T).reshape(B, N, d)

        dA = dC @ V.transpose(0, 2, 1)                      # C = A·V
        dV = A.transpose(0, 2, 1) @ dC
        dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))   # derivada de softmax por filas
        dQ = (dS @ K) / math.sqrt(d)                        # S = Q·Kᵀ/√d
        dK = (dS.transpose(0, 2, 1) @ Q) / math.sqrt(d)

        g['Wq'] = np.einsum('bij,bik->jk', T, dQ)           # Q = T·Wq
        g['Wk'] = np.einsum('bij,bik->jk', T, dK)
        g['Wv'] = np.einsum('bij,bik->jk', T, dV)
        dT = dQ @ p['Wq'].T + dK @ p['Wk'].T + dV @ p['Wv'].T

        X = cache['X']
        for i, t in enumerate(self.tokens):
            dU = dT[:, i, :] * (cache['U'][i] > 0)          # derivada de ReLU
            g[f'W{i}'] = X[:, t['inicio']:t['fin']].T @ dU
            g[f'b{i}'] = dU.sum(axis=0)

        for k in g:                                          # derivada de (λ/2)‖W‖² es λW
            if k.startswith('W'):
                g[k] = g[k] + self.l2 * p[k]
        return g

    # ---------------------------------------------------------- utilidades
    def proba(self, X):
        return self.adelante(X)[0]

    def latente(self, X):
        return self.adelante(X)[1]['F']

    def atencion(self, X):
        return self.adelante(X)[1]['A']

    def copiar_parametros(self):
        return {k: v.copy() for k, v in self.p.items()}

    def guardar(self, ruta):
        np.savez(ruta, d=self.d, l2=self.l2, n_clases=self.n_clases, tokens=json.dumps(self.tokens), **self.p)

    @classmethod
    def cargar(cls, ruta):
        datos = np.load(ruta)
        red = cls(json.loads(str(datos['tokens'])), d=int(datos['d']), n_clases=int(datos['n_clases']),
                  l2=float(datos['l2']))
        for k in red.p:
            red.p[k] = datos[k].copy()
        return red

"""Casos nuevos aleatorios para probar la generalización.

Genera sesiones que el modelo nunca vio (semilla aleatoria, con su etiqueta real), las pasa por
el encoder y por todas las salidas, y marca si cada salida acierta.
"""
import numpy as np
import pandas as pd
import config
from datos.generar_dataset import generar_dataset
from datos.preparar import transformar_casos
from modelo.combinaciones import mapa_combos
from modelo.cabezas import NOMBRES_CABEZAS, NOMBRE_RED
from modelo.grados import evaluar_grados


def generar_casos(n=1, semilla=None, perfil=None):
    """Sesiones nuevas. Si semilla es None se usa una aleatoria (y se devuelve para repetir el caso)."""
    if semilla is None:
        semilla = int(np.random.SeedSequence().entropy % (2 ** 31))
    ses, ser = generar_dataset(n_muestras=n, semilla=semilla, perfil=perfil, prefijo='NUEVO')
    return ses, ser, semilla


def predecir_salidas(sistema, df_ses, df_ser):
    """Devuelve {salida: probabilidades (n, 5)} para la red, las 5 base y las 52 compuestas."""
    X = transformar_casos(df_ses, df_ser, sistema['mu'], sistema['sd'])
    P_red, cache = sistema['red'].adelante(X)
    Z = (cache['F'] - sistema['zmu']) / sistema['zsd']
    base = {n: sistema['heads'][n].predict_proba(Z) for n in NOMBRES_CABEZAS}
    salidas = {NOMBRE_RED: P_red, **base}
    for nombre, combo in mapa_combos().items():
        if nombre.startswith('Voto'):
            salidas[nombre] = np.mean([base[n] for n in combo], axis=0)
        else:
            salidas[nombre] = sistema['meta'][tuple(combo)].predict_proba(np.hstack([base[n] for n in combo]))
    return salidas


def probar_casos(sistema, n=1, semilla=None, perfil=None, detalle=True):
    """Prueba n casos nuevos. Devuelve (tabla por caso, exactitud por salida)."""
    ses, ser, semilla = generar_casos(n, semilla, perfil)
    probs = predecir_salidas(sistema, ses, ser)
    real = [config.PERFILES.index(p) for p in ses['perfil_sintetico']]

    tabla = pd.DataFrame({'id': ses['id_sujeto'], 'etiqueta_real': ses['perfil_sintetico']})
    tabla['red'] = [config.PERFILES[i] for i in probs[NOMBRE_RED].argmax(1)]
    tabla['confianza_red_%'] = np.round(probs[NOMBRE_RED].max(1) * 100, 1)
    mejores = sistema['tabla']
    mejor_voto = mejores[mejores['bloque'] == 'Voto suave'].iloc[0]['salida']
    mejor_apilado = mejores[mejores['bloque'] == 'Apilado'].iloc[0]['salida']
    seleccion = [NOMBRE_RED] + NOMBRES_CABEZAS + [mejor_voto, mejor_apilado]
    for nombre in seleccion[1:]:
        tabla[nombre] = [config.PERFILES[i] for i in probs[nombre].argmax(1)]
    for nombre in seleccion:
        col = 'red' if nombre == NOMBRE_RED else nombre
        tabla[col + ' ✓'] = (tabla[col] == tabla['etiqueta_real']).map({True: '✓', False: '✗'})

    acc = pd.Series({nombre: float(np.mean(probs[nombre].argmax(1) == np.array(real)))
                     for nombre in probs}).sort_values(ascending=False)

    if detalle:
        print(f"Semilla del caso: {semilla}  (úsala para repetirlo)")
        for k in range(min(n, 3)):
            g = evaluar_grados(ses.iloc[[k]], sistema['umbrales'], probs[NOMBRE_RED][k])
            print(f"\n{ses['id_sujeto'].iloc[k]} · etiqueta real: {ses['perfil_sintetico'].iloc[k]}")
            print(f"  Red: {tabla['red'].iloc[k]} ({tabla['confianza_red_%'].iloc[k]}%) · "
                  f"índice de neurodivergencia {g['indice_neurodivergencia_pct']:.0f}%")
            for cond, d in g['grados'].items():
                print(f"  {cond:5s} puntaje {d['puntaje']:6.1f} → {d['grado']}")
            for nombre in seleccion:
                col = 'red' if nombre == NOMBRE_RED else nombre
                print(f"  {nombre:28s} {tabla[col].iloc[k]:7s} {tabla[col + ' ✓'].iloc[k]}")
        if n > 1:
            print(f"\nExactitud sobre {n} casos nuevos (primeras 8 salidas):")
            print((acc.head(8) * 100).round(1).to_string())
    return tabla, acc

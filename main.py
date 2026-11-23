"""IANBA · módulo principal.

Flujo (cada paso es una función que también se puede llamar suelta desde un cuaderno):
    datos → encoder con atención → cabezas de salida (+ combinaciones) → curvas de error
          → matrices de confusión → mapa de atención → [guardar corrida] → caso nuevo aleatorio

Uso:
    python main.py                       # flujo completo, sin guardar
    python main.py --rapido              # versión reducida para probar
    python main.py --guardar mi_corrida  # guarda la corrida en su propia carpeta
    python main.py --guardar             # pregunta el nombre de la carpeta
    python main.py --casos 20            # prueba 20 casos nuevos al final
"""
import os
import glob
import argparse
import warnings
import config
from datos.generar_dataset import generar_dataset, guardar_dataset, dataset_existe, cargar_dataset
from datos.preparar import preparar_conjunto
from modelo.arquitectura import EncoderMultitoken
from modelo.entrenar import entrenar_encoder, verificar_gradiente, exactitud
from modelo.cabezas import estandarizar_latente, curvas_error_vs_tamano, curvas_complejidad
from modelo.combinaciones import ajustar_cabezas, probas_oof, evaluar_salidas
from modelo.grados import calcular_umbrales
from modelo.caso_nuevo import probar_casos
from visual import graficas
from registro.guardar import guardar_corrida, pedir_nombre


warnings.filterwarnings('ignore', category=FutureWarning)       # avisos de versiones de sklearn
warnings.filterwarnings('ignore', category=UserWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)


# ---------------------------------------------------------------- pasos
def limpiar_borrador(rutas):
    """Vacía la carpeta de gráficas en curso, para que lo que se guarde corresponda a ESTA corrida."""
    for ruta in glob.glob(os.path.join(rutas['borrador'], '*.png')):
        os.remove(ruta)


def paso_datos(rutas, n=config.N_REFERENCIA, semilla=config.SEMILLA, regenerar=False):
    if regenerar or not dataset_existe(rutas['datos']):
        print(f"Generando dataset de referencia ({n} sesiones)...")
        guardar_dataset(*generar_dataset(n_muestras=n, semilla=semilla), rutas['datos'])
    df_ses, df_ser = cargar_dataset(rutas['datos'])
    datos = preparar_conjunto(df_ses, df_ser, semilla)
    print(f"Datos: {datos.X.shape[0]} sesiones × {datos.X.shape[1]} columnas · {len(datos.tokens)} fichas · "
          f"entrenamiento {len(datos.idx_tr)} / validación {len(datos.idx_va)} / prueba {len(datos.idx_te)}")
    return datos


def paso_encoder(datos, rutas, semilla=7, epocas=300, mostrar=False, verbose=True):
    print("\nEntrenando el encoder con atención...")
    red, hist = entrenar_encoder(datos.tokens, datos.X, datos.y, datos.idx_tr, datos.idx_va,
                                 epocas=epocas, semilla=semilla, verbose=verbose)
    print(f"  mejor época: {hist['mejor_epoca']} de {hist['epocas_corridas']} · parámetros: {red.n_parametros()}")
    print(f"  exactitud en validación: {exactitud(red, datos.X[datos.idx_va], datos.y[datos.idx_va])*100:.1f}% "
          f"(la prueba se reserva para el final)")
    nueva = EncoderMultitoken(datos.tokens, semilla=3)      # el gradiente se verifica con pesos recién iniciados
    err = verificar_gradiente(nueva, datos.X[:40], datos.y[:40])
    print(f"  verificación de gradiente (derivada analítica vs diferencias finitas): {err:.1e} "
          f"({'correcto' if err < 1e-4 else 'REVISAR'})")
    graficas.graficar_historial(hist, rutas['borrador'], mostrar)
    return red, hist


def paso_cabezas(datos, red, rutas, semilla=config.SEMILLA, mostrar=False):
    """Ajusta las 5 cabezas sobre el bloque latente y arma las 57 salidas (base, voto suave y apilado)."""
    print("\nAjustando cabezas de salida y combinaciones...")
    Z = {k: red.latente(datos.X[i]) for k, i in (('tr', datos.idx_tr), ('va', datos.idx_va), ('te', datos.idx_te))}
    Ztr, Zva, Zte, zmu, zsd = estandarizar_latente(Z['tr'], Z['va'], Z['te'])
    ytr, yva, yte = datos.y[datos.idx_tr], datos.y[datos.idx_va], datos.y[datos.idx_te]
    cabezas = ajustar_cabezas(Ztr, ytr, semilla)
    oof = probas_oof(Ztr, ytr, semilla)
    sal, metas = evaluar_salidas(Zva, Zte, ytr, yva, yte, cabezas, oof,
                                 red_proba_va=red.proba(datos.X[datos.idx_va]),
                                 red_proba_te=red.proba(datos.X[datos.idx_te]))
    tabla = sal.tabla()
    print(f"  {len(tabla)} salidas. Mejores 8 según validación (la prueba solo se reporta):")
    print(tabla.head(8).to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    graficas.graficar_barras_salidas(tabla, rutas['borrador'], mostrar)
    return {'Ztr': Ztr, 'Zva': Zva, 'Zte': Zte, 'zmu': zmu, 'zsd': zsd, 'ytr': ytr, 'yva': yva, 'yte': yte,
            'cabezas': cabezas, 'metas': metas, 'salidas': sal, 'tabla': tabla}


def paso_curvas(datos, cab, rutas, semilla=7, fracciones=(0.1, 0.2, 0.35, 0.5, 0.75, 1.0), epocas=250, mostrar=False):
    print("\nCurvas de error vs tamaño del entrenamiento (se reentrena en cada tamaño)...")
    res = curvas_error_vs_tamano(datos, fracciones, semilla, epocas)
    graficas.graficar_curvas_individuales(res, rutas['borrador'], mostrar)
    graficas.graficar_comparativa(res, 'test', rutas['borrador'], mostrar)
    graficas.graficar_comparativa(res, 'val', rutas['borrador'], mostrar)
    print("\nCurvas de error vs complejidad (mejor hiperparámetro según validación):")
    cres = curvas_complejidad(cab['Ztr'], cab['ytr'], cab['Zva'], cab['yva'], cab['Zte'], cab['yte'])
    graficas.graficar_complejidad(cres, rutas['borrador'], mostrar)
    return res, cres


def paso_confusion(cab, rutas, split='te', mostrar=False):
    print("\nMatrices de confusión de cada salida...")
    return graficas.graficar_todas_las_confusiones(cab['salidas'], split, rutas['borrador'], mostrar)


def paso_atencion(red, datos, rutas, mostrar=False):
    print("\nMapa y gráfica de atención...")
    return graficas.graficar_atencion(red, datos, rutas['borrador'], mostrar)


def armar_sistema(datos, red, cab, semilla):
    return {'red': red, 'tokens': datos.tokens, 'mu': datos.mu, 'sd': datos.sd, 'zmu': cab['zmu'], 'zsd': cab['zsd'],
            'heads': cab['cabezas'], 'meta': cab['metas'], 'tabla': cab['tabla'], 'semilla': semilla,
            'umbrales': calcular_umbrales(datos.df_ses.iloc[datos.idx_tr])}


def paso_guardar(rutas, sistema, hist, nombre=None):
    nombre = nombre if nombre else pedir_nombre('corrida')
    carpeta = guardar_corrida(rutas, nombre, sistema, hist)
    print(f"\nCorrida guardada en: {carpeta}")
    return carpeta


# ---------------------------------------------------------------- programa completo
def main():
    ap = argparse.ArgumentParser(description='IANBA: encoder multitoken, cabezas de salida y comparativas')
    ap.add_argument('--carpeta', default=None, help='carpeta base (Drive o local)')
    ap.add_argument('--semilla', type=int, default=config.SEMILLA)
    ap.add_argument('--rapido', action='store_true', help='versión reducida para probar')
    ap.add_argument('--regenerar', action='store_true', help='regenerar el dataset de referencia')
    ap.add_argument('--guardar', nargs='?', const='', default=None, help='guardar la corrida (nombre opcional)')
    ap.add_argument('--casos', type=int, default=5, help='casos nuevos aleatorios para probar al final')
    ap.add_argument('--perfil', default=None, choices=config.PERFILES, help='perfil de los casos nuevos')
    args = ap.parse_args()

    rutas = config.preparar_carpetas(args.carpeta)
    print(f"Carpeta de trabajo: {rutas['base']}")
    limpiar_borrador(rutas)

    n = 400 if args.rapido else config.N_REFERENCIA
    datos = paso_datos(rutas, n, args.semilla, regenerar=args.regenerar or args.rapido)
    red, hist = paso_encoder(datos, rutas, epocas=120 if args.rapido else 300, verbose=not args.rapido)
    cab = paso_cabezas(datos, red, rutas, args.semilla)
    paso_curvas(datos, cab, rutas, fracciones=(0.25, 0.5, 1.0) if args.rapido else (0.1, 0.2, 0.35, 0.5, 0.75, 1.0),
                epocas=100 if args.rapido else 250)
    paso_confusion(cab, rutas)
    paso_atencion(red, datos, rutas)

    sistema = armar_sistema(datos, red, cab, args.semilla)
    if args.guardar is not None:
        paso_guardar(rutas, sistema, hist, args.guardar)
    print("\n--- Prueba con casos nuevos aleatorios ---")
    probar_casos(sistema, n=args.casos, perfil=args.perfil)
    print(f"\nGráficas de esta corrida: {rutas['borrador']}")


if __name__ == '__main__':
    main()

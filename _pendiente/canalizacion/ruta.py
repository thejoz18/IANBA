"""Canalización a centros de atención en San Luis Potosí.

Este módulo usa solo Python básico, math, csv y matplotlib (sin numpy ni torch).

Funciones matemáticas:
  - Haversine (distancia sobre la esfera):
        a = sen²(Δφ/2) + cos φ1 · cos φ2 · sen²(Δλ/2)        d = 2R · atan2(√a, √(1−a))
  - Sigmoide de severidad:  σ(p) = 1 / (1 + e^(−k(p − p0)))
  - Elipse de cobertura:    (x/a)² + (y/b)² ≤ 1       área = π·a·b
"""
import csv
import math
from datetime import datetime, timezone
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import config

RADIO_TIERRA = 6371.0   # km


# ================================================================ funciones matemáticas
def distancia_haversine(lat1, lon1, lat2, lon2):
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2)
    return 2 * RADIO_TIERRA * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def sigmoide(x, k=config.SIGMOIDE_K, x0=config.SIGMOIDE_X0):
    return 1 / (1 + math.exp(-k * (x - x0)))


def a_plano_km(lat0, lon0, lat, lon):
    """Coordenadas (x este, y norte) en km respecto al origen. 1° de latitud ≈ 111.32 km."""
    y = (lat - lat0) * 111.32
    x = (lon - lon0) * 111.32 * math.cos(math.radians(lat0))
    return x, y


def dentro_elipse(x, y, a, b):
    return (x / a) ** 2 + (y / b) ** 2 <= 1


def area_elipse(a, b):
    return math.pi * a * b


# ================================================================ directorio
def cargar_directorio(ruta_csv=config.RUTA_DIRECTORIO):
    centros = []
    with open(ruta_csv, encoding='utf-8', newline='') as archivo:
        for fila in csv.DictReader(archivo):
            fila['lat'] = float(fila['lat'])
            fila['lon'] = float(fila['lon'])
            fila['niveles_atencion'] = fila['niveles_atencion'].split('|')
            fila['perfiles_afines'] = fila['perfiles_afines'].split('|')
            centros.append(fila)
    return centros


def revisar_directorio(centros):
    """Avisos: centros no verificados y pares con coordenadas casi idénticas (< 100 m)."""
    avisos = []
    sin_verificar = 0
    for c in centros:
        if c['verificado'] != 'si':
            sin_verificar += 1
    if sin_verificar > 0:
        avisos.append(f"{sin_verificar} de {len(centros)} centros sin verificar con fuentes oficiales")
    for i in range(len(centros)):
        for j in range(i + 1, len(centros)):
            d = distancia_haversine(centros[i]['lat'], centros[i]['lon'], centros[j]['lat'], centros[j]['lon'])
            if d < 0.1:
                avisos.append(f"{centros[i]['id_centro']} y {centros[j]['id_centro']} están a {d * 1000:.0f} m")
    return avisos


# ================================================================ grado UCA (condicionales)
def clasificar_grado(perfil, percentil, confianza, brecha):
    """Devuelve el grado UCA, la severidad (sigmoide) y si hace falta revisión humana."""
    severidad = sigmoide(percentil)
    confianza_baja = confianza < config.CONFIANZA_MIN
    perfiles_parejos = brecha < config.BRECHA_MIN

    if perfil == 'Típico':
        grado = None
    elif perfil == 'ACI':
        grado = 'Grado I'                       # altas capacidades: enriquecimiento escolar
    elif severidad >= config.UMBRAL_GRADO_III and not confianza_baja:
        grado = 'Grado III'
    elif severidad >= config.UMBRAL_GRADO_II:
        grado = 'Grado II'
    else:
        grado = 'Grado I'

    motivos = []
    if confianza_baja:
        motivos.append(f"Confianza baja ({confianza * 100:.0f} %)")
    if perfiles_parejos:
        motivos.append("Dos perfiles con probabilidad similar")
    if perfil != 'Típico' and severidad >= config.UMBRAL_GRADO_III and confianza_baja:
        motivos.append("Severidad alta pero con baja confianza: se asignó Grado II")
    revision = confianza_baja or perfiles_parejos
    return {'grado': grado, 'severidad': severidad, 'revision_humana': revision, 'motivos': motivos}


# ================================================================ puntuación (ciclo FOR)
def puntuar_centros(grado, probabilidades, origen, centros, excluidos=None, preferencia='Mixto'):
    """Puntaje = 0.5·afinidad + 0.3·cercanía + 0.1·sector + 0.1·cobertura (elipse)."""
    excluidos = excluidos or []
    w = config.PESOS_RUTA
    lista = []
    for c in centros:
        if c['id_centro'] in excluidos or grado not in c['niveles_atencion']:
            continue
        distancia = distancia_haversine(origen['lat'], origen['lon'], c['lat'], c['lon'])
        x, y = a_plano_km(origen['lat'], origen['lon'], c['lat'], c['lon'])
        afinidad = 0.0
        for perfil in c['perfiles_afines']:          # suma de las probabilidades del modelo
            afinidad = afinidad + probabilidades.get(perfil, 0.0)
        cercania = math.exp(-distancia / config.ESCALA_KM)
        sector = 1.0 if (preferencia == 'Mixto' or c['tipo'] == preferencia) else 0.0
        cobertura = 1.0 if dentro_elipse(x, y, config.ELIPSE_A_KM, config.ELIPSE_B_KM) else 0.0
        item = dict(c)
        item.update({'distancia_km': distancia, 'x_km': x, 'y_km': y, 'afinidad': afinidad,
                     'cercania': cercania, 'cobertura': cobertura,
                     'score': (w['afinidad'] * afinidad + w['cercania'] * cercania
                               + w['sector'] * sector + w['cobertura'] * cobertura)})
        lista.append(item)
    return sorted(lista, key=lambda item: item['score'], reverse=True)


# ================================================================ re-enrutamiento (ciclo WHILE)
def reenrutar(ranking, rechazos):
    """Recorre el ranking hasta que un centro acepte o se acaben los candidatos."""
    asignado = None
    intentos = []
    i = 0
    while asignado is None and i < len(ranking):
        centro = ranking[i]
        if centro['id_centro'] in rechazos:
            intentos.append({'id_centro': centro['id_centro'], 'resultado': 'rechazado'})
        else:
            asignado = centro
            intentos.append({'id_centro': centro['id_centro'], 'resultado': 'aceptado'})
        i = i + 1
    return asignado, intentos


# ================================================================ gráfica
def graficar_ruta(resultado, origen, ruta_png):
    """Izquierda: plano en km con la elipse de cobertura y la ruta. Derecha: sigmoide de severidad."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    a, b = config.ELIPSE_A_KM, config.ELIPSE_B_KM
    ax1.add_patch(Ellipse((0, 0), 2 * a, 2 * b, fill=False, linestyle='--', color='#888780', label='Zona de cobertura'))
    ax1.plot(0, 0, marker='*', markersize=16, color='#ffb703', linestyle='None', label='Origen')

    fallidos = [i['id_centro'] for i in resultado['intentos'] if i['resultado'] == 'rechazado']
    asignado = resultado['asignado']
    k = 0
    for c in resultado['ranking']:
        if c['id_centro'] in fallidos:
            ax1.plot(c['x_km'], c['y_km'], marker='X', markersize=13, color='#e63946', linestyle='None', zorder=5)
        elif asignado is not None and c['id_centro'] == asignado['id_centro']:
            ax1.plot(c['x_km'], c['y_km'], marker='o', markersize=11, color='#06d6a0', linestyle='None', zorder=4)
        else:
            ax1.plot(c['x_km'], c['y_km'], marker='o', markersize=7, color='#4895ef', linestyle='None', zorder=3)
        desplazamiento = 6 if k % 2 == 0 else -14      # alterna para que no se encimen las etiquetas
        ax1.annotate(c['id_centro'], (c['x_km'], c['y_km']), textcoords='offset points',
                     xytext=(8, desplazamiento), fontsize=8)
        k = k + 1
    ax1.plot([], [], marker='X', color='#e63946', linestyle='None', label='Centro fallido')
    ax1.plot([], [], marker='o', color='#06d6a0', linestyle='None', label='Centro asignado')
    ax1.plot([], [], marker='o', color='#4895ef', linestyle='None', label='Otros candidatos')
    for id_fallido in fallidos:
        for c in resultado['ranking']:
            if c['id_centro'] == id_fallido:
                ax1.plot([0, c['x_km']], [0, c['y_km']], linestyle=':', color='#e63946')
    if asignado is not None:
        ax1.annotate('', xy=(asignado['x_km'], asignado['y_km']), xytext=(0, 0),
                     arrowprops=dict(arrowstyle='->', color='#06d6a0', lw=2.5))
    ax1.set_aspect('equal', adjustable='datalim')
    ax1.set_xlabel('este-oeste (km)'); ax1.set_ylabel('norte-sur (km)')
    ax1.set_title(f"Ruta de canalización · cobertura {resultado['area_cobertura_km2']:.1f} km²")
    ax1.legend(fontsize=8, loc='upper left')
    ax1.grid(alpha=0.25)

    # sigmoide
    percentiles = [i for i in range(0, 101)]
    valores = [sigmoide(p) for p in percentiles]
    ax2.plot(percentiles, valores, color='#7F77DD', lw=2)
    ax2.axhline(config.UMBRAL_GRADO_II, color='#888780', linestyle=':')
    ax2.axhline(config.UMBRAL_GRADO_III, color='#888780', linestyle=':')
    ax2.text(2, config.UMBRAL_GRADO_II + 0.02, 'Grado II', fontsize=8)
    ax2.text(2, config.UMBRAL_GRADO_III + 0.02, 'Grado III', fontsize=8)
    ax2.plot(resultado['percentil'], resultado['severidad'], marker='o', markersize=10, color='#e63946')
    ax2.set_xlabel('percentil del indicador clave'); ax2.set_ylabel('severidad σ(p)')
    ax2.set_title(f"Severidad del caso: {resultado['severidad']:.2f} → {resultado['grado']}")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=130)
    plt.close(fig)
    return ruta_png


# ================================================================ función principal del módulo
def canalizar_caso(perfil, probabilidades, confianza, brecha, percentil, origen, centros,
                   ruta_png, rechazos_reales=None, simular_fallo=True, preferencia='Mixto'):
    """Devuelve un diccionario con el grado, el ranking, el centro asignado y la incidencia."""
    info = clasificar_grado(perfil, percentil, confianza, brecha)
    resultado = {'canaliza': False, 'perfil': perfil, 'grado': info['grado'], 'severidad': info['severidad'],
                 'percentil': percentil, 'revision_humana': info['revision_humana'],
                 'motivos': list(info['motivos']), 'ranking': [], 'asignado': None, 'primario': None,
                 'intentos': [], 'fallo': None, 'png': None,
                 'area_cobertura_km2': area_elipse(config.ELIPSE_A_KM, config.ELIPSE_B_KM)}
    if info['grado'] is None:
        resultado['nota'] = 'Perfil típico: seguimiento escolar, sin canalización'
        return resultado

    ranking = puntuar_centros(info['grado'], probabilidades, origen, centros, preferencia=preferencia)
    if len(ranking) == 0:
        resultado['revision_humana'] = True
        resultado['motivos'].append(f"Ningún centro del directorio atiende {info['grado']}")
        return resultado

    resultado['canaliza'] = True
    resultado['ranking'] = ranking
    resultado['primario'] = ranking[0]
    rechazos = list(rechazos_reales or [])
    simulado = False
    if simular_fallo and ranking[0]['id_centro'] not in rechazos:
        rechazos.append(ranking[0]['id_centro'])
        simulado = True

    asignado, intentos = reenrutar(ranking, rechazos)
    resultado['asignado'] = asignado
    resultado['intentos'] = intentos
    if ranking[0]['id_centro'] in rechazos:
        resultado['fallo'] = {'status': 'FALLO_ADMISION', 'simulado': simulado,
                              'nodo_fallido': ranking[0]['id_centro'],
                              'motivo': 'Simulación: cupo no disponible' if simulado else 'Reportado por triaje',
                              'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    if asignado is None:
        resultado['revision_humana'] = True
        resultado['motivos'].append("Todos los centros candidatos rechazaron el caso")
    elif asignado['afinidad'] < config.AFINIDAD_MIN:
        resultado['revision_humana'] = True
        resultado['motivos'].append(f"Afinidad baja del centro asignado ({asignado['afinidad']:.2f})")
    if asignado is not None and not asignado['cobertura']:
        resultado['aviso_cobertura'] = 'El centro asignado está fuera de la zona de cobertura preferente'
    resultado['png'] = graficar_ruta(resultado, origen, ruta_png)
    return resultado

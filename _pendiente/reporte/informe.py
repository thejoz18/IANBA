"""Informe de canalización con cifrado AES-256-GCM.

Solo incluye datos calculados por el sistema. La gráfica de la ruta (PNG) viaja dentro del
informe en base64 y se cifra junto con el resto.

Cifrado autenticado: texto_cifrado = AES-GCM(clave de 256 bits, nonce de 96 bits, informe, AAD = folio).
Si alguien altera el contenido o el folio, el descifrado falla (InvalidTag).
"""
import os
import json
import base64
import uuid
from datetime import datetime, timezone
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import config


def construir_informe(res, resultado, origen, ruta_png=None):
    def centro(c):
        if c is None:
            return None
        return {'id_centro': c['id_centro'], 'nombre': c['nombre'], 'modalidad': c['tipo'],
                'direccion': c['direccion'], 'distancia_km': round(c['distancia_km'], 2),
                'puntaje': round(c['score'], 3)}

    respaldos = []
    for c in resultado['ranking']:
        asignado = resultado['asignado']['id_centro'] if resultado['asignado'] else None
        if c['id_centro'] != asignado and len(respaldos) < 2:
            respaldos.append(centro(c))

    grafica = None
    if ruta_png and os.path.isfile(ruta_png):
        with open(ruta_png, 'rb') as archivo:
            grafica = base64.b64encode(archivo.read()).decode()

    ahora = datetime.now(timezone.utc)
    return {
        'folio': f"IANBA-{ahora:%Y%m%d}-{uuid.uuid4().hex[:8].upper()}",
        'generado_utc': ahora.isoformat(timespec='seconds'),
        'aviso': 'Prototipo con datos sintéticos. Indicador de apoyo; no es un diagnóstico. '
                 'La decisión final corresponde a un especialista.',
        'caso': {'id': res['id']},
        'origen': {'nombre': origen['nombre'], 'lat': origen['lat'], 'lon': origen['lon']},
        'clasificacion_ianba': {
            'perfil_mas_cercano': res['pred'],
            'confianza': round(res['confianza'], 4),
            'probabilidades': {p: round(float(v), 4) for p, v in res['probs'].items()},
            'atencion_por_modalidad': {m: round(float(v), 4) for m, v in zip(config.MODALIDADES, res['atencion'])},
            'indicadores': {n: {'valor': float(v), 'percentil': round(float(p), 1)}
                            for n, (v, p) in res['indicadores'].items()},
        },
        'uca': {'grado': resultado['grado'], 'indicador_clave': res['indicador_clave'],
                'percentil': resultado['percentil'], 'severidad_sigmoide': round(resultado['severidad'], 4),
                'revision_humana': resultado['revision_humana'], 'motivos': resultado['motivos'],
                'umbrales_provisionales': {'Grado II': config.UMBRAL_GRADO_II, 'Grado III': config.UMBRAL_GRADO_III}},
        'incidencia': resultado['fallo'],
        'intentos': resultado['intentos'],
        'centro_asignado': centro(resultado['asignado']),
        'centros_respaldo': respaldos,
        'grafica_png_base64': grafica,
    }


def obtener_clave(rutas):
    """Prioridad: variable IANBA_CLAVE_B64; si no, archivo clave_ianba.b64; si no, se genera una nueva."""
    texto = os.environ.get('IANBA_CLAVE_B64')
    if texto:
        return base64.b64decode(texto)
    ruta = os.path.join(rutas['modelo'], 'clave_ianba.b64')
    if os.path.isfile(ruta):
        with open(ruta, 'r') as archivo:
            return base64.b64decode(archivo.read().strip())
    clave = AESGCM.generate_key(bit_length=256)
    with open(ruta, 'w') as archivo:
        archivo.write(base64.b64encode(clave).decode())
    os.chmod(ruta, 0o600)
    print(f"AVISO: se generó una clave nueva en {ruta}. Muévela a un lugar seguro y no la subas a GitHub.")
    return clave


def cifrar_informe(informe, clave):
    nonce = os.urandom(12)
    contenido = json.dumps(informe, ensure_ascii=False).encode('utf-8')
    cifrado = AESGCM(clave).encrypt(nonce, contenido, informe['folio'].encode())
    return {'folio': informe['folio'], 'algoritmo': 'AES-256-GCM',
            'nonce_b64': base64.b64encode(nonce).decode(),
            'payload_b64': base64.b64encode(cifrado).decode()}


def descifrar_informe(paquete, clave):
    plano = AESGCM(clave).decrypt(base64.b64decode(paquete['nonce_b64']),
                                  base64.b64decode(paquete['payload_b64']),
                                  paquete['folio'].encode())
    return json.loads(plano.decode('utf-8'))


def guardar_informe_cifrado(informe, rutas):
    clave = obtener_clave(rutas)
    paquete = cifrar_informe(informe, clave)
    ruta = os.path.join(rutas['salidas'], f"informe_cifrado_{informe['folio']}.json")
    with open(ruta, 'w', encoding='utf-8') as archivo:
        json.dump(paquete, archivo, ensure_ascii=False, indent=1)
    return ruta, paquete, clave

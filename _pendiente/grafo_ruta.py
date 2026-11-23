"""Grafo de la ruta de canalización: origen, centros candidatos, centro fallido y centro asignado.

La longitud de cada arista crece con la distancia real (L = 70 + 40·d, con d en km), de modo
que el dibujo conserva la idea de cercanía. Genera un HTML autónomo (vis-network desde CDN).
"""
import json

COLORES = {'origen': '#ffd166', 'asignado': '#00ffcc', 'fallido': '#ff3366',
           'respaldo': '#4facfe', 'candidato': '#8b98ad'}


def construir_datos(res, resultado, origen, informe_meta, total_centros):
    ranking = resultado['ranking']
    asignado = resultado['asignado']['id_centro'] if resultado['asignado'] else None
    fallidos = [i['id_centro'] for i in resultado['intentos'] if i['resultado'] == 'rechazado']
    respaldo = []
    for c in ranking:
        if c['id_centro'] != asignado and c['id_centro'] not in fallidos and len(respaldo) < 2:
            respaldo.append(c['id_centro'])

    nodos = [{'id': 'origen', 'label': 'ORIGEN', 'size': 28, 'color': {'background': COLORES['origen'], 'border': '#ffffff'},
              'borderWidth': 4, 'font': {'color': '#ffd166', 'size': 16, 'bold': True},
              'shadow': {'enabled': True, 'color': 'rgba(255,209,102,0.8)', 'size': 35, 'x': 0, 'y': 0},
              'title': origen['nombre']}]
    aristas, centros, lista = [], {}, []
    for c in ranking:
        cid = c['id_centro']
        if cid in fallidos:
            estado = 'fallido'
        elif cid == asignado:
            estado = 'asignado'
        elif cid in respaldo:
            estado = 'respaldo'
        else:
            estado = 'candidato'
        color = COLORES[estado]
        nodos.append({'id': cid, 'label': cid, 'size': 14 + 18 * c['score'],
                      'color': {'background': color, 'border': '#ffffff'}, 'borderWidth': 2,
                      'shapeProperties': {'borderDashes': [4, 4]} if estado == 'fallido' else {},
                      'font': {'color': '#e6edf3', 'size': 13},
                      'title': f"{c['nombre']}\n{c['distancia_km']:.1f} km · puntaje {c['score']:.2f}"})
        ancho = {'asignado': 4, 'fallido': 2, 'respaldo': 1.5, 'candidato': 1}[estado]
        arista = {'from': 'origen', 'to': cid, 'width': ancho, 'length': 70 + 40 * c['distancia_km'],
                  'color': {'color': color if estado != 'candidato' else 'rgba(139,152,173,0.25)'},
                  'dashes': estado == 'fallido'}
        if estado in ('asignado', 'fallido'):
            arista['label'] = f"{c['distancia_km']:.1f} km"
            arista['font'] = {'color': '#e6edf3', 'size': 12, 'strokeWidth': 0}
        aristas.append(arista)
        centros[cid] = {'nombre': c['nombre'], 'tipo': c['tipo'], 'direccion': c['direccion'],
                        'servicios': c['servicios'], 'km': c['distancia_km'], 'score': c['score'],
                        'afin': c['afinidad'], 'cerc': c['cercania'], 'estado': estado}
        lista.append({'id': cid, 'nombre': c['nombre'], 'score': c['score'], 'km': c['distancia_km'], 'estado': estado})
    if asignado:
        for rid in respaldo:
            aristas.append({'from': asignado, 'to': rid, 'dashes': True, 'width': 1,
                            'color': {'color': 'rgba(255,255,255,0.3)'}, 'length': 110})
    alerta = resultado['motivos'] if resultado['revision_humana'] else []
    return {'colores': COLORES, 'nodos': nodos, 'aristas': aristas, 'centros': centros, 'ranking': lista,
            'caso': {'id': res['id'], 'pred': res['pred'], 'conf': float(res['confianza']),
                     'grado': resultado['grado'], 'indicador': res['indicador_clave'], 'pct': float(resultado['percentil']),
                     'n_aptos': len(ranking), 'n_total': total_centros},
            'alerta': alerta, 'fallo': resultado['fallo'], 'asignado': asignado, 'informe': informe_meta}


PLANTILLA = """
<div id="ru-root">
<style>
#ru-root{--bg:#0b0f19;--card:#121826;--line:#1f2a3d;--tx:#e6edf3;--mut:#8b98ad;background:var(--bg);color:var(--tx);
  font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;border-radius:18px;padding:16px;box-sizing:border-box;
  display:grid;grid-template-columns:1fr 350px;grid-template-rows:auto 1fr;gap:14px;height:780px}
#ru-root *{box-sizing:border-box}
#ru-head{grid-column:1/3;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
#ru-head h1{margin:0;font-size:20px}
#ru-head small{color:var(--mut)}
.ru-chip{border:1px solid var(--line);background:var(--card);color:var(--mut);border-radius:999px;padding:5px 12px;font-size:12px}
#ru-wrap{position:relative;background:radial-gradient(circle at 50% 45%,#121c33 0%,#0b0f19 70%);border:1px solid var(--line);border-radius:14px;overflow:hidden;min-height:0}
#ru-graph{width:100%;height:100%}
#ru-legend{position:absolute;left:12px;bottom:12px;display:flex;gap:6px;flex-wrap:wrap}
#ru-legend span{border:1px solid var(--line);background:rgba(18,24,38,.85);border-radius:999px;padding:4px 10px;font-size:12px;display:flex;align-items:center;gap:6px}
#ru-legend i{width:9px;height:9px;border-radius:50%;display:inline-block}
#ru-side{display:flex;flex-direction:column;gap:10px;overflow-y:auto;min-height:0}
.ru-card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px}
.ru-card h3{margin:0 0 8px;font-size:12px;font-weight:600;color:var(--mut);text-transform:uppercase;letter-spacing:.8px}
.ru-big{font-size:26px;font-weight:800;line-height:1.1}
.ru-warn{border-color:#ff3366;color:#ff8fa8}
.ru-row{display:grid;grid-template-columns:1fr 70px 40px;align-items:center;gap:8px;font-size:12.5px;margin:6px 0;cursor:pointer}
.ru-track{height:7px;background:#1b2437;border-radius:99px;overflow:hidden}
.ru-fill{height:100%;width:0;border-radius:99px;transition:width 1s cubic-bezier(.2,.8,.2,1)}
.ru-val{text-align:right;color:var(--mut);font-variant-numeric:tabular-nums}
.ru-mut{color:var(--mut);font-size:12.5px;line-height:1.5}
#ru-foot{font-size:11px;color:var(--mut);padding:2px 4px}
@media(max-width:900px){#ru-root{grid-template-columns:1fr;grid-template-rows:auto 460px auto;height:auto}#ru-head{grid-column:1}}
</style>
<div id="ru-head"><div><h1>IANBA · Ruta de canalización SLP</h1><small id="ru-sub"></small></div>
<span class="ru-chip">Datos sintéticos · prototipo, no es diagnóstico</span></div>
<div id="ru-wrap"><div id="ru-graph"></div><div id="ru-legend"></div></div>
<div id="ru-side">
  <div class="ru-card"><h3>Caso y grado UCA</h3><div class="ru-big" id="ru-grado"></div><div class="ru-mut" id="ru-caso"></div></div>
  <div class="ru-card ru-warn" id="ru-alerta" style="display:none"><h3>Revisión humana requerida</h3><div id="ru-motivos" class="ru-mut"></div></div>
  <div class="ru-card" id="ru-fallo-card" style="display:none"><h3>Incidencia</h3><div id="ru-fallo" class="ru-mut"></div></div>
  <div class="ru-card"><h3>Ranking de centros (puntaje)</h3><div id="ru-rank"></div></div>
  <div class="ru-card"><h3>Centro seleccionado</h3><div id="ru-sel" class="ru-mut">Haz clic en un nodo o en una fila.</div></div>
  <div class="ru-card"><h3>Informe</h3><div id="ru-inf" class="ru-mut"></div></div>
  <div id="ru-foot">Los umbrales UCA y los perfiles de cada centro son provisionales y deben validarse con especialistas.</div>
</div>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<script>
(function(){
const D = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const COL = D.colores;
$('ru-sub').textContent = D.caso.id + ' · ' + D.caso.n_aptos + ' de ' + D.caso.n_total + ' centros atienden ' + (D.caso.grado || 'este grado');
$('ru-grado').textContent = D.caso.grado || 'Sin canalización';
$('ru-caso').innerHTML = 'Perfil más cercano: <b style="color:var(--tx)">' + esc(D.caso.pred) + '</b> (' + (D.caso.conf*100).toFixed(0) + ' %)' +
  (D.caso.indicador ? '<br>' + esc(D.caso.indicador) + ': percentil ' + Math.round(D.caso.pct) : '');
if (D.alerta.length) { $('ru-alerta').style.display = 'block'; $('ru-motivos').innerHTML = D.alerta.map(esc).join('<br>'); }
if (D.fallo) { $('ru-fallo-card').style.display = 'block';
  $('ru-fallo').innerHTML = esc(D.fallo.nodo_fallido) + ' · ' + esc(D.fallo.motivo) + (D.fallo.simulado ? ' (simulado)' : '') + '<br>Se activó la ruta corregida.'; }
$('ru-inf').innerHTML = 'Folio ' + esc(D.informe.folio) + '<br>Cifrado ' + esc(D.informe.algoritmo);
function mostrar(id) {
  const c = D.centros[id]; if (!c) return;
  $('ru-sel').innerHTML = '<b style="color:' + COL[c.estado] + '">' + esc(c.nombre) + '</b><br>' + esc(c.tipo) + ' · ' + c.km.toFixed(1) + ' km<br>' +
    esc(c.direccion) + '<br>' + esc(c.servicios) + '<br>Afinidad ' + c.afin.toFixed(2) + ' · cercanía ' + c.cerc.toFixed(2) + ' · puntaje ' + c.score.toFixed(2);
}
const rk = $('ru-rank');
D.ranking.forEach(r => {
  const row = document.createElement('div'); row.className = 'ru-row';
  row.innerHTML = '<span>' + esc(r.id) + ' <span style="color:var(--mut)">' + r.km.toFixed(1) + ' km</span></span><div class="ru-track"><div class="ru-fill" style="background:' + COL[r.estado] + '"></div></div><span class="ru-val">' + r.score.toFixed(2) + '</span>';
  row.onclick = () => { mostrar(r.id); net.selectNodes([r.id]); };
  rk.appendChild(row);
  setTimeout(() => row.querySelector('.ru-fill').style.width = Math.max(3, r.score*100) + '%', 150);
});
const leg = $('ru-legend');
[['origen','Origen'],['asignado','Asignado'],['fallido','Fallido'],['respaldo','Respaldo'],['candidato','Candidato']].forEach(p => {
  const s = document.createElement('span'); s.innerHTML = '<i style="background:' + COL[p[0]] + '"></i>' + p[1]; leg.appendChild(s); });
const nodes = new vis.DataSet(D.nodos), edges = new vis.DataSet(D.aristas);
const net = new vis.Network($('ru-graph'), {nodes, edges}, {
  physics:{solver:'barnesHut', barnesHut:{gravitationalConstant:-3500, centralGravity:0.15, springLength:160, springConstant:0.05, damping:0.15, avoidOverlap:0.4}, stabilization:{iterations:250}},
  interaction:{hover:true, tooltipDelay:80}, nodes:{shape:'dot'}, edges:{smooth:false}});
net.once('stabilizationIterationsDone', () => { net.setOptions({physics:false}); net.fit({animation:{duration:700}}); });
let big = false;
setInterval(() => { big = !big; nodes.update({id:'origen', size: big ? 34 : 28}); }, 800);
net.on('click', p => { if (p.nodes.length && D.centros[p.nodes[0]]) mostrar(p.nodes[0]); });
})();
</script>
</div>
"""


def generar_grafo_ruta(res, resultado, origen, informe_meta, total_centros, ruta_html):
    datos = construir_datos(res, resultado, origen, informe_meta, total_centros)
    fragmento = PLANTILLA.replace('__DATA__', json.dumps(datos, ensure_ascii=False))
    pagina = ('<!doctype html><html><head><meta charset="utf-8"><title>IANBA · Ruta SLP</title></head>'
              '<body style="margin:0;padding:12px;background:#0b0f19">' + fragmento + '</body></html>')
    with open(ruta_html, 'w', encoding='utf-8') as archivo:
        archivo.write(pagina)
    return ruta_html

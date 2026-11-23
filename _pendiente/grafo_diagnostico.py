"""Grafo del diagnóstico: el caso nuevo rodeado de los 5 perfiles y de los sujetos más parecidos.

Geometría usada:
  - similitud coseno entre vectores latentes:  cos θ = a·b / (‖a‖‖b‖)
  - fuerza de resorte en el grafo:  F = k·(r − L), con longitud L = 330 − 260·p
    (a mayor probabilidad p, el perfil queda más cerca del caso).
Genera un HTML autónomo (vis-network desde CDN).
"""
import json
import numpy as np
import config

COLORES = {'Típico': '#43e97b', 'TEA': '#00f2fe', 'TDAH': '#ff0844', 'ACI': '#f7b733', 'DYA': '#b388ff'}


def _rgba(hex_, a):
    h = hex_.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def construir_datos(res, ref, n_ref=240, k_knn=2, semilla=1):
    rng = np.random.default_rng(semilla)
    lat = ref['latentes']
    perfiles, ids = ref['perfiles'], ref['ids']
    n = len(lat)
    mostrar = set(rng.choice(n, size=min(n_ref, n), replace=False).tolist()) | set(int(v) for v in res['vecinos'])
    mostrar = sorted(mostrar)
    conjunto = set(mostrar)
    unit = lat / np.linalg.norm(lat, axis=1, keepdims=True)
    S = unit @ unit.T

    nodos, aristas = [], []
    for i in mostrar:
        p = str(perfiles[i])
        nodos.append({'id': int(i), 'group': p, 'size': 6, 'nombre': str(ids[i]),
                      'color': {'background': COLORES[p], 'border': '#ffffff'},
                      'title': f"{ids[i]}\nPerfil sintético: {p}\nSimilitud con el caso: {res['sim'][i]:.2f}"})
        aristas.append({'from': int(i), 'to': f'hub_{p}', 'color': {'color': _rgba(COLORES[p], 0.10)}, 'width': 1, 'length': 140})

    vistos = set()
    for i in mostrar:
        orden = [int(j) for j in np.argsort(-S[i]) if int(j) != i and int(j) in conjunto][:k_knn]
        for j in orden:
            par = tuple(sorted((int(i), j)))
            if par not in vistos:
                vistos.add(par)
                aristas.append({'from': par[0], 'to': par[1], 'color': {'color': 'rgba(255,255,255,0.07)'}, 'width': 1})

    for p, pr in zip(config.PERFILES, res['probs_lista']):
        nodos.append({'id': f'hub_{p}', 'group': p, 'label': p, 'size': 22 + float(pr) * 30, 'nombre': p,
                      'color': {'background': COLORES[p], 'border': '#ffffff'}, 'borderWidth': 3,
                      'font': {'color': '#ffffff', 'size': 17, 'bold': True}, 'title': f"{p}: {pr * 100:.1f}%"})
        aristas.append({'from': 'caso', 'to': f'hub_{p}', 'width': 1 + float(pr) * 9,
                        'color': {'color': _rgba(COLORES[p], 0.85)}, 'length': 330 - 260 * float(pr),
                        'label': f"{pr * 100:.0f}%" if pr > 0.04 else '',
                        'font': {'color': '#e6edf3', 'size': 12, 'strokeWidth': 0}})
    nodos.append({'id': 'caso', 'label': 'NUEVO CASO', 'size': 30, 'nombre': res['id'],
                  'color': {'background': '#ffd166', 'border': '#ffffff'}, 'borderWidth': 4,
                  'shadow': {'enabled': True, 'color': 'rgba(255,209,102,0.9)', 'size': 40, 'x': 0, 'y': 0},
                  'font': {'color': '#ffd166', 'size': 18, 'bold': True}, 'title': res['id']})
    for j in res['vecinos']:
        aristas.append({'from': 'caso', 'to': int(j), 'width': 1.5, 'dashes': True,
                        'color': {'color': 'rgba(255,209,102,0.55)'}, 'length': 120})

    vecinos = [{'id': str(ids[int(j)]), 'perfil': str(perfiles[int(j)]), 'sim': float(res['sim'][int(j)])}
               for j in res['vecinos'][:6]]
    return {
        'colores': COLORES, 'nodos': nodos, 'aristas': aristas,
        'caso': {'id': res['id'], 'pred': res['pred'], 'conf': float(res['confianza']), 'n_ref': int(n)},
        'probs': [{'n': p, 'v': float(v)} for p, v in zip(config.PERFILES, res['probs_lista'])],
        'atencion': [{'n': m, 'v': float(v)} for m, v in zip(config.MODALIDADES, res['atencion'])],
        'indicadores': [{'n': nombre, 'v': float(v), 'pct': float(pct)} for nombre, (v, pct) in res['indicadores'].items()],
        'vecinos': vecinos,
        'sim': {str(int(i)): float(res['sim'][i]) for i in mostrar},
    }


PLANTILLA = """
<div id="ia-root">
<style>
#ia-root{--bg:#0b0f19;--card:#121826;--line:#1f2a3d;--tx:#e6edf3;--mut:#8b98ad;background:var(--bg);color:var(--tx);
  font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;border-radius:18px;padding:16px;box-sizing:border-box;
  display:grid;grid-template-columns:1fr 350px;grid-template-rows:auto 1fr;gap:14px;height:780px}
#ia-root *{box-sizing:border-box}
#ia-head{grid-column:1/3;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
#ia-head h1{margin:0;font-size:20px;letter-spacing:.3px}
#ia-head small{color:var(--mut)}
.ia-chip{border:1px solid var(--line);background:var(--card);color:var(--mut);border-radius:999px;padding:5px 12px;font-size:12px}
#ia-graph-wrap{position:relative;background:radial-gradient(circle at 50% 45%,#121c33 0%,#0b0f19 70%);border:1px solid var(--line);border-radius:14px;overflow:hidden;min-height:0}
#ia-graph{width:100%;height:100%}
#ia-legend{position:absolute;left:12px;bottom:12px;display:flex;gap:6px;flex-wrap:wrap;z-index:5}
#ia-legend button{cursor:pointer;border:1px solid var(--line);background:rgba(18,24,38,.85);color:var(--tx);border-radius:999px;padding:4px 10px;font-size:12px;display:flex;align-items:center;gap:6px}
#ia-legend button.off{opacity:.35}
#ia-legend i{width:9px;height:9px;border-radius:50%;display:inline-block}
#ia-side{display:flex;flex-direction:column;gap:10px;overflow-y:auto;min-height:0;padding-right:2px}
.ia-card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px;animation:ia-in .6s ease both}
.ia-card h3{margin:0 0 8px;font-size:12px;font-weight:600;color:var(--mut);text-transform:uppercase;letter-spacing:.8px}
#ia-pred{font-size:30px;font-weight:800;line-height:1.1}
.ia-row{display:grid;grid-template-columns:92px 1fr 46px;align-items:center;gap:8px;font-size:12.5px;margin:6px 0}
.ia-track{height:7px;background:#1b2437;border-radius:99px;overflow:hidden}
.ia-fill{height:100%;width:0;border-radius:99px;transition:width 1.1s cubic-bezier(.2,.8,.2,1)}
.ia-val{text-align:right;color:var(--mut);font-variant-numeric:tabular-nums}
.ia-vec{display:flex;justify-content:space-between;font-size:12.5px;padding:4px 0;border-bottom:1px solid var(--line)}
.ia-vec:last-child{border:0}
#ia-sel{font-size:12.5px;color:var(--mut)}
#ia-foot{font-size:11px;color:var(--mut);padding:2px 4px}
@keyframes ia-in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@media(max-width:900px){#ia-root{grid-template-columns:1fr;grid-template-rows:auto 460px auto;height:auto}#ia-head{grid-column:1}}
</style>
<div id="ia-head"><div><h1>IANBA · Pre-tamizaje multimodal</h1><small id="ia-sub"></small></div>
<span class="ia-chip">Datos sintéticos · indicador de apoyo, no diagnóstico</span></div>
<div id="ia-graph-wrap"><div id="ia-graph"></div><div id="ia-legend"></div></div>
<div id="ia-side">
  <div class="ia-card"><h3>Perfil más cercano</h3><div id="ia-pred"></div>
    <div style="color:var(--mut);font-size:13px;margin-top:2px">Confianza del modelo: <b id="ia-conf" style="color:var(--tx)"></b></div></div>
  <div class="ia-card"><h3>Probabilidad por perfil</h3><div id="ia-probs"></div></div>
  <div class="ia-card"><h3>Atención por modalidad</h3><div id="ia-atn"></div></div>
  <div class="ia-card"><h3>Indicadores (percentil vs. referencia)</h3><div id="ia-ind"></div></div>
  <div class="ia-card"><h3>Sujetos más similares</h3><div id="ia-vec"></div></div>
  <div class="ia-card"><h3>Nodo seleccionado</h3><div id="ia-sel">Haz clic en un nodo del grafo.</div></div>
  <div id="ia-foot">Los perfiles son etiquetas sintéticas de simulación. La decisión final es siempre de un especialista.</div>
</div>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<script>
(function(){
const D = __DATA__;
const $ = id => document.getElementById(id);
const COL = D.colores;
$('ia-sub').textContent = D.caso.id + ' analizado contra ' + D.caso.n_ref + ' sesiones de referencia';
$('ia-pred').textContent = D.caso.pred; $('ia-pred').style.color = COL[D.caso.pred];
$('ia-conf').textContent = (D.caso.conf*100).toFixed(1) + '%';
function bars(id, items, fmt){
  const el = $(id); el.innerHTML = '';
  items.forEach(it => {
    const r = document.createElement('div'); r.className = 'ia-row';
    r.innerHTML = '<span>'+it.n+'</span><div class="ia-track"><div class="ia-fill" style="background:'+it.c+'"></div></div><span class="ia-val">'+fmt(it)+'</span>';
    el.appendChild(r);
    setTimeout(() => r.querySelector('.ia-fill').style.width = Math.max(2, it.w) + '%', 150);
  });
}
bars('ia-probs', D.probs.map(p => ({n:p.n, w:p.v*100, v:p.v, c:COL[p.n]})), it => (it.v*100).toFixed(0)+'%');
bars('ia-atn', D.atencion.map(a => ({n:a.n, w:a.v*100, v:a.v, c:'#4facfe'})), it => (it.v*100).toFixed(0)+'%');
bars('ia-ind', D.indicadores.map(i => ({n:i.n.split(' (')[0], w:i.pct, v:i, c:'#ffd166'})), it => 'p'+Math.round(it.v.pct));
$('ia-vec').innerHTML = D.vecinos.map(v =>
  '<div class="ia-vec"><span><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:'+COL[v.perfil]+';margin-right:6px"></i>'+v.id+' · '+v.perfil+'</span><span style="color:var(--mut)">'+v.sim.toFixed(2)+'</span></div>').join('');
const nodes = new vis.DataSet(D.nodos), edges = new vis.DataSet(D.aristas);
const net = new vis.Network($('ia-graph'), {nodes, edges}, {
  physics:{solver:'barnesHut', barnesHut:{gravitationalConstant:-3200, centralGravity:0.22, springLength:110, springConstant:0.04, damping:0.14, avoidOverlap:0.25}, stabilization:{iterations:300}},
  interaction:{hover:true, tooltipDelay:80, zoomView:true}, nodes:{shape:'dot', borderWidth:1.2}, edges:{smooth:false}});
net.once('stabilizationIterationsDone', () => { net.setOptions({physics:false}); net.focus('caso', {scale:0.85, animation:{duration:900}}); });
let big = false;
setInterval(() => { big = !big; nodes.update({id:'caso', size: big ? 37 : 30}); }, 750);
net.on('click', p => {
  if(!p.nodes.length) return;
  const id = p.nodes[0], n = nodes.get(id);
  let txt = '';
  if(id === 'caso') txt = '<b style="color:#ffd166">'+D.caso.id+'</b><br>Perfil más cercano: '+D.caso.pred;
  else if(String(id).startsWith('hub_')) txt = '<b style="color:'+COL[n.group]+'">'+n.group+'</b><br>'+n.title;
  else txt = '<b style="color:'+COL[n.group]+'">'+n.nombre+'</b><br>Perfil sintético: '+n.group+'<br>Similitud con el caso: '+D.sim[String(id)].toFixed(2);
  $('ia-sel').innerHTML = txt;
});
const leg = $('ia-legend');
Object.keys(COL).forEach(p => {
  const b = document.createElement('button');
  b.innerHTML = '<i style="background:'+COL[p]+'"></i>'+p;
  let on = true;
  b.onclick = () => { on = !on; b.className = on ? '' : 'off';
    nodes.update(nodes.get({filter: n => n.group === p}).map(n => ({id:n.id, hidden:!on}))); };
  leg.appendChild(b);
});
})();
</script>
</div>
"""


def generar_grafo_diagnostico(res, ref, ruta_html):
    datos = construir_datos(res, ref)
    fragmento = PLANTILLA.replace('__DATA__', json.dumps(datos, ensure_ascii=False))
    pagina = ('<!doctype html><html><head><meta charset="utf-8"><title>IANBA · Diagnóstico</title></head>'
              '<body style="margin:0;padding:12px;background:#0b0f19">' + fragmento + '</body></html>')
    with open(ruta_html, 'w', encoding='utf-8') as archivo:
        archivo.write(pagina)
    return ruta_html

"""Gráficas de IANBA. Cada función guarda su PNG en `carpeta` (si se da) y puede mostrarla."""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import config
from modelo.combinaciones import todas_las_combinaciones, etiqueta_combo

COLOR_TR, COLOR_VA, COLOR_TE = '#1f77b4', '#ff7f0e', '#2ca02c'
COLORES_GRUPO = {'Tamizajes': '#7F77DD', 'Sensores': '#1D9E75', 'Postura': '#D85A30'}
COLORES_PERFIL = {'Típico': '#43a047', 'TEA': '#00acc1', 'TDAH': '#e53935', 'ACI': '#fb8c00', 'DYA': '#8e24aa'}
ABREV_PERFIL = {'Típico': 'Tip', 'TEA': 'TEA', 'TDAH': 'TDAH', 'ACI': 'ACI', 'DYA': 'DYA'}


def _cerrar(fig, carpeta, nombre, mostrar, ajustar=True):
    if ajustar:
        fig.tight_layout()
    ruta = None
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
        ruta = os.path.join(carpeta, nombre)
        fig.savefig(ruta, dpi=120, bbox_inches='tight')
    if mostrar:
        plt.show()
    else:
        plt.close(fig)
    return ruta


def _slug(texto):
    return ''.join(c if c.isalnum() else '_' for c in texto).strip('_').lower()


# ================================================================ entrenamiento
def graficar_historial(hist, carpeta=None, mostrar=True):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(hist['loss_tr'], color=COLOR_TR, label='Entrenamiento')
    a.plot(hist['loss_va'], color=COLOR_VA, label='Validación')
    a.axvline(hist['mejor_epoca'] - 1, color='gray', linestyle='--', label=f"mejor época ({hist['mejor_epoca']})")
    a.set_xlabel('época'); a.set_ylabel('entropía cruzada'); a.set_title('Pérdida'); a.legend(); a.grid(alpha=0.3)
    b.plot(hist['acc_tr'], color=COLOR_TR, label='Entrenamiento')
    b.plot(hist['acc_va'], color=COLOR_VA, label='Validación')
    b.set_xlabel('época'); b.set_ylabel('exactitud'); b.set_title('Exactitud'); b.legend(); b.grid(alpha=0.3)
    return _cerrar(fig, carpeta, 'historial_entrenamiento.png', mostrar)


# ================================================================ curvas de error
def graficar_curvas_individuales(res, carpeta=None, mostrar=True):
    rutas = []
    for nombre, r in res.items():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(r['sizes'], r['train'], 'o-', label='Train error', color=COLOR_TR)
        ax.plot(r['sizes'], r['val'], 's-', label='Validation error', color=COLOR_VA)
        ax.plot(r['sizes'], r['test'], '^-', label='Test error', color=COLOR_TE)
        ax.set_xlabel('Training set size'); ax.set_ylabel('Error rate (1 - accuracy)')
        ax.set_title(f'Learning curves -- {nombre}')
        ax.legend(); ax.grid(alpha=0.3)
        rutas.append(_cerrar(fig, carpeta, f'curva_tamano_{_slug(nombre)}.png', mostrar))
    return rutas


def graficar_comparativa(res, clave, carpeta=None, mostrar=True):
    """clave = 'test' o 'val': todas las cabezas en una sola figura."""
    nombre_clave = {'test': 'Test', 'val': 'Validation'}[clave]
    fig, ax = plt.subplots(figsize=(9, 5))
    for nombre, r in res.items():
        ax.plot(r['sizes'], r[clave], 'o-', label=nombre)
    ax.set_xlabel('Training set size'); ax.set_ylabel(f'{nombre_clave} error rate')
    ax.set_title(f'{nombre_clave} error vs. training size (all classifiers)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    return _cerrar(fig, carpeta, f'comparativa_{clave}.png', mostrar)


def graficar_complejidad(cres, carpeta=None, mostrar=True):
    rutas = []
    for nombre, r in cres.items():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(r['values'], r['train'], 'o-', label='Train error', color=COLOR_TR)
        ax.plot(r['values'], r['val'], 's-', label='Validation error', color=COLOR_VA)
        ax.plot(r['values'], r['test'], '^-', label='Test error', color=COLOR_TE)
        ax.set_xlabel(f"Complexity: {r['param']}"); ax.set_ylabel('Error rate (1 - accuracy)')
        ax.set_title(f'Error vs. complexity -- {nombre}')
        if r['param'] in ('gamma', 'C'):
            ax.set_xscale('log')
        if r['param'] == 'hidden_units':
            ax.set_xscale('log', base=2)
        ax.legend(); ax.grid(alpha=0.3)
        rutas.append(_cerrar(fig, carpeta, f'complejidad_{_slug(nombre)}.png', mostrar))
    return rutas


def graficar_barras_salidas(tabla, carpeta=None, mostrar=True, top=12):
    """Las mejores salidas según validación, con su error de prueba al lado."""
    t = tabla.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(t) + 1.5))
    y = np.arange(len(t))
    ax.barh(y - 0.18, t['err_val'], height=0.36, color=COLOR_VA, label='Error validación')
    ax.barh(y + 0.18, t['err_test'], height=0.36, color=COLOR_TE, label='Error prueba')
    ax.set_yticks(y); ax.set_yticklabels(t['salida'], fontsize=8)
    ax.set_xlabel('Tasa de error'); ax.set_title(f'Las {top} mejores salidas (ordenadas por validación)')
    ax.legend(); ax.grid(alpha=0.3, axis='x')
    return _cerrar(fig, carpeta, 'mejores_salidas.png', mostrar)


# ================================================================ matrices de confusión
def _matriz(ax, y_true, y_pred, titulo, anotar=True, tam=8):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(config.PERFILES)))
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=max(1, cm.max()))
    etq = [ABREV_PERFIL[p] for p in config.PERFILES]
    ax.set_xticks(range(len(etq))); ax.set_xticklabels(etq, fontsize=tam)
    ax.set_yticks(range(len(etq))); ax.set_yticklabels(etq, fontsize=tam)
    ax.set_title(titulo, fontsize=tam + 1)
    if anotar:
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=tam,
                        color='white' if cm[i, j] > cm.max() / 2 else 'black')


def graficar_matrices_confusion(nombres, preds, y_true, titulo, archivo, ncols=3, carpeta=None, mostrar=True, tam=8):
    """Una matriz por salida en una sola figura. `preds[nombre]` = predicciones del split elegido."""
    n = len(nombres)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, nombre in zip(axes, nombres):
        err = float(np.mean(preds[nombre] != y_true))
        _matriz(ax, y_true, preds[nombre], f'{nombre}\nerr = {err:.3f}', tam=tam)
    for ax in axes[n:]:
        ax.axis('off')
    fig.suptitle(titulo, fontsize=12)
    return _cerrar(fig, carpeta, archivo, mostrar)


def graficar_todas_las_confusiones(sal, split='te', carpeta=None, mostrar=True, top_mostrar=6):
    """Base y red en una figura; las 26 combinaciones de cada bloque en una figura por bloque."""
    preds = sal.pred_te if split == 'te' else sal.pred_va
    y = sal.y_te if split == 'te' else sal.y_va
    nombre_split = 'prueba' if split == 'te' else 'validación'
    rutas = []
    base = [n for n in ['Red (cabeza softmax)', 'SVM (RBF)', 'Regresión logística', 'Random Forest', 'k-NN', 'MLP'] if n in preds]
    rutas.append(graficar_matrices_confusion(base, preds, y, f'Matrices de confusión ({nombre_split}) · salidas base',
                                             f'confusion_{split}_base.png', ncols=3, carpeta=carpeta, mostrar=mostrar, tam=9))
    for prefijo, bloque in (('Voto', 'Voto suave'), ('Apilado', 'Apilado')):
        nombres = [f'{prefijo}: {etiqueta_combo(c)}' for c in todas_las_combinaciones()]
        rutas.append(graficar_matrices_confusion(
            nombres, preds, y, f'Matrices de confusión ({nombre_split}) · bloque {bloque} · 26 combinaciones',
            f'confusion_{split}_{_slug(bloque)}.png', ncols=6, carpeta=carpeta, mostrar=False, tam=6))
    return rutas


# ================================================================ atención
def _limites_grupos(tokens):
    grupos, ini = [], 0
    for i in range(1, len(tokens) + 1):
        if i == len(tokens) or tokens[i]['grupo'] != tokens[ini]['grupo']:
            grupos.append((tokens[ini]['grupo'], ini, i))
            ini = i
    return grupos


def matriz_por_grupo(A, tokens):
    """Fracción de atención que cada grupo (filas) dirige a cada grupo (columnas). Cada fila suma 1."""
    grupos = _limites_grupos(tokens)
    M = np.zeros((len(grupos), len(grupos)))
    for i, (_, a0, a1) in enumerate(grupos):
        for j, (_, b0, b1) in enumerate(grupos):
            M[i, j] = A[:, a0:a1, b0:b1].sum(axis=2).mean()
    return [g[0] for g in grupos], M


def graficar_atencion(red, datos, carpeta=None, mostrar=True):
    """Mapa de atención (N×N) por perfil y gráfica de la atención recibida por ficha."""
    idx = np.concatenate([datos.idx_va, datos.idx_te])
    A = red.atencion(datos.X[idx])
    y = datos.y[idx]
    tokens = datos.tokens
    etq = [t['nombre'] for t in tokens]
    grupos = _limites_grupos(tokens)
    vmax = max(A.mean(axis=0).max(), 1e-6)

    # -------- mapa de atención por perfil
    fig, axes = plt.subplots(2, 3, figsize=(17, 11))
    paneles = [(p, A[y == i].mean(axis=0) if np.any(y == i) else None) for i, p in enumerate(config.PERFILES)]
    paneles.append(('Promedio general', A.mean(axis=0)))
    for k, (ax, (titulo, M)) in enumerate(zip(axes.ravel(), paneles)):
        if M is None:
            ax.axis('off'); continue
        im = ax.imshow(M, cmap='magma', vmin=0, vmax=vmax)
        ax.set_xticks(range(len(etq))); ax.set_xticklabels(etq, rotation=90, fontsize=6)
        ax.set_yticks(range(len(etq))); ax.set_yticklabels(etq, fontsize=6)
        for _, a0, a1 in grupos[1:]:
            ax.axhline(a0 - 0.5, color='white', lw=0.8); ax.axvline(a0 - 0.5, color='white', lw=0.8)
        n_p = int(np.sum(y == config.PERFILES.index(titulo))) if titulo in config.PERFILES else len(y)
        ax.set_title(f'{titulo} (n = {n_p})', fontsize=10)
        ax.set_xlabel('ficha que recibe la atención', fontsize=8)
        if k % 3 == 0:
            ax.set_ylabel('ficha que atiende', fontsize=8)
    fig.suptitle('Mapa de atención A = softmax(Q·Kᵀ/√d), promedio por perfil (validación + prueba)', fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.9, wspace=0.4, hspace=0.35, top=0.92, bottom=0.08)
    cax = fig.add_axes([0.925, 0.3, 0.012, 0.4])
    fig.colorbar(im, cax=cax, label='peso de atención')
    ruta1 = _cerrar(fig, carpeta, 'mapa_atencion_perfiles.png', mostrar, ajustar=False)

    # -------- gráfica de la atención recibida por ficha, y atención entre grupos
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={'width_ratios': [3, 1.2]})
    for nombre_g, a0, a1 in grupos:
        a.axvspan(a0 - 0.5, a1 - 0.5, color=COLORES_GRUPO[nombre_g], alpha=0.08)
        a.text((a0 + a1 - 1) / 2, 0.985, nombre_g, ha='center', va='top', fontsize=9,
               color=COLORES_GRUPO[nombre_g], transform=a.get_xaxis_transform())
    for i, perfil in enumerate(config.PERFILES):
        if np.any(y == i):
            a.plot(range(len(etq)), A[y == i].mean(axis=1).mean(axis=0), 'o-', ms=4,
                   color=COLORES_PERFIL[perfil], label=perfil)
    a.axhline(1.0 / len(etq), color='gray', linestyle=':', label='reparto uniforme (1/N)')
    a.set_xticks(range(len(etq))); a.set_xticklabels(etq, rotation=60, ha='right', fontsize=8)
    a.set_ylabel('atención media recibida'); a.set_title('Qué fichas reciben más atención, por perfil')
    a.legend(fontsize=8, ncol=3); a.grid(alpha=0.3)

    nombres_g, M = matriz_por_grupo(A, tokens)
    b.imshow(M, cmap='magma', vmin=0, vmax=1)
    b.set_xticks(range(len(nombres_g))); b.set_xticklabels(nombres_g, fontsize=9)
    b.set_yticks(range(len(nombres_g))); b.set_yticklabels(nombres_g, fontsize=9)
    for i in range(len(nombres_g)):
        for j in range(len(nombres_g)):
            b.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='white' if M[i, j] < 0.6 else 'black')
    b.set_title('Atención entre grupos\n(cada fila suma 1)')
    b.set_xlabel('grupo que recibe'); b.set_ylabel('grupo que atiende')
    ruta2 = _cerrar(fig, carpeta, 'grafica_atencion.png', mostrar)
    return [ruta1, ruta2]

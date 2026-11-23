# IANBA · encoder multitoken, cabezas de salida y comparativas

Prototipo con **datos sintéticos**. Es un indicador de apoyo, no un diagnóstico.

## Cómo correrlo
```
pip install -r requirements.txt
python main.py                        # flujo completo (≈1 min), sin guardar
python main.py --rapido               # versión reducida (≈30 s)
python main.py --guardar mi_corrida   # guarda la corrida en su propia carpeta
python main.py --guardar              # pregunta el nombre de la carpeta
python main.py --casos 50             # prueba 50 casos nuevos al final
```
O abre `cuaderno_ianba.ipynb` (Colab): cada celda llama a un paso. Descomprime el zip en
`My Drive/IA/IANBA/ianba` (o ajusta `RUTA_CODIGO` en la primera celda).

Los datos, las gráficas y las corridas viven en la carpeta base: `IANBA_CARPETA`, o
`My Drive/IA/IANBA` si Drive está montado, o `./ianba_datos`.

## Flujo
datos → 20 fichas → atención → **bloque latente (320)** → 5 cabezas (SVM, regresión logística,
Random Forest, k-NN, MLP) + cabeza softmax de la red → 26 combinaciones por voto suave y 26 por
apilado (57 salidas) → curvas de error → matrices de confusión → mapa de atención → guardar →
caso nuevo aleatorio.

## Módulos
| Archivo | Qué hace |
|---|---|
| `main.py` | Pasos del flujo y programa completo |
| `config.py` | Rutas, perfiles, columnas y constantes |
| `datos/generar_dataset.py` | Datos sintéticos: tamizajes, postura y series de sensores |
| `datos/preparar.py` | Fichas, partición 70/20/10 por filas y escalado por columna (solo entrenamiento) |
| `modelo/arquitectura.py` | Geometría, física, cálculo y el encoder con atención (numpy) |
| `modelo/entrenar.py` | Descenso con momento, parada temprana con validación, verificación de gradiente |
| `modelo/cabezas.py` | Las 5 cabezas; curvas de error vs tamaño y vs complejidad |
| `modelo/combinaciones.py` | Voto suave y apilado sobre las 26 combinaciones |
| `modelo/grados.py` | Índice global y grados por percentil (umbrales con entrenamiento) |
| `modelo/caso_nuevo.py` | Casos nuevos aleatorios con etiqueta real y acierto por salida |
| `visual/graficas.py` | Curvas, comparativas, matrices de confusión y mapas de atención |
| `registro/guardar.py` | Una carpeta por corrida (nombre + semilla + fecha) y bitácora `registro_corridas.csv` |
| `_pendiente/` | Canalización a centros, informe cifrado y grafos de ruta: fuera del flujo por ahora |

## Notas
- Selección: se elige por **validación**; la prueba solo se reporta y nunca desempata el orden.
- Los grados I, II y III son una posición relativa a la referencia sintética, no severidad clínica.
- Los `.joblib` son pickles: carga solo archivos que generaste tú.

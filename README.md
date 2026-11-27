# Proyecto RL – Agente Q-learning

Agente **Q-learning tabular** que cruza un cuarto de 8x8 desde (0,0) hasta la meta (7,7) esquivando 5 obstáculos que se mueven al azar.
Autores: Brayan Quitian – Alejandro Sanabria.

![Agente entrenado](video/agente.gif)

## Entregables

| Qué | Dónde |
|---|---|
| Informe | `MAIA4212_P2_EF.pdf` |
| Q-tabla del agente entrenado | `agente_final/qtabla.npy` (más `qtabla.csv` legible y `qtabla.json` con hiperparámetros) |
| Video del agente | `video/agente.mp4` |
| Código | archivos `*.py` (abajo) |

## Código

| Archivo | Descripción |
|---|---|
| `ambiente.py` | Ambiente. Estado `completo` = (x, y, θ, f, l, r) o `posicion` = (x, y, θ); recompensa `pistas` o `simple` |
| `agente.py` | `AgenteQLearning` con **`guardar_qtabla(ruta)`** y **`cargar_qtabla(ruta)`** |
| `entrenar.py` | Entrena un agente y guarda su Q-tabla, curvas y convergencia |
| `evaluar.py` | Carga una Q-tabla y la evalúa en 1000 episodios contra una política aleatoria |
| `video.py` | Carga la Q-tabla y genera el video (MP4/GIF) del agente ejecutándose |
| `experimentos.py` | Compara los 2 estados × 2 recompensas con 3 semillas cada uno |
| `barrido.py` | Barrido de hiperparámetros (α, γ, episodios) |
| `sistema.py` | Información de hardware/software (la usa `entrenar.py`) |

## Carpetas de resultados

| Carpeta | Contenido |
|---|---|
| `agente_final/` | Q-tabla del agente final, `convergencia.csv`, `evaluacion.json`, `sistema.json` (tiempo y hardware) y registro por episodio |
| `experimentos/` | Q-tabla, convergencia y evaluación de las 12 corridas de la comparación (el registro por episodio no se sube: se regenera con `experimentos.py`) |
| `resultados/` | Resumen de la comparación (`experimentos_resumen.csv`) y del barrido de hiperparámetros |
| `figuras/` | Curvas de aprendizaje, convergencia y mapas de calor de la Q-tabla (las del informe) |
| `video/` | Video del agente entrenado |

## Resultados

| Estado | Recompensa | Éxito (3 semillas) |
|---|---|---|
| (x, y, θ, f, l, r) | con pistas | 41,2% ± 2,6 |
| (x, y, θ, f, l, r) | simple | 39,8% ± 3,2 |
| (x, y, θ) | simple | 35,2% ± 1,8 |
| (x, y, θ) | con pistas | 30,3% ± 7,8 |
| Política aleatoria | – | 0,4% |

El agente final (estado completo, recompensa con pistas, 500.000 episodios, 173 s en un Ryzen 5 3600X) llega a la meta en el 39,6% de 1.000 episodios de prueba. El análisis completo está en `MAIA4212_P2_EF.pdf`.

![Mapas de calor](figuras/mapas_calor.png)

## Uso

```bash
pip install -r requirements.txt

python evaluar.py                 # evalúa el agente entrenado (agente_final/qtabla.npy)
python video.py                   # video del agente entrenado -> video/agente.mp4

python entrenar.py                # reentrena el agente final (~3 min); sobrescribe agente_final/
python experimentos.py            # comparación de estados y recompensas (~8 min) -> experimentos/, resultados/
python barrido.py                 # barrido de hiperparámetros (~8 min) -> resultados/
```

`entrenar.py` usa la semilla 42, así que vuelve a generar exactamente la misma Q-tabla.

Para ejecutar el agente entrenado desde código:

```python
from agente import AgenteQLearning
from ambiente import Ambiente

agente = AgenteQLearning().cargar_qtabla("agente_final/qtabla.npy")   # epsilon = 0
amb = Ambiente(seed=123, estado=agente.estado)
s, terminado = amb.reset(), False
while not terminado:
    s, r, terminado, info = amb.step(agente.elegir_accion(s, explorar=False))
print(info["resultado"], amb.pasos)
```

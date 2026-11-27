"""
Agente Q-learning tabular (Proyecto RL - MAIA4212).

La Q-tabla tiene forma (8, 8, 4, 2, 2, 2, 3) con el estado completo (x, y, theta, f, l, r),
o (8, 8, 4, 3) con el estado reducido (x, y, theta). El ultimo eje son las acciones
GIRAR_IZQ, GIRAR_DER, AVANZAR.

Incluye:
  - guardar_qtabla(ruta): guarda la memoria del agente (.npy + .json + .csv legible)
  - cargar_qtabla(ruta):  carga una Q-tabla entrenada (bootstrapping) para ejecutar el agente
"""
import csv
import json
import os
import random
from datetime import datetime

import numpy as np

from ambiente import TAM, NOMBRES_ACCIONES, NOMBRES_ORIENTACION, acciones_validas

FORMAS_Q = {"completo": (TAM, TAM, 4, 2, 2, 2, 3), "posicion": (TAM, TAM, 4, 3)}


class AgenteQLearning:
    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0, seed=None, estado="completo"):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.estado = estado
        self.q = np.zeros(FORMAS_Q[estado], dtype=np.float64)
        self.episodios_entrenados = 0
        self.metadatos = {}

    # ------------------------------------------------------------------ #
    def _mejor_accion(self, s, validas):
        valores = self.q[s]
        mejor = max(valores[a] for a in validas)
        empatadas = [a for a in validas if valores[a] == mejor]
        return empatadas[0] if len(empatadas) == 1 else self.rng.choice(empatadas)

    def elegir_accion(self, s, explorar=True):
        """epsilon-greedy si explorar=True; greedy (explotacion pura) si explorar=False."""
        validas = acciones_validas(s)
        if explorar and self.rng.random() < self.epsilon:
            return self.rng.choice(validas)
        return self._mejor_accion(s, validas)

    def valor_maximo(self, s):
        valores = self.q[s]
        return max(valores[a] for a in acciones_validas(s))

    def actualizar(self, s, a, r, s_sig, terminal):
        """Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]"""
        objetivo = r if terminal else r + self.gamma * self.valor_maximo(s_sig)
        idx = s + (a,)
        delta = self.alpha * (objetivo - self.q[idx])
        self.q[idx] += delta
        return abs(delta)

    # ------------------------------------------------------------------ #
    def guardar_qtabla(self, ruta="qtabla.npy", metadatos=None):
        """
        Guarda la Q-tabla del agente:
          - <ruta>.npy  : arreglo numpy (lo que usa cargar_qtabla)
          - <ruta>.json : hiperparametros y metadatos del entrenamiento
          - <ruta>.csv  : version legible, una fila por estado
        """
        base, _ = os.path.splitext(ruta)
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
        np.save(base + ".npy", self.q)

        meta = {
            "estado": self.estado,
            "forma": list(self.q.shape),
            "indices": ["x", "y", "theta(0=N,1=E,2=S,3=O)"]
                       + (["f", "l", "r"] if self.estado == "completo" else []) + ["accion"],
            "acciones": NOMBRES_ACCIONES,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon_final": self.epsilon,
            "episodios_entrenados": self.episodios_entrenados,
            "fecha": datetime.now().isoformat(timespec="seconds"),
        }
        meta.update(metadatos or {})
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)

        with open(base + ".csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            sensores = ["f", "l", "r"] if self.estado == "completo" else []
            w.writerow(["x", "y", "theta"] + sensores
                       + ["Q_GIRAR_IZQ", "Q_GIRAR_DER", "Q_AVANZAR", "mejor_accion"])
            for idx in np.ndindex(self.q.shape[:-1]):
                validas = acciones_validas(idx)
                vals = self.q[idx]
                mejor = max(validas, key=lambda a: vals[a])
                q_av = f"{vals[2]:.4f}" if 2 in validas else "N/A"
                w.writerow([idx[0], idx[1], NOMBRES_ORIENTACION[idx[2]], *idx[3:],
                            f"{vals[0]:.4f}", f"{vals[1]:.4f}", q_av, NOMBRES_ACCIONES[mejor]])
        return base + ".npy"

    def cargar_qtabla(self, ruta="qtabla.npy"):
        """
        Carga una Q-tabla entrenada (bootstrapping) y deja el agente en modo
        explotacion (epsilon = 0) listo para ejecutarse.
        """
        base, _ = os.path.splitext(ruta)
        q = np.load(base + ".npy")
        estados = {forma: nombre for nombre, forma in FORMAS_Q.items()}
        if q.shape not in estados:
            raise ValueError(f"Forma de Q-tabla invalida: {q.shape}, se esperaba una de {list(estados)}")
        self.estado = estados[q.shape]
        self.q = q.astype(np.float64)
        self.epsilon = 0.0
        if os.path.exists(base + ".json"):
            with open(base + ".json", encoding="utf-8") as fh:
                self.metadatos = json.load(fh)
            self.alpha = self.metadatos.get("alpha", self.alpha)
            self.gamma = self.metadatos.get("gamma", self.gamma)
            self.episodios_entrenados = self.metadatos.get("episodios_entrenados", 0)
        return self

"""
Entrena el agente Q-learning y guarda la Q-tabla.

Uso:
    python entrenar.py --estado completo --recompensa pistas --episodios 500000
    python entrenar.py --estado posicion --recompensa simple --salida experimentos/posicion_simple

Archivos generados en --salida:
    qtabla.npy / .csv / .json   Q-tabla (guardar_qtabla)
    entrenamiento.csv.gz        una fila por episodio (recompensa, pasos, resultado, epsilon)
    convergencia.csv            cada `--cada` episodios: cambio medio de Q, % de la tabla
                                visitada, % de estados cuya accion greedy cambio y tasa de
                                exito de la politica greedy (200 episodios)
    sistema.json                tiempo de entrenamiento, hiperparametros, hardware/software
"""
import argparse
import csv
import gzip
import json
import os
import time

import numpy as np
from tqdm import tqdm

from agente import AgenteQLearning
from ambiente import Ambiente, ESTADOS, RECOMPENSAS, TAM, avanzar_valido
from sistema import info_sistema

DIR = os.path.dirname(os.path.abspath(__file__))
SEMILLA_CONTROL = 50_000  # semillas de los puntos de control (distintas a evaluar.py)


def epsilon_lineal(ep, n_ep, eps_ini, eps_fin, frac_decaimiento):
    limite = max(1, int(n_ep * frac_decaimiento))
    if ep >= limite:
        return eps_fin
    return eps_ini - (eps_ini - eps_fin) * ep / limite


def exito_greedy(agente, estado, recompensa, n=200):
    """Tasa de exito de la politica greedy actual (sin explorar ni actualizar)."""
    amb = Ambiente(estado=estado, recompensa=recompensa)
    exitos = 0
    for i in range(n):
        s, terminado = amb.reset(seed=SEMILLA_CONTROL + i), False
        while not terminado:
            s, _, terminado, info = amb.step(agente.elegir_accion(s, explorar=False))
        exitos += info["resultado"] == "meta"
    return exitos / n


def politica_greedy(q):
    """Accion greedy de cada estado (AVANZAR enmascarado frente a una pared)."""
    q = q.copy()
    for x in range(TAM):
        for y in range(TAM):
            for t in range(4):
                if not avanzar_valido(x, y, t):
                    q[x, y, t, ..., 2] = -np.inf
    return np.argmax(q, axis=-1)


def entrenar(episodios=500_000, alpha=0.02, gamma=0.99, eps_ini=1.0, eps_fin=0.05,
             frac_decaimiento=0.7, seed=42, salida=os.path.join(DIR, "agente_final"), estado="completo", recompensa="pistas",
             cada=10_000, progreso=True):
    amb = Ambiente(seed=seed, estado=estado, recompensa=recompensa)
    agente = AgenteQLearning(alpha=alpha, gamma=gamma, epsilon=eps_ini, seed=seed + 1, estado=estado)
    registros, convergencia = [], []
    suma_delta, n_updates = 0.0, 0
    t_control = 0.0
    politica_ant = politica_greedy(agente.q)

    t0 = time.perf_counter()
    for ep in tqdm(range(episodios), desc=f"{estado}/{recompensa}", mininterval=1.0,
                   disable=not progreso):
        agente.epsilon = epsilon_lineal(ep, episodios, eps_ini, eps_fin, frac_decaimiento)
        s = amb.reset()
        total, terminado, info = 0.0, False, {}
        while not terminado:
            a = agente.elegir_accion(s, explorar=True)
            s_sig, r, terminado, info = amb.step(a)
            # El timeout es truncamiento, no un estado terminal real: se hace bootstrap
            terminal_real = info["resultado"] in ("meta", "choque")
            suma_delta += agente.actualizar(s, a, r, s_sig, terminal_real)
            n_updates += 1
            s = s_sig
            total += r
        registros.append((ep, round(total, 2), amb.pasos, info["resultado"], round(agente.epsilon, 4)))

        if (ep + 1) % cada == 0:  # punto de control (su tiempo no cuenta como entrenamiento)
            tc = time.perf_counter()
            visitados = np.any(agente.q != 0, axis=-1)
            politica = politica_greedy(agente.q)
            cambio_pol = float(np.mean((politica != politica_ant)[visitados])) if visitados.any() else 0.0
            politica_ant = politica
            convergencia.append((ep + 1, suma_delta / max(1, n_updates), round(float(visitados.mean()), 4),
                                 round(cambio_pol, 4), exito_greedy(agente, estado, recompensa),
                                 round(agente.epsilon, 4)))
            suma_delta, n_updates = 0.0, 0
            t_control += time.perf_counter() - tc
    duracion = time.perf_counter() - t0 - t_control
    agente.episodios_entrenados = episodios

    os.makedirs(salida, exist_ok=True)
    with gzip.open(os.path.join(salida, "entrenamiento.csv.gz"), "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["episodio", "recompensa", "pasos", "resultado", "epsilon"])
        w.writerows(registros)
    with open(os.path.join(salida, "convergencia.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["episodio", "cambio_medio_q", "fraccion_estados_visitados", "cambio_politica",
                    "exito_greedy", "epsilon"])
        w.writerows(convergencia)

    pasos_totales = sum(r[2] for r in registros)
    resumen = {
        "estado": estado, "recompensa": recompensa,
        "episodios": episodios, "pasos_totales": pasos_totales,
        "tiempo_entrenamiento_s": round(duracion, 2),
        "pasos_por_segundo": round(pasos_totales / duracion),
        "hiperparametros": {"alpha": alpha, "gamma": gamma, "epsilon_inicial": eps_ini,
                            "epsilon_final": eps_fin, "fraccion_decaimiento_epsilon": frac_decaimiento,
                            "seed": seed},
        "sistema": info_sistema(),
    }
    with open(os.path.join(salida, "sistema.json"), "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)

    ruta_q = agente.guardar_qtabla(os.path.join(salida, "qtabla.npy"),
                                   metadatos={"recompensa": recompensa,
                                              "tiempo_entrenamiento_s": round(duracion, 2), "seed": seed})
    return agente, resumen, ruta_q


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--estado", choices=ESTADOS, default="completo")
    p.add_argument("--recompensa", choices=RECOMPENSAS, default="pistas")
    p.add_argument("--episodios", type=int, default=500_000)
    p.add_argument("--alpha", type=float, default=0.02)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eps-ini", type=float, default=1.0)
    p.add_argument("--eps-fin", type=float, default=0.05)
    p.add_argument("--frac-decaimiento", type=float, default=0.7,
                   help="fraccion de episodios en la que epsilon baja linealmente")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cada", type=int, default=10_000, help="episodios entre puntos de control")
    p.add_argument("--salida", default=os.path.join(DIR, "agente_final"))
    a = p.parse_args()

    _, resumen, ruta_q = entrenar(a.episodios, a.alpha, a.gamma, a.eps_ini, a.eps_fin, a.frac_decaimiento,
                                  a.seed, a.salida, a.estado, a.recompensa, a.cada)
    print(f"\nEntrenamiento terminado en {resumen['tiempo_entrenamiento_s']} s "
          f"({resumen['pasos_totales']} pasos, {resumen['pasos_por_segundo']} pasos/s)")
    print(f"Q-tabla guardada en: {ruta_q}")


if __name__ == "__main__":
    main()

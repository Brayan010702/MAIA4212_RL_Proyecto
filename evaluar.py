"""
Evalua un agente entrenado (cargando su Q-tabla) frente a una politica aleatoria.
La representacion de estado se deduce de la forma de la Q-tabla.

Uso:
    python evaluar.py --qtabla qtabla.npy --episodios 1000
"""
import argparse
import collections
import json
import os
import random

from agente import AgenteQLearning
from ambiente import Ambiente, acciones_validas, NOMBRES_ACCIONES

DIR = os.path.dirname(os.path.abspath(__file__))
SEMILLA_BASE = 10_000  # semillas distintas a las del entrenamiento


def evaluar(politica, n=1000, estado="completo", recompensa="pistas"):
    """Corre n episodios (semillas fijas) y resume los resultados."""
    amb = Ambiente(estado=estado, recompensa=recompensa)
    resultados, tipos, acciones = collections.Counter(), collections.Counter(), collections.Counter()
    pasos_exito, recompensas, bucles = [], [], 0
    for i in range(n):
        s, terminado, total = amb.reset(seed=SEMILLA_BASE + i), False, 0.0
        poses = collections.Counter()
        while not terminado:
            a = politica(s)
            acciones[NOMBRES_ACCIONES[a]] += 1
            poses[(amb.x, amb.y, amb.theta)] += 1
            s, r, terminado, info = amb.step(a)
            total += r
        resultados[info["resultado"]] += 1
        if info["tipo_choque"]:
            tipos[info["tipo_choque"]] += 1
        if info["resultado"] == "meta":
            pasos_exito.append(amb.pasos)
        recompensas.append(total)
        bucles += max(poses.values()) >= 4
    total_acc = sum(acciones.values())
    return {
        "episodios": n,
        "tasa_exito": resultados["meta"] / n,
        "tasa_choque": resultados["choque"] / n,
        "tasa_timeout": resultados["timeout"] / n,
        "recompensa_promedio": sum(recompensas) / n,
        "pasos_promedio_exitos": sum(pasos_exito) / len(pasos_exito) if pasos_exito else None,
        "tipos_choque": dict(tipos),
        "proporcion_giros": 1 - acciones["AVANZAR"] / total_acc,
        "episodios_con_bucle": bucles,
    }


def evaluar_qtabla(ruta, n=1000):
    agente = AgenteQLearning(seed=0).cargar_qtabla(ruta)
    recompensa = agente.metadatos.get("recompensa", "pistas")
    return evaluar(lambda s: agente.elegir_accion(s, explorar=False), n, agente.estado, recompensa)


def evaluar_aleatoria(n=1000):
    rng = random.Random(0)
    return evaluar(lambda s: rng.choice(acciones_validas(s)), n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qtabla", default=os.path.join(DIR, "agente_final", "qtabla.npy"))
    p.add_argument("--episodios", type=int, default=1000)
    p.add_argument("--salida", default=None, help="JSON de salida (opcional)")
    args = p.parse_args()

    res = {"entrenado": evaluar_qtabla(args.qtabla, args.episodios),
           "aleatorio": evaluar_aleatoria(args.episodios)}
    if args.salida:
        with open(args.salida, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, ensure_ascii=False)
    for nombre, r in res.items():
        pe = f"{r['pasos_promedio_exitos']:.1f}" if r["pasos_promedio_exitos"] else "-"
        print(f"{nombre:10s} exito {r['tasa_exito']:.1%} | choque {r['tasa_choque']:.1%} | "
              f"timeout {r['tasa_timeout']:.1%} | pasos (exitos) {pe} | giros {r['proporcion_giros']:.1%}"
              f" | tipos de choque {r['tipos_choque']}")


if __name__ == "__main__":
    main()

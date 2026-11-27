"""
Genera un video (MP4 y GIF) del agente entrenado ejecutandose en el ambiente.
Carga la Q-tabla con cargar_qtabla() y ejecuta la politica greedy.

Uso:
    python video.py --qtabla qtabla.npy --episodios 6 --seed-inicial 10000 --fps 4
"""
import argparse
import os

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

from agente import AgenteQLearning
from ambiente import Ambiente, TAM, META, NOMBRES_ACCIONES, NOMBRES_ORIENTACION

DIR = os.path.dirname(os.path.abspath(__file__))
# Vertices del triangulo (en coordenadas de dibujo, y hacia arriba) para N, E, S, O
_PUNTA = {0: (0, 0.38), 1: (0.38, 0), 2: (0, -0.38), 3: (-0.38, 0)}


def _triangulo(cx, cy, theta):
    px, py = _PUNTA[theta]
    # base perpendicular a la punta
    bx, by = -py * 0.75, px * 0.75
    return [(cx + px, cy + py), (cx - px * 0.7 + bx, cy - py * 0.7 + by),
            (cx - px * 0.7 - bx, cy - py * 0.7 - by)]


def dibujar(ax, amb, titulo, subtitulo, estado_final=None):
    ax.clear()
    ax.set_xlim(0, TAM)
    ax.set_ylim(0, TAM)
    ax.set_aspect("equal")
    ax.set_xticks(range(TAM + 1))
    ax.set_yticks(range(TAM + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.grid(color="#b0b0b0", linewidth=0.8)

    def centro(x, y):  # fila x, columna y -> coordenadas de dibujo
        return y + 0.5, TAM - 1 - x + 0.5

    gx, gy = centro(*META)
    ax.add_patch(Rectangle((gx - 0.5, gy - 0.5), 1, 1, color="#7ed957"))
    for ox, oy in amb.obstaculos:
        cx, cy = centro(ox, oy)
        ax.add_patch(Circle((cx, cy), 0.32, color="#2b3cff"))
    cx, cy = centro(amb.x, amb.y)
    color = {"choque": "#d62728", "meta": "#1a7f37"}.get(estado_final, "black")
    ax.add_patch(Polygon(_triangulo(cx, cy, amb.theta), closed=True, color=color, zorder=5))
    for i in range(TAM):  # etiquetas de filas/columnas
        ax.text(-0.25, TAM - 1 - i + 0.5, str(i), ha="center", va="center", fontsize=8)
        ax.text(i + 0.5, TAM + 0.2, str(i), ha="center", va="center", fontsize=8)
    ax.set_title(titulo, fontsize=11, pad=16)
    ax.text(TAM / 2, -0.45, subtitulo, ha="center", va="center", fontsize=9)


def texto_estado(s):
    base = f"s=({s[0]},{s[1]},{NOMBRES_ORIENTACION[s[2]]}"
    return base + (f",f={s[3]},l={s[4]},r={s[5]})" if len(s) == 6 else ")")


def generar(qtabla, episodios, seed_inicial, fps, salida):
    agente = AgenteQLearning(seed=0).cargar_qtabla(qtabla)
    amb = Ambiente(estado=agente.estado, recompensa=agente.metadatos.get("recompensa", "pistas"))
    fig, ax = plt.subplots(figsize=(5.2, 5.6), dpi=110)
    frames, resumen = [], []

    def capturar(rep=1):
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.extend([img] * rep)

    for k in range(episodios):
        seed = seed_inicial + k
        s = amb.reset(seed=seed)
        total, terminado, info = 0.0, False, {"resultado": None}
        dibujar(ax, amb, f"Episodio {k + 1}/{episodios} (semilla {seed}) - inicio",
                f"Estado {texto_estado(s)}")
        capturar(rep=fps)
        while not terminado:
            a = agente.elegir_accion(s, explorar=False)
            s, r, terminado, info = amb.step(a)
            total += r
            fin = info["resultado"] if terminado else None
            etiqueta = {"meta": "  >> META", "choque": "  >> CHOQUE", "timeout": "  >> TIMEOUT"}.get(fin, "")
            dibujar(ax, amb,
                    f"Episodio {k + 1}/{episodios} - paso {amb.pasos}: {NOMBRES_ACCIONES[a]}{etiqueta}",
                    f"{texto_estado(s)}   r={r:+.0f}   total={total:+.0f}", estado_final=fin)
            capturar(rep=2 * fps if terminado else 1)
        resumen.append((seed, info["resultado"], amb.pasos, total))
    plt.close(fig)

    os.makedirs(salida, exist_ok=True)
    mp4 = os.path.join(salida, "agente.mp4")
    gif = os.path.join(salida, "agente.gif")
    imageio.mimsave(mp4, frames, fps=fps, macro_block_size=1)
    imageio.mimsave(gif, frames, duration=1000 / fps, loop=0)
    return mp4, gif, resumen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qtabla", default=os.path.join(DIR, "agente_final", "qtabla.npy"))
    p.add_argument("--episodios", type=int, default=6)
    p.add_argument("--seed-inicial", type=int, default=10_000)
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--salida", default=os.path.join(DIR, "video"))
    args = p.parse_args()
    mp4, gif, resumen = generar(args.qtabla, args.episodios, args.seed_inicial, args.fps, args.salida)
    for seed, res, pasos, total in resumen:
        print(f"semilla {seed}: {res} en {pasos} pasos, recompensa {total:+.0f}")
    print(f"Video: {mp4}\nGIF:   {gif}")


if __name__ == "__main__":
    main()

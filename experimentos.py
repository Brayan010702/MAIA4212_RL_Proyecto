"""
Compara representaciones de estado y esquemas de recompensa (feedback de la Entrega 1):

    estado:     completo = (x, y, theta, f, l, r)   |  posicion = (x, y, theta)
    recompensa: pistas   = Entrega 1 (+100, -100, +1 acercarse, -2 alejarse, -1 girar)
                simple   = +100 meta, -100 choque, -1 cualquier otro paso

Cada combinacion se entrena con 3 semillas (mismos hiperparametros) y cada Q-tabla se
evalua en 1000 episodios. Las corridas van en paralelo, por eso sus tiempos no se usan
en el informe (el tiempo reportado es el del agente final, entrenado solo con entrenar.py).

Uso:
    python experimentos.py      # -> resultados/experimentos.csv y resultados/experimentos_resumen.csv
"""
import csv
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor

DIR = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(DIR, "experimentos")
CONFIGS = [("completo", "pistas"), ("completo", "simple"), ("posicion", "pistas"), ("posicion", "simple")]
SEMILLAS = [42, 7, 123]


def correr(args):
    from entrenar import entrenar
    from evaluar import evaluar_qtabla

    estado, recompensa, seed = args
    salida = os.path.join(EXP, f"{estado}_{recompensa}_s{seed}")
    _, _, ruta_q = entrenar(salida=salida, estado=estado, recompensa=recompensa, seed=seed, progreso=False)
    ev = evaluar_qtabla(ruta_q)
    with open(os.path.join(salida, "evaluacion.json"), "w", encoding="utf-8") as fh:
        json.dump(ev, fh, indent=2, ensure_ascii=False)
    return {"estado": estado, "recompensa": recompensa, "seed": seed,
            "tasa_exito": round(ev["tasa_exito"], 3), "tasa_choque": round(ev["tasa_choque"], 3),
            "tasa_timeout": round(ev["tasa_timeout"], 3),
            "pasos_promedio_exitos": round(ev["pasos_promedio_exitos"] or 0, 1),
            "proporcion_giros": round(ev["proporcion_giros"], 3),
            "choques_avanzo_contra_obstaculo": ev["tipos_choque"].get("avanzo_contra_obstaculo", 0)}


def main():
    from evaluar import evaluar_aleatoria

    trabajos = [(e, r, s) for e, r in CONFIGS for s in SEMILLAS]
    with ProcessPoolExecutor(max_workers=min(len(trabajos), os.cpu_count() or 1)) as ex:
        filas = list(ex.map(correr, trabajos))

    os.makedirs(os.path.join(DIR, "resultados"), exist_ok=True)
    with open(os.path.join(DIR, "resultados", "experimentos.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    resumen = []
    for e, r in CONFIGS:
        g = [f for f in filas if f["estado"] == e and f["recompensa"] == r]
        ex_ = [f["tasa_exito"] for f in g]
        resumen.append({"estado": e, "recompensa": r,
                        "exito_media": round(statistics.mean(ex_), 3),
                        "exito_desv": round(statistics.stdev(ex_), 3),
                        "exito_min": min(ex_), "exito_max": max(ex_),
                        "pasos_exitos_media": round(statistics.mean(f["pasos_promedio_exitos"] for f in g), 1),
                        "giros_media": round(statistics.mean(f["proporcion_giros"] for f in g), 3),
                        "choques_avanzo_media": round(statistics.mean(
                            f["choques_avanzo_contra_obstaculo"] for f in g), 1)})
    al = evaluar_aleatoria()
    resumen.append({"estado": "aleatoria", "recompensa": "-", "exito_media": round(al["tasa_exito"], 3),
                    "exito_desv": 0, "exito_min": al["tasa_exito"], "exito_max": al["tasa_exito"],
                    "pasos_exitos_media": round(al["pasos_promedio_exitos"] or 0, 1),
                    "giros_media": round(al["proporcion_giros"], 3),
                    "choques_avanzo_media": al["tipos_choque"].get("avanzo_contra_obstaculo", 0)})
    with open(os.path.join(DIR, "resultados", "experimentos_resumen.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(resumen[0]))
        w.writeheader()
        w.writerows(resumen)
    for f in resumen:
        print(f)
    mejor = max(resumen[:-1], key=lambda f: f["exito_media"])
    print(f"Mejor configuracion: estado={mejor['estado']} recompensa={mejor['recompensa']}")


if __name__ == "__main__":
    main()

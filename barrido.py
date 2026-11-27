"""
Barrido de hiperparametros: entrena varias configuraciones en paralelo y evalua
cada Q-tabla con la politica greedy (1000 episodios, mismas semillas de evaluar.py).
Usa el estado completo y la recompensa con pistas (propuesta de la Entrega 1).

Uso:
    python barrido.py            # escribe resultados/barrido_hiperparametros.csv
Nota: los tiempos de este barrido se miden con varios procesos en paralelo, por lo que
son mayores que los de un entrenamiento aislado (ver resultados/sistema.json).
"""
import csv
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

DIR = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(DIR, "resultados", "barrido")

# (nombre, episodios, alpha, gamma)
CONFIGS = [
    ("base_g0.95", 100_000, 0.10, 0.95),
    ("g0.90", 100_000, 0.10, 0.90),
    ("g0.99", 100_000, 0.10, 0.99),
    ("a0.20", 100_000, 0.20, 0.95),
    ("300k_a0.05_g0.95", 300_000, 0.05, 0.95),
    ("300k_a0.05_g0.99", 300_000, 0.05, 0.99),
    ("500k_a0.02_g0.99", 500_000, 0.02, 0.99),
    ("500k_a0.05_g0.995", 500_000, 0.05, 0.995),
    ("1M_a0.05_g0.99", 1_000_000, 0.05, 0.99),
]


def correr(cfg):
    from entrenar import entrenar
    from evaluar import evaluar

    nombre, episodios, alpha, gamma = cfg
    agente, resumen, _ = entrenar(episodios, alpha, gamma, 1.0, 0.05, 0.7, 42,
                                  os.path.join(SALIDA, nombre), progreso=False, cada=episodios)
    r = evaluar(lambda s: agente.elegir_accion(s, explorar=False), 1000)
    return {
        "config": nombre, "episodios": episodios, "alpha": alpha, "gamma": gamma,
        "tiempo_s_paralelo": resumen["tiempo_entrenamiento_s"],
        "tasa_exito": round(r["tasa_exito"], 3), "tasa_choque": round(r["tasa_choque"], 3),
        "tasa_timeout": round(r["tasa_timeout"], 3),
        "pasos_promedio_exitos": round(r["pasos_promedio_exitos"] or 0, 1),
        "proporcion_giros": round(r["proporcion_giros"], 3),
        "episodios_con_bucle": r["episodios_con_bucle"],
    }


def main():
    os.makedirs(SALIDA, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(len(CONFIGS), os.cpu_count() or 1)) as ex:
        filas = list(ex.map(correr, CONFIGS))
    shutil.rmtree(SALIDA, ignore_errors=True)  # solo se conserva el resumen
    ruta = os.path.join(DIR, "resultados", "barrido_hiperparametros.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    for f in filas:
        print(f)
    print(f"Guardado en {ruta}")


if __name__ == "__main__":
    main()

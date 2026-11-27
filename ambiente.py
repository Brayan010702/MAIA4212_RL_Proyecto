"""
Ambiente dinamico 8x8 con obstaculos moviles (Proyecto RL - MAIA4212).

Convenciones (iguales a la Entrega 1):
  - Celda (x, y): x = fila (0 arriba, 7 abajo), y = columna (0 izquierda, 7 derecha).
  - Orientacion theta: 0=N, 1=E, 2=S, 3=O.
  - Estado observado s = (x, y, theta, f, l, r), con f/l/r = 1 si hay un obstaculo
    en la celda de enfrente / izquierda / derecha del agente.
  - Acciones: 0=GIRAR_IZQ, 1=GIRAR_DER, 2=AVANZAR.
"""
import random

TAM = 8
INICIO = (0, 0)
ORIENTACION_INICIAL = 2  # Sur
META = (7, 7)
N_OBSTACULOS = 5
MAX_PASOS = 200

GIRAR_IZQ, GIRAR_DER, AVANZAR = 0, 1, 2
NOMBRES_ACCIONES = ["GIRAR_IZQ", "GIRAR_DER", "AVANZAR"]
NOMBRES_ORIENTACION = ["N", "E", "S", "O"]
# Desplazamiento (dx, dy) para cada orientacion N, E, S, O
DIRECCIONES = [(-1, 0), (0, 1), (1, 0), (0, -1)]

# Recompensas (Entrega 1)
R_META = 100.0
R_CHOQUE = -100.0
R_ACERCARSE = 1.0
R_ALEJARSE = -2.0
R_GIRAR = -1.0
R_PASO = -1.0  # recompensa "simple": cualquier paso que no termina el episodio

# Representaciones de estado y esquemas de recompensa que se comparan
ESTADOS = ("completo", "posicion")    # (x,y,theta,f,l,r)  vs  (x,y,theta)
RECOMPENSAS = ("pistas", "simple")    # Entrega 1 (con pistas de distancia)  vs  +100/-100/-1


def dentro(x, y):
    return 0 <= x < TAM and 0 <= y < TAM


def distancia_meta(x, y):
    return (META[0] - x) + (META[1] - y)


def avanzar_valido(x, y, theta):
    """AVANZAR no aplica si el agente mira hacia una pared."""
    dx, dy = DIRECCIONES[theta]
    return dentro(x + dx, y + dy)


def acciones_validas(s):
    """Acciones aplicables en el estado s = (x, y, theta, f, l, r)."""
    x, y, theta = s[0], s[1], s[2]
    if avanzar_valido(x, y, theta):
        return (GIRAR_IZQ, GIRAR_DER, AVANZAR)
    return (GIRAR_IZQ, GIRAR_DER)


class Ambiente:
    def __init__(self, seed=None, estado="completo", recompensa="pistas",
                 n_obstaculos=N_OBSTACULOS, max_pasos=MAX_PASOS):
        assert estado in ESTADOS and recompensa in RECOMPENSAS
        self.estado = estado
        self.recompensa = recompensa
        self.rng = random.Random(seed)
        self.n_obstaculos = n_obstaculos
        self.max_pasos = max_pasos
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.x, self.y = INICIO
        self.theta = ORIENTACION_INICIAL
        self.pasos = 0
        self.terminado = False
        libres = [(i, j) for i in range(TAM) for j in range(TAM)
                  if (i, j) not in (INICIO, META)]
        self.obstaculos = self.rng.sample(libres, self.n_obstaculos)
        return self.observar()

    # ------------------------------------------------------------------ #
    def _hay_obstaculo(self, x, y):
        return (x, y) in self.obstaculos

    def observar(self):
        """Devuelve s = (x, y, theta, f, l, r), o (x, y, theta) si estado="posicion"."""
        x, y, t = self.x, self.y, self.theta
        if self.estado == "posicion":
            return (x, y, t)
        sensores = []
        for rel in (0, -1, 1):  # frente, izquierda, derecha
            dx, dy = DIRECCIONES[(t + rel) % 4]
            sensores.append(1 if self._hay_obstaculo(x + dx, y + dy) else 0)
        f, l, r = sensores
        return (x, y, t, f, l, r)

    # ------------------------------------------------------------------ #
    def _mover_obstaculos(self):
        """Cada obstaculo se queda o se mueve a una celda vecina libre (no la meta)."""
        nuevos = list(self.obstaculos)
        for i, (ox, oy) in enumerate(self.obstaculos):
            opciones = [(ox, oy)]
            for dx, dy in DIRECCIONES:
                nx, ny = ox + dx, oy + dy
                if not dentro(nx, ny) or (nx, ny) == META:
                    continue
                if (nx, ny) in nuevos:  # ocupada por otro obstaculo
                    continue
                opciones.append((nx, ny))
            nuevos[i] = self.rng.choice(opciones)
        return nuevos

    def step(self, accion):
        """
        Ejecuta un paso. El agente y los obstaculos se mueven al mismo tiempo.
        Devuelve (s', recompensa, terminado, info). info["resultado"] es
        "meta", "choque", "timeout" o None; info["tipo_choque"] describe el choque.
        """
        if self.terminado:
            raise RuntimeError("El episodio ya termino; llame reset().")

        ax0, ay0 = self.x, self.y
        nx, ny, nt = ax0, ay0, self.theta
        if accion == GIRAR_IZQ:
            nt = (self.theta - 1) % 4
        elif accion == GIRAR_DER:
            nt = (self.theta + 1) % 4
        elif accion == AVANZAR:
            if not avanzar_valido(ax0, ay0, self.theta):
                raise ValueError("AVANZAR no aplica: el agente mira hacia una pared.")
            dx, dy = DIRECCIONES[self.theta]
            nx, ny = ax0 + dx, ay0 + dy
        else:
            raise ValueError(f"Accion invalida: {accion}")

        obs_viejos = self.obstaculos
        obs_nuevos = self._mover_obstaculos()

        # Choque: misma celda despues del paso, o intercambio de celdas (se cruzan)
        choque = (nx, ny) in obs_nuevos
        cruce = any(obs_viejos[i] == (nx, ny) and obs_nuevos[i] == (ax0, ay0)
                    for i in range(len(obs_viejos))) and (nx, ny) != (ax0, ay0)
        tipo_choque = None
        if choque or cruce:
            if accion != AVANZAR:
                tipo_choque = "obstaculo_entro"        # el agente giro y lo alcanzaron
            elif (nx, ny) in obs_viejos:
                tipo_choque = "avanzo_contra_obstaculo"  # habia obstaculo enfrente (f=1)
            else:
                tipo_choque = "colision_simultanea"    # ambos entraron a la misma celda

        self.x, self.y, self.theta = nx, ny, nt
        self.obstaculos = obs_nuevos
        self.pasos += 1

        info = {"resultado": None, "tipo_choque": None, "accion": NOMBRES_ACCIONES[accion]}
        if tipo_choque is not None:
            recompensa = R_CHOQUE
            self.terminado = True
            info["resultado"] = "choque"
            info["tipo_choque"] = tipo_choque
        elif (nx, ny) == META:
            recompensa = R_META
            self.terminado = True
            info["resultado"] = "meta"
        elif self.recompensa == "simple":
            recompensa = R_PASO
        elif accion == AVANZAR:
            if distancia_meta(nx, ny) < distancia_meta(ax0, ay0):
                recompensa = R_ACERCARSE
            else:
                recompensa = R_ALEJARSE
        else:
            recompensa = R_GIRAR

        # Truncamiento (cambio respecto a la Entrega 1): evita episodios infinitos
        if not self.terminado and self.pasos >= self.max_pasos:
            self.terminado = True
            info["resultado"] = "timeout"

        return self.observar(), recompensa, self.terminado, info

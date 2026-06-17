# -*- coding: utf-8 -*-
"""
Simulacion de tarea de farming (recoleccion agricola) con el modelo RAOI.

En la tarea de farming el enjambre debe recolectar objetos distribuidos en
franjas a ambos lados de parcelas agricolas (segmentos horizontales dentro
del area) y depositarlos en el nest. No existe un objectbox fijo: los objetos
estan repartidos en el escenario segun la geometria de las parcelas.

Parcelas:
  Segmentos horizontales de longitud fija (FARMING_PLOT_LENGTH), distribuidos
  en pares simetricos respecto al centro del area con separacion constante
  (FARMING_PLOT_SEPARATION centro a centro). El numero maximo de parcelas que
  caben se calcula automaticamente y se valida al inicio de run().

Line-of-sight:
  Un robot no puede detectar un objeto si alguna parcela intersecta
  fisicamente el segmento robot -> objeto. La verificacion usa interseccion
  de segmentos 2D simplificada (O(n_plots) por robot por iteracion).

Loop de simulacion:
  Termina al completar la tarea (todos los objetos entregados) o al agotar max_iter.
  Al finalizar reporta objetos entregados y los que quedaron pendientes.

Obstaculos:
  Las parcelas actuan como barreras de repulsion virtual — los robots las
  esquivan con la misma mecanica que las paredes del area.

Logica de influencia (Opcion A — encauzada por RAOI):
  - Sin objeto: influencia hacia el objeto visible disponible mas cercano.
  - Con objeto: influencia hacia el nest (siempre visible).

Referencia:
  Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
  based on repulsion, attraction and influence. Autonomous Robots.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autonoma de Nuevo Leon
"""

import math
import random
import time
from typing import Optional, Callable

import numpy as np
from tqdm import tqdm

from . import config
from . import metrics as mtr
from . import visualization as viz
from .behavior import (
    wrap_angle,
    repulsion_vector,
    combined_direction,
    detect_neighbors,
    select_voltage,
)
from .dynamics import DynamicsConstants, integrate_robot
from .environment import detect_walls, detect_plots


# ============================================================================
# Utilidades internas
# ============================================================================

def _compute_max_plots(
    area_limits:    float,
    separation:     float,
    strip_width:    float,
    plot_repulsion: float,
    margin_y:       float,
) -> int:
    """
    Calcula el numero maximo de parcelas que caben en el area.

    El bloque de n parcelas es (n-1)*separation + 2*(strip_width+plot_repulsion)
    y debe ser <= (area_limits - 2*margin_y).

    Args:
        area_limits:    Lado del area cuadrada (m).
        separation:     Distancia centro a centro entre parcelas (m).
        strip_width:    Ancho de franja de objetos a cada lado (m).
        plot_repulsion: Radio de repulsion de parcelas (m).
        margin_y:       Margen en Y en cada extremo (m).

    Returns:
        Numero maximo de parcelas.
    """
    disponible = area_limits - 2.0 * margin_y
    n = 1
    while True:
        bloque = (n - 1) * separation + 2.0 * (strip_width + plot_repulsion)
        if bloque > disponible:
            return max(1, n - 1)
        n += 1


def _build_plots_symmetric(
    n_plots:      int,
    plot_length:  float,
    area_limits:  float,
    separation:   float,
) -> list:
    """
    Genera segmentos de parcela simetricos desde el centro del area.

    Con n_plots par: pares simetricos alrededor de y=area/2.
    Con n_plots impar: parcela central + pares hacia afuera.
    El segmento se centra en X dejando pasillos laterales iguales.

    Args:
        n_plots:      Numero de parcelas.
        plot_length:  Longitud de cada segmento (m).
        area_limits:  Lado del area cuadrada (m).
        separation:   Distancia centro a centro entre parcelas (m).

    Returns:
        Lista de dicts {'x0', 'x1', 'y'} ordenados de menor a mayor y.
    """
    center_y = area_limits / 2.0
    x0 = (area_limits - plot_length) / 2.0
    x1 = x0 + plot_length

    ys = []
    if n_plots % 2 == 1:
        ys.append(center_y)
        for k in range(1, n_plots // 2 + 1):
            ys.append(center_y + k * separation)
            ys.append(center_y - k * separation)
    else:
        for k in range(1, n_plots // 2 + 1):
            offset = (k - 0.5) * separation
            ys.append(center_y + offset)
            ys.append(center_y - offset)

    ys.sort()
    return [{"x0": x0, "x1": x1, "y": y} for y in ys]


def _segment_blocked_by_plots(
    robot_pos:  np.ndarray,
    target_pos: np.ndarray,
    plots:      list,
) -> bool:
    """
    Verifica si alguna parcela intersecta la linea robot -> objetivo.

    Dado que las parcelas son horizontales (y constante), la interseccion
    se resuelve analiticamente en O(1) por parcela:
      t = (y_plot - robot.y) / (obj.y - robot.y)
      x_cross = robot.x + t * (obj.x - robot.x)
      Bloqueado si t in (0,1) y x_cross in [x0, x1].

    Args:
        robot_pos:  Posicion [x, y] del robot (m).
        target_pos: Posicion [x, y] del objetivo (m).
        plots:      Lista de dicts {'x0', 'x1', 'y'}.

    Returns:
        True si alguna parcela bloquea la linea de vision.
    """
    rx, ry = float(robot_pos[0]), float(robot_pos[1])
    tx, ty = float(target_pos[0]), float(target_pos[1])
    dy     = ty - ry

    if abs(dy) < 1e-9:
        return False   # misma Y, ningun segmento horizontal bloquea

    for plot in plots:
        yp = float(plot["y"])
        if (ry < yp < ty) or (ty < yp < ry):
            t       = (yp - ry) / dy
            x_cross = rx + t * (tx - rx)
            if float(plot["x0"]) <= x_cross <= float(plot["x1"]):
                return True

    return False


def _detect_influence_farming(
    robot_pos:      np.ndarray,
    robot_theta:    float,
    target_pos:     np.ndarray,
    target_radius:  float,
    fov_influence:  float,
    n_repulsion:    int,
    n_walls:        int,
    stimulus_radius: float = 0.0,
) -> tuple[float, float, int]:
    """
    Detecta si el robot percibe un objetivo (objeto, corredor o nest).

    La influencia se suprime solo si hay vecinos robots en zona de repulsion
    o paredes detectadas. Las parcelas NO suprimen la influencia: actuan como
    fuente repulsiva en el vector R, y la influencia I debe mantener la
    direccion de navegacion mientras el robot las esquiva.

    La deteccion usa el modelo ri + rs: el robot detecta el objetivo cuando
    su zona sensorial (r_I = target_radius) intersecta el radio fisico del
    objetivo (r_s = stimulus_radius). Con stimulus_radius=0 comportamiento original.

    Args:
        robot_pos:       Posicion [x, y] del robot (m).
        robot_theta:     Orientacion del robot (rad).
        target_pos:      Posicion [x, y] del objetivo.
        target_radius:   Radio sensorial del robot r_I hacia el objetivo (m).
        fov_influence:   Campo de vision de influencia (rad).
        n_repulsion:     Numero de vecinos robots en zona R (suprime influencia).
        n_walls:         Paredes detectadas (suprime influencia).
        stimulus_radius: Radio fisico del objetivo r_s (m). Default 0.

    Returns:
        distance : Distancia real al objetivo (m).
        angle    : Angulo hacia el objetivo (rad).
        detected : 1 si detectado, 0 si no.
    """
    dx       = float(target_pos[0]) - robot_pos[0]
    dy       = float(target_pos[1]) - robot_pos[1]
    distance = math.sqrt(dx ** 2 + dy ** 2)
    angle    = wrap_angle(math.atan2(dy, dx))

    beta   = wrap_angle(angle - robot_theta)
    gamma  = wrap_angle(robot_theta - angle)
    i_diff = min(beta, gamma)

    effective_range = target_radius + stimulus_radius
    detected = 0
    if (i_diff < fov_influence / 2
            and distance <= effective_range
            and n_repulsion == 0 and n_walls == 0):
        detected = 1

    return distance, angle, detected


def _nearest_plot_with_objects(
    robot_pos:   np.ndarray,
    plots:       list,
    objects_pos: np.ndarray,
    obv:         np.ndarray,
) -> tuple[int, float]:
    """
    Identifica la parcela mas cercana al robot que aun tiene objetos disponibles.

    Recorre todas las parcelas con al menos un objeto disponible (obv==1) y
    devuelve el indice de la mas cercana medida por distancia del robot al
    centro del segmento. Analogo a elegir el objectbox mas cercano en foraging.

    Args:
        robot_pos:   Posicion [x, y] del robot (m).
        plots:       Lista de dicts {'x0', 'x1', 'y'}.
        objects_pos: Posiciones de todos los objetos, shape (O, 2).
        obv:         Disponibilidad de objetos, shape (O,). 1=disponible.

    Returns:
        plot_idx : Indice de la parcela mas cercana con objetos (-1 si ninguna).
        dist     : Distancia al centro de esa parcela (inf si ninguna).
    """
    best_idx  = -1
    best_dist = math.inf

    for p_idx, plot in enumerate(plots):
        # Verificar si esta parcela tiene al menos un objeto disponible
        cx  = (float(plot["x0"]) + float(plot["x1"])) / 2.0
        cy  = float(plot["y"])
        has = False
        for o in range(len(obv)):
            if obv[o] == 1:
                oy = objects_pos[o, 1]
                # Objeto pertenece a esta parcela si su Y esta en la franja
                if abs(oy - cy) < 3.0:   # holgura: strip_width + repulsion
                    has = True
                    break
        if not has:
            continue
        d = math.sqrt((robot_pos[0] - cx) ** 2 + (robot_pos[1] - cy) ** 2)
        if d < best_dist:
            best_dist = d
            best_idx  = p_idx

    return best_idx, best_dist


def _corridor_entry_point(
    plot:   dict,
    robot_y: float,
    margin: float,
    area_limits: float,
) -> np.ndarray:
    """
    Calcula el punto de entrada al corredor izquierdo de una parcela.

    El corredor izquierdo es el pasillo entre x=0 y x=plot.x0. El punto de
    entrada se coloca en x = plot.x0 - margin con la Y del robot clampada al
    rango de la franja de la parcela. Esto produce una senal de influencia
    hacia el corredor que el robot puede seguir con su FOV normal sin
    necesitar waypoints de navegacion.

    Args:
        plot:        Dict {'x0', 'x1', 'y'} de la parcela objetivo.
        robot_y:     Posicion Y actual del robot (m).
        margin:      Offset desde x0 hacia el corredor (m).
        area_limits: Lado del area cuadrada para clampeo (m).

    Returns:
        Posicion [x, y] del punto de entrada al corredor (m).
    """
    x_entry = float(plot["x0"]) - margin
    x_entry = max(margin, min(x_entry, area_limits - margin))
    y_entry = float(robot_y)   # misma Y que el robot — senal lateral pura
    return np.array([x_entry, y_entry], dtype=float)




def _spawn_objects_farming(
    n_objects:      int,
    plots:          list,
    strip_width:    float,
    plot_repulsion: float,
    area_limits:    float,
    rng:            np.random.Generator,
) -> np.ndarray:
    """
    Distribuye objetos uniformemente entre parcelas en franjas a ambos lados.

    Cada parcela recibe floor(n_objects/n_plots) objetos, con los restantes
    en las primeras parcelas. Dentro de cada parcela, mitad arriba y mitad
    abajo del segmento.

    Args:
        n_objects:      Numero total de objetos.
        plots:          Lista de dicts {'x0', 'x1', 'y'}.
        strip_width:    Ancho de la franja a cada lado (m).
        plot_repulsion: Radio de repulsion (define el margen minimo) (m).
        area_limits:    Lado del area cuadrada (m).
        rng:            Generador NumPy para reproducibilidad.

    Returns:
        Posiciones de objetos, shape (n_objects, 2).
    """
    n_plots = len(plots)
    margin  = plot_repulsion + 0.1
    base    = n_objects // n_plots
    extra   = n_objects  % n_plots

    positions = []
    for p_idx, plot in enumerate(plots):
        n_here  = base + (1 if p_idx < extra else 0)
        x0, x1  = plot["x0"], plot["x1"]
        yp      = plot["y"]

        y_lo_up = yp + margin
        y_hi_up = min(yp + margin + strip_width, area_limits - margin)
        y_lo_dn = max(yp - margin - strip_width, margin)
        y_hi_dn = yp - margin

        n_up = n_here // 2
        n_dn = n_here - n_up

        for _ in range(n_up):
            positions.append([
                rng.uniform(x0, x1),
                rng.uniform(y_lo_up, max(y_lo_up + 0.1, y_hi_up)),
            ])
        for _ in range(n_dn):
            positions.append([
                rng.uniform(x0, x1),
                rng.uniform(max(y_lo_dn, margin), y_hi_dn),
            ])

    return np.array(positions, dtype=float)


def _free_zones_y(
    plots:          list,
    plot_repulsion: float,
    area_limits:    float,
) -> list:
    """
    Calcula intervalos de Y libres de parcelas para el spawn de robots.

    Solo respeta el radio de repulsion de la parcela — no la franja de objetos.

    Args:
        plots:          Lista de dicts de parcelas.
        plot_repulsion: Radio de repulsion de parcelas (m).
        area_limits:    Lado del area (m).

    Returns:
        Lista de (y_lo, y_hi) con intervalos libres en Y.
    """
    blocked = []
    margin  = plot_repulsion + 0.1
    for plot in plots:
        yp = plot["y"]
        blocked.append((yp - margin, yp + margin))

    blocked.sort(key=lambda b: b[0])
    free   = []
    y_prev = 0.0
    for lo, hi in blocked:
        if lo > y_prev + 1.0:
            free.append((y_prev, lo))
        y_prev = hi
    if y_prev < area_limits - 1.0:
        free.append((y_prev, area_limits))

    return free


# ============================================================================
# Simulacion principal
# ============================================================================

def run(
    n_objects:   int,
    n_plots:     int,
    individuals: int,
    r_r:         float,
    o_r:         float,
    a_r:         float,
    i_r:         float,
    animation:   bool,
    seed:        Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Ejecuta la simulacion de tarea de farming con el modelo RAOI.

    El loop corre siempre hasta max_iter — no termina anticipadamente aunque
    todos los objetos hayan sido entregados. Al finalizar reporta objetos
    entregados y los que quedaron pendientes sin forzar finalizacion.

    Args:
        n_objects:   Numero de objetos a recolectar.
        n_plots:     Numero de parcelas (farm rows) en el escenario.
        individuals: Numero de robots en el enjambre.
        r_r:  Radio adicional de repulsion   (m, sumado a ROBOT_BODY_RADIUS).
        o_r:  Radio adicional de orientacion (m, sumado a ROBOT_BODY_RADIUS).
        a_r:  Radio adicional de atraccion   (m, sumado a ROBOT_BODY_RADIUS).
        i_r:  Radio sensorial del robot r_I (m). Controla el alcance de
              deteccion de objetos y señal de corredor. El rango efectivo es
              i_r + r_s por target. El corredor escala como
              i_r * FARMING_CORRIDOR_RATIO. El nest_radius es independiente.
        animation: Si True, reproduce la animacion Pygame al terminar.
        seed: Semilla aleatoria. None -> usa config.SEED.
        progress_callback: f(t, max_iter) llamada al final de cada iteracion.

    Returns:
        report         : Estado del enjambre, shape (T, N, 8).
        objects_report : Posiciones de objetos, shape (T, O, 2).
        metrics        : Dict de metricas f1-f6.
    """
    _seed = seed if seed is not None else config.SEED
    random.seed(_seed)
    np.random.seed(_seed)
    rng = np.random.default_rng(_seed)

    # ── Parametros ────────────────────────────────────────────────────────────
    area_limits    = config.FARMING_AREA_LIMITS
    weights        = config.RAOI_WEIGHTS
    fov            = config.RAOI_FOV
    voltages       = config.VOLTAGE

    r_repulsion    = config.ROBOT_BODY_RADIUS + r_r
    r_orientation  = config.ROBOT_BODY_RADIUS + o_r
    r_attraction   = config.ROBOT_BODY_RADIUS + a_r

    plot_length    = config.FARMING_PLOT_LENGTH
    plot_repulsion = config.FARMING_PLOT_REPULSION
    strip_width    = config.FARMING_STRIP_WIDTH
    separation     = config.FARMING_PLOT_SEPARATION
    margin_y       = config.FARMING_PLOT_MARGIN_Y
    nest_pos       = np.array(config.FARMING_NEST_POSITION, dtype=float)
    nest_radius    = config.FARMING_NEST_RADIUS
    nest_area      = config.FARMING_NEST_AREA_SIDE
    pick_radius    = config.FARMING_PICK_RADIUS
    deposit_radius = config.FARMING_DEPOSIT_RADIUS
    inf_radius      = i_r                                          # r_I del sensor del robot
    corridor_radius = i_r * config.FARMING_CORRIDOR_RATIO          # escala proporcional
    r_s_object      = config.FARMING_OBJECT_STIMULUS_RADIUS
    r_s_nest        = config.FARMING_NEST_STIMULUS_RADIUS

    # Validar n_plots
    max_plots = _compute_max_plots(
        area_limits, separation, strip_width, plot_repulsion, margin_y
    )
    if n_plots > max_plots:
        raise ValueError(
            f"n_plots={n_plots} excede el maximo permitido ({max_plots}) "
            f"para area {area_limits}x{area_limits} m con los parametros actuales."
        )

    # max_iter: tiempo limite para completar la tarea.
    # El loop termina antes si todos los objetos son entregados (nest_remaining==0).
    trips_per_robot  = math.ceil(n_objects / max(individuals, 1))
    last_trip_buffer = int(2 * area_limits * math.sqrt(2) / 0.3)
    plots_scale      = 1.0 + (n_plots - 1) * config.FARMING_PLOTS_TIME_FACTOR / 10.0
    max_iter = int(
        max(
            config.FARMING_MIN_ITER,
            trips_per_robot * config.FARMING_ITERS_PER_TRIP,
        ) * plots_scale
    ) + last_trip_buffer

    # ── Geometria ─────────────────────────────────────────────────────────────
    plots = _build_plots_symmetric(n_plots, plot_length, area_limits, separation)

    # Margen lateral del corredor: holgura suficiente para quedar fuera de la
    # zona repulsiva de la parcela y dejar espacio de maniobra.
    corridor_margin = plot_repulsion + 0.5

    # ── Constantes dinamicas ──────────────────────────────────────────────────
    dyn = DynamicsConstants()

    # ── Arrays de estado ──────────────────────────────────────────────────────
    C                   = np.zeros((individuals, 6))
    report_buf          = np.zeros((max_iter, individuals, 8))
    obj_report_buf      = np.zeros((max_iter, n_objects, 2))
    carrying_report_buf = np.full((max_iter, individuals), -1, dtype=int)
    state_detected      = np.zeros((max_iter, individuals))
    free_iters          = np.zeros(individuals, dtype=int)
    state_prev          = np.full(individuals, -1, dtype=int)

    # ── Estado de objetos ─────────────────────────────────────────────────────
    objects_pos    = _spawn_objects_farming(
        n_objects, plots, strip_width, plot_repulsion, area_limits, rng
    )
    obv            = np.ones(n_objects, dtype=int)
    delivered      = np.zeros(n_objects, dtype=bool)
    grip_state     = np.zeros(individuals, dtype=int)
    nest_influence = np.zeros(individuals, dtype=int)
    carrying       = np.full(individuals, -1, dtype=int)
    target_object  = np.full(individuals, -1, dtype=int)
    chase_timer    = np.zeros(individuals, dtype=int)
    chase_timeout  = config.FARMING_CHASE_TIMEOUT
    # navigating_to_plot[i]: True mientras el robot navega hacia el corredor
    # de su parcela asignada pero aun no entra en la franja. Suspende la
    # condicion de LOS para que no se cancele el target en progreso.
    navigating_to_plot = np.zeros(individuals, dtype=bool)

    _nest_lo = nest_pos - nest_area / 2 + 0.5
    _nest_hi = nest_pos + nest_area / 2 - 0.5

    # Metricas auxiliares: [delivery_time, search_time, n_collected, total_iters]
    collected_objects = np.zeros((individuals, 4))

    # ── Spawn de robots en el nest (igual que foraging) ───────────────────────
    # Los robots parten del area del nest en la esquina SW — misma convencion
    # que foraging para consistencia entre variantes.
    spawn_separation = max(config.SPAWN_MIN_SEPARATION, 2.0 * r_repulsion)
    spawn_area_min   = individuals * (spawn_separation ** 2) / 0.5
    spawn_side       = max(
        nest_area,
        math.sqrt(spawn_area_min),
    )
    spawn_side = min(spawn_side, area_limits - r_repulsion)
    spawn_min  = r_repulsion

    for i in range(individuals):
        placed = False
        for _ in range(config.SPAWN_MAX_ATTEMPTS):
            C[i, 0] = rng.uniform(spawn_min, spawn_side)
            C[i, 1] = rng.uniform(spawn_min, spawn_side)
            if i == 0 or all(
                math.sqrt((C[i, 0] - C[j, 0]) ** 2 + (C[i, 1] - C[j, 1]) ** 2)
                > spawn_separation
                for j in range(i)
            ):
                placed = True
                break
        if not placed:
            raise ValueError(
                f"No se pudo ubicar el robot {i} con separacion minima "
                f"{spawn_separation:.3f} m en {config.SPAWN_MAX_ATTEMPTS} intentos."
            )
        C[i, 2] = 0.0
        C[i, 3] = wrap_angle(rng.uniform(0.0, 2 * math.pi))
        C[i, 4] = 0.0
        C[i, 5] = 0.0

    dir_explore = C[:, 3].copy()

    # ── Loop principal — termina al completar tarea o agotar max_iter ───────────
    t = 0
    nest_remaining = n_objects
    while t < max_iter and nest_remaining > 0:
        desired_voltages = np.zeros((individuals, 2))
        desired_thetas   = np.zeros(individuals)

        for i in range(individuals):
            noise        = abs(np.random.normal(0.0, 0.005))
            theta_before = C[i, 3]

            walls    = detect_walls(C[i, :2], r_repulsion, area_limits)
            plot_pts = detect_plots(C[i, :2], plots, plot_repulsion)
            neighbors = detect_neighbors(
                i, C, r_repulsion, r_orientation, r_attraction,
                fov, len(walls) + len(plot_pts),
            )

            # ── Objetivo de influencia — arquitectura dos fases ───────────────
            #
            # Fase 1 (sin objeto, nest_influence==0):
            #   1a. Identificar la parcela mas cercana con objetos disponibles.
            #   1b. Si el robot no esta aun en el corredor de esa parcela:
            #       senal de area hacia el corredor (analogo al objectbox de
            #       foraging). FOV 360 para que la senal siempre sea visible.
            #   1c. Si el robot ya esta en el corredor o dentro de la franja:
            #       asignar/mantener target_object al objeto mas cercano
            #       visible con LOS libre. Radio local (inf_radius).
            #
            # Fase 2 (con objeto, nest_influence==1):
            #   Senal directa hacia el nest. Las parcelas actuan como
            #   repulsion R — el robot las rodea de forma emergente por la
            #   composicion R + I sin waypoints explicitos.
            #
            # La influencia NO se suprime por repulsion de parcelas (cambio 2):
            # cuando el robot esta junto a una parcela necesita la senal I
            # para saber hacia donde ir tras esquivar.

            if nest_influence[i] == 0:
                # Encontrar la parcela mas cercana con objetos disponibles
                p_idx, dist_to_plot = _nearest_plot_with_objects(
                    C[i, :2], plots, objects_pos, obv
                )

                if p_idx >= 0:
                    plot_target = plots[p_idx]
                    plot_cx     = (float(plot_target["x0"]) + float(plot_target["x1"])) / 2.0
                    plot_cy     = float(plot_target["y"])

                    # Definir si el robot ya esta "en el corredor o franja":
                    # esta en X del corredor (x < x0 + corridor_margin) y
                    # cerca en Y de la franja (|robot_y - plot_y| < sep/2).
                    in_corridor_x = C[i, 0] < float(plot_target["x0"]) + corridor_margin
                    in_strip_y    = abs(C[i, 1] - plot_cy) < separation / 2.0

                    if in_corridor_x and in_strip_y:
                        # Fase 1c: dentro del corredor/franja — buscar objeto
                        timed_out = (
                            target_object[i] >= 0
                            and chase_timer[i] >= chase_timeout
                        )
                        # LOS solo cancela si el robot NO esta navegando hacia
                        # la parcela (cambio 6). Una vez en la franja el LOS
                        # es irrelevante porque el robot ya esta dentro.
                        los_blocked = (
                            target_object[i] >= 0
                            and obv[target_object[i]] == 1
                            and not navigating_to_plot[i]
                            and _segment_blocked_by_plots(
                                C[i, :2], objects_pos[target_object[i]], plots)
                        )
                        need_reassign = (
                            target_object[i] < 0
                            or obv[target_object[i]] == 0
                            or timed_out
                            or los_blocked
                        )
                        if need_reassign:
                            prev = target_object[i] if timed_out else -1
                            available = np.where(obv == 1)[0]
                            best_idx  = -1
                            best_dist = math.inf
                            for o in available:
                                if int(o) == prev:
                                    continue
                                d = np.linalg.norm(C[i, :2] - objects_pos[o])
                                if d < best_dist:
                                    best_dist = d
                                    best_idx  = int(o)
                            target_object[i]      = best_idx
                            chase_timer[i]        = 0
                            navigating_to_plot[i] = False

                        if target_object[i] >= 0:
                            target_pos    = objects_pos[target_object[i]]
                            target_radius = inf_radius
                            target_stim_r = r_s_object
                            chase_timer[i] += 1
                        else:
                            # No quedan objetos en esta franja: senal al centro
                            target_pos    = np.array([plot_cx, plot_cy])
                            target_radius = corridor_radius
                            target_stim_r = r_s_object

                        navigating_to_plot[i] = False

                    else:
                        # Fase 1b: lejos del corredor — senal de area al
                        # punto de entrada del corredor lateral de la parcela.
                        # FOV 360 para que sea siempre detectable.
                        entry = _corridor_entry_point(
                            plot_target, C[i, 1], corridor_margin, area_limits
                        )
                        target_pos            = entry
                        target_radius         = corridor_radius
                        target_stim_r         = r_s_object
                        navigating_to_plot[i] = True
                        # Mantener target_object si ya existe — no cancelar
                        # un objeto asignado mientras navegamos al corredor.
                        chase_timer[i] = 0

                else:
                    # No quedan parcelas con objetos disponibles — explorar
                    target_pos            = C[i, :2]
                    target_radius         = 0.0
                    target_stim_r         = 0.0
                    navigating_to_plot[i] = False
                    chase_timer[i]        = 0

            else:
                # Fase 2: con objeto — navegar al nest.
                # Las parcelas entre el robot y el nest producen repulsion R.
                # La composicion R + I de combined_direction hace que el robot
                # las rodee de forma emergente: R lo aleja de la parcela e I
                # lo jala hacia el nest, la resultante es una trayectoria en
                # arco alrededor del extremo de la parcela.
                # No se necesitan waypoints — esto es comportamiento RAOI puro.
                target_pos    = nest_pos
                target_radius = nest_radius
                target_stim_r = r_s_nest

            # ── Deteccion de influencia ───────────────────────────────────────
            # Para señal de corredor (fase 1b) y para fase 2 con nest siempre
            # visible: usar FOV 360 cuando el robot navega al corredor, FOV
            # normal para objetos reales (dentro de franja).
            fov_detect = (
                2 * math.pi
                if navigating_to_plot[i] or nest_influence[i] == 1
                else fov["fov_influence"]
            )
            n_plot_rep = len(plot_pts)   # noqa: F841 — conservado para diagnóstico futuro
            inf_dist, inf_angle, inf_detected = _detect_influence_farming(
                C[i, :2], C[i, 3],
                target_pos, target_radius,
                fov_detect,
                neighbors["n_rep"], len(walls),
                stimulus_radius=target_stim_r,
            )

            # ── Vectores RAOI ─────────────────────────────────────────────────
            active = {}

            all_repulsion = neighbors["rep_neighbors"] + walls + plot_pts
            if all_repulsion:
                rvx, rvy = repulsion_vector(C[i, :2], all_repulsion)
                r_norm   = max(math.sqrt(rvx ** 2 + rvy ** 2), 1e-9)
                active["R"] = (rvx / r_norm, rvy / r_norm)

            if neighbors["n_ori"] > 0:
                ovx = sum(neighbors["ox"]); ovy = sum(neighbors["oy"])
                o_n = max(math.sqrt(ovx ** 2 + ovy ** 2), 1e-9)
                active["O"] = (ovx / o_n, ovy / o_n)

            if neighbors["n_att"] > 0:
                avx = sum(neighbors["ax"]); avy = sum(neighbors["ay"])
                a_n = max(math.sqrt(avx ** 2 + avy ** 2), 1e-9)
                active["A"] = (avx / a_n, avy / a_n)

            if inf_detected:
                active["I"] = (math.cos(inf_angle), math.sin(inf_angle))

            if   active.get("R"): state_now = 1
            elif active.get("I"): state_now = 4
            elif active.get("O"): state_now = 3
            elif active.get("A"): state_now = 2
            else:                 state_now = 0

            state_detected[t, i] = state_now

            if active:
                desired_thetas[i] = combined_direction(C[i, 3], active, weights)
            else:
                if free_iters[i] < config.EXPLORE_FREE_ITERS:
                    free_iters[i]    += 1
                    desired_thetas[i] = C[i, 3]
                else:
                    dir_explore[i]    = wrap_angle(
                        dir_explore[i] + np.random.normal(0.0, config.EXPLORE_TURN_NOISE)
                    )
                    desired_thetas[i] = dir_explore[i]

            if active and state_prev[i] == 0:
                free_iters[i]  = 0
                dir_explore[i] = wrap_angle(
                    C[i, 3] + np.random.normal(0.0, config.DIREXP_RESET_NOISE)
                )

            if active:
                xT = 0.5 * math.cos(C[i, 3]) + 0.5 * math.cos(desired_thetas[i])
                yT = 0.5 * math.sin(C[i, 3]) + 0.5 * math.sin(desired_thetas[i])
                C[i, 3] = wrap_angle(math.atan2(yT, xT))
            else:
                xT = 0.5 * math.cos(C[i, 3]) + 0.5 * math.cos(dir_explore[i])
                yT = 0.5 * math.sin(C[i, 3]) + 0.5 * math.sin(dir_explore[i])
                C[i, 3] = wrap_angle(math.atan2(yT, xT))
                desired_thetas[i] = dir_explore[i]

            state_prev[i] = state_now

            desired_voltages[i] = select_voltage(
                active,
                desired_thetas[i], theta_before,
                inf_dist, target_radius, noise, voltages,
                stimulus_radius=target_stim_r,
            )

        # ── Integracion dinamica ──────────────────────────────────────────────
        for i in range(individuals):
            C[i], bounced = integrate_robot(
                C[i], desired_voltages[i], dyn, r_repulsion, area_limits,
            )
            if bounced:
                dir_explore[i] = C[i, 3]

        # ── Recoleccion y deposito ────────────────────────────────────────────
        for i in range(individuals):
            if grip_state[i] == 1 and carrying[i] >= 0:
                objects_pos[carrying[i]] = C[i, :2].copy()

            if grip_state[i] == 0:
                for o in range(n_objects):
                    if obv[o] == 0:
                        continue
                    if np.linalg.norm(C[i, :2] - objects_pos[o]) <= pick_radius:
                        grip_state[i]          = 1
                        nest_influence[i]      = 1
                        carrying[i]            = o
                        target_object[i]       = -1
                        obv[o]                 = 0
                        chase_timer[i]         = 0
                        navigating_to_plot[i]  = False
                        collected_objects[i, 2] += 1
                        break

            elif grip_state[i] == 1 and carrying[i] >= 0:
                if np.linalg.norm(C[i, :2] - nest_pos) <= deposit_radius:
                    o = carrying[i]
                    objects_pos[o]         = rng.uniform(_nest_lo, _nest_hi)
                    delivered[o]           = True
                    obv[o]                 = 0
                    grip_state[i]          = 0
                    nest_influence[i]      = 0
                    carrying[i]            = -1
                    navigating_to_plot[i]  = False
                    nest_remaining        -= 1

            if grip_state[i] == 1:
                collected_objects[i, 0] += 1

        # ── Registro ──────────────────────────────────────────────────────────
        report_buf[t, :, 0] = C[:, 0]
        report_buf[t, :, 1] = C[:, 1]
        report_buf[t, :, 2] = C[:, 2]
        report_buf[t, :, 3] = C[:, 3]
        report_buf[t, :, 4] = np.degrees(C[:, 3])
        report_buf[t, :, 5] = C[:, 4]
        report_buf[t, :, 6] = C[:, 5]
        report_buf[t, :, 7] = state_detected[t, :]

        obj_report_buf[t]      = objects_pos.copy()
        carrying_report_buf[t] = carrying.copy()

        if progress_callback is not None:
            n_delivered_now = int(np.sum(delivered))
            progress_callback(t, max_iter, n_delivered_now)

        t += 1

    # ── Recortar buffers ──────────────────────────────────────────────────────
    report          = report_buf[:t]
    objects_report  = obj_report_buf[:t]
    carrying_report = carrying_report_buf[:t]

    collected_objects[:, 1] = t - collected_objects[:, 0]
    collected_objects[:, 3] = t

    # ── Metricas ──────────────────────────────────────────────────────────────
    farming_result = mtr.farming_metrics(
        report            = report,
        objects_report    = objects_report,
        collected_objects = collected_objects,
        n_objects         = n_objects,
        individuals       = individuals,
        iterations        = t,
        nest_pos          = list(nest_pos),
        nest_radius       = nest_radius,
        delivered         = delivered,
    )

    # ── Animacion ─────────────────────────────────────────────────────────────
    if animation:
        env = {
            "area_limits":    area_limits,
            "nest_position":  list(nest_pos),
            "nest_radius":    nest_radius,
            "nest_area_side": nest_area,
            "plots":          plots,
            "plot_repulsion": plot_repulsion,
            "strip_width":    strip_width,
        }
        print("Simulation complete. Starting animation...")
        viz.animate_farming(
            report          = report,
            objects_report  = objects_report,
            carrying_report = carrying_report,
            env             = env,
            interval        = config.FARMING_ANIMATION_INTERVAL,
            show_zones      = config.SHOW_ZONES,
            show_trail      = config.SHOW_TRAIL,
            trail_length    = config.TRAIL_LENGTH,
            save_path       = config.VIDEO_SAVE_PATH,
            screen_size     = config.SCREEN_SIZE,
        )

    return report, objects_report, farming_result


# ============================================================================
# Impresion de resultados
# ============================================================================

def _print_results_farming(
    metrics:     dict,
    elapsed:     float,
    iterations:  int,
    max_iter:    int,
    individuals: int,
    n_objects:   int,
    n_plots:     int,
    r_r: float, o_r: float, a_r: float,
) -> None:
    """
    Imprime tabla de resultados de una simulacion de farming.

    Reporta siempre objetos entregados y pendientes, sin distinguir si
    la tarea se completo — el loop siempre corre hasta max_iter.

    Args:
        metrics, elapsed, iterations, max_iter, individuals,
        n_objects, n_plots, r_r, o_r, a_r: parametros de la simulacion.
    """
    W   = 54
    sep = "=" * W
    pct = metrics["delivered"] / max(n_objects, 1) * 100
    ms_iter = elapsed / max(iterations, 1) * 1000

    print(f"\n{sep}")
    print(f"  RAOI -- Farming Task - Results")
    print(sep)
    print(f"  N robots      : {individuals:>4}      Farm rows    : {n_plots:>6}")
    print(f"  Objects       : {n_objects:>4}      Iterations   : {iterations} / {max_iter}")
    print(f"  r_repulsion   : {r_r:.3f} m    r_orientation: {o_r:.3f} m")
    print(f"  r_attraction  : {a_r:.3f} m")
    print(sep)
    print(f"  f1  Total iterations   : {metrics['f1']:>6}")
    print(f"  f2  Energy             : {metrics['f2']:>9.3f}")
    print(f"  f3  N robots           : {metrics['f3']:>6.0f}")
    print(f"  f4  Task inefficiency  : {metrics['f4']:>9.3f}")
    print(f"  f5  Load balance std   : {metrics['f5']:>9.3f}")
    print(f"  f6  Undelivered objs   : {metrics['f6']:>6.0f}")
    print(sep)
    print(f"  Delivered : {metrics['delivered']:>4} / {n_objects}  ({pct:.1f}%)")
    if metrics["f6"] > 0:
        print(f"  Pending   : {int(metrics['f6']):>4} objects not delivered within max_iter")
    else:
        print(f"  Task completed successfully")
    print(f"  Cohesion (mean) : {metrics['cohesion']:>9.3f} m")
    print(sep)
    print(f"  Runtime : {elapsed:.2f} s   ({ms_iter:.1f} ms/iter)")
    print(f"{sep}\n")


def _print_stats_farming(
    metrics_report: np.ndarray,
    elapsed:        float,
    replicas:       int,
    n_objects:      int,
) -> None:
    """
    Imprime tabla estadistica de multiples replicas de farming.

    Args:
        metrics_report: Shape (R, 6). Cols: f1-f6.
        elapsed:        Tiempo total de ejecucion en segundos.
        replicas:       Numero de replicas.
        n_objects:      Numero de objetos por replica.
    """
    W    = 54
    sep  = "=" * W
    mean = np.mean(metrics_report, axis=0)
    std  = np.std(metrics_report,  axis=0)
    pct_complete = np.mean(metrics_report[:, 5] == 0) * 100

    print(f"\n{sep}")
    print(f"  RAOI -- Farming - Statistical Results ({replicas} replicas)")
    print(sep)
    print(f"  {'Metric':<30} {'Mean':>7}  {'Std':>7}")
    print(f"  {'-'*30} {'-'*7}  {'-'*7}")
    print(f"  {'f1  Total iterations':<30} {mean[0]:>7.1f}  {std[0]:>7.1f}")
    print(f"  {'f2  Energy':<30} {mean[1]:>7.3f}  {std[1]:>7.3f}")
    print(f"  {'f3  N robots':<30} {mean[2]:>7.0f}  {std[2]:>7.0f}")
    print(f"  {'f4  Task inefficiency':<30} {mean[3]:>7.3f}  {std[3]:>7.3f}")
    print(f"  {'f5  Load balance std':<30} {mean[4]:>7.3f}  {std[4]:>7.3f}")
    print(f"  {'f6  Undelivered objs':<30} {mean[5]:>7.1f}  {std[5]:>7.1f}")
    print(sep)
    print(f"  Task completion rate    : {pct_complete:.1f}% of replicas")
    print(f"  Avg runtime / replica   : {elapsed / replicas:.2f} s")
    print(f"  Total runtime           : {elapsed:.2f} s")
    print(f"{sep}\n")


# ============================================================================
# Runners
# ============================================================================

def single_run(
    n_objects:   Optional[int]   = None,
    n_plots:     Optional[int]   = None,
    individuals: Optional[int]   = None,
    r_r:         Optional[float] = None,
    o_r:         Optional[float] = None,
    a_r:         Optional[float] = None,
    i_r:         Optional[float] = None,
    animation:   Optional[bool]  = None,
) -> tuple:
    """
    Ejecuta una simulacion de farming con barra de progreso y tabla de resultados.

    Solicita los parametros por consola si no se proporcionan. Muestra
    el maximo de parcelas permitido junto al prompt de n_plots.

    Args:
        n_objects, n_plots, individuals, r_r, o_r, a_r, animation:
            Parametros de la simulacion (todos opcionales).

    Returns:
        (report, objects_report, metrics) -- idem farming.run().
    """
    def _int(prompt, val):
        if val is not None:
            return val
        while True:
            try:
                return int(input(prompt))
            except ValueError:
                print("  Invalid input. Enter an integer.")

    def _float(prompt, val):
        if val is not None:
            return val
        while True:
            try:
                return float(input(prompt))
            except ValueError:
                print("  Invalid input. Enter a number (e.g. 1.0).")

    def _bool(prompt, val):
        if val is not None:
            return val
        while True:
            ans = input(prompt).strip().upper()
            if ans in ("YES", "NO"):
                return ans == "YES"
            print("  Enter YES or NO.")

    max_plots = _compute_max_plots(
        config.FARMING_AREA_LIMITS, config.FARMING_PLOT_SEPARATION,
        config.FARMING_STRIP_WIDTH, config.FARMING_PLOT_REPULSION,
        config.FARMING_PLOT_MARGIN_Y,
    )

    n_objects   = _int  ("Objects: ",                                        n_objects)
    n_plots     = _int  (f"Number of farm rows (plots) [max {max_plots}]: ", n_plots)
    individuals = _int  ("Individuals: ",                                    individuals)
    r_r         = _float("Repulsion radius (m): ",                           r_r)
    o_r         = _float("Orientation radius (m): ",                         o_r)
    a_r         = _float("Attraction radius (m): ",                          a_r)
    i_r         = _float("Influence radius (m): ",                           i_r)
    animation   = _bool ("Animation? (YES/NO): ",                            animation)

    _trips       = math.ceil(n_objects / max(individuals, 1))
    _buffer      = int(2 * config.FARMING_AREA_LIMITS * math.sqrt(2) / 0.3)
    _plots_scale = 1.0 + (n_plots - 1) * config.FARMING_PLOTS_TIME_FACTOR / 10.0
    max_iter = int(
        max(
            config.FARMING_MIN_ITER,
            _trips * config.FARMING_ITERS_PER_TRIP,
        ) * _plots_scale
    ) + _buffer
    print(f"  Max iterations (dynamic): {max_iter}")

    bar = tqdm(
        total  = max_iter,
        desc   = "Farming   ",
        unit   = "iter",
        ncols  = 72,
        colour = "green",
    )
    bar.set_postfix(obj=f"0/{n_objects}")
    last_t = [0]

    def _cb(t: int, total: int, delivered: int) -> None:
        bar.update(t - last_t[0])
        bar.set_postfix(obj=f"{delivered}/{n_objects}")
        last_t[0] = t

    t0 = time.time()
    report, objects_report, metrics = run(
        n_objects, n_plots, individuals, r_r, o_r, a_r, i_r, animation,
        progress_callback=_cb,
    )
    bar.update(report.shape[0] - last_t[0])
    bar.set_postfix(obj=f"{metrics['delivered']}/{n_objects}")
    bar.close()
    elapsed = time.time() - t0

    _print_results_farming(
        metrics, elapsed, report.shape[0], max_iter,
        individuals, n_objects, n_plots, r_r, o_r, a_r,
    )

    np.save("farming_report",         report)
    np.save("farming_objects_report", objects_report)

    return report, objects_report, metrics


def statistical_run(
    replicas:    int,
    n_objects:   Optional[int]   = None,
    n_plots:     Optional[int]   = None,
    individuals: Optional[int]   = None,
    r_r:         Optional[float] = None,
    o_r:         Optional[float] = None,
    a_r:         Optional[float] = None,
    i_r:         Optional[float] = None,
) -> tuple:
    """
    Ejecuta multiples replicas de farming con barra de progreso y tabla estadistica.

    Cada replica usa config.SEED + replica_index como semilla.

    Args:
        replicas:    Numero de replicas a ejecutar.
        n_objects, n_plots, individuals, r_r, o_r, a_r: idem single_run().

    Returns:
        metrics_report : Metricas [f1-f6] por replica, shape (R, 6).
        running_mean   : Promedio acumulado, shape (R, 6).
        final_mean     : Media global, shape (6,).
    """
    def _int(p, v):
        if v is not None:
            return v
        while True:
            try:
                return int(input(p))
            except ValueError:
                print("  Invalid input. Enter an integer.")

    def _float(p, v):
        if v is not None:
            return v
        while True:
            try:
                return float(input(p))
            except ValueError:
                print("  Invalid input. Enter a number (e.g. 1.0).")

    max_plots = _compute_max_plots(
        config.FARMING_AREA_LIMITS, config.FARMING_PLOT_SEPARATION,
        config.FARMING_STRIP_WIDTH, config.FARMING_PLOT_REPULSION,
        config.FARMING_PLOT_MARGIN_Y,
    )

    n_objects   = _int  ("Objects: ",                                        n_objects)
    n_plots     = _int  (f"Number of farm rows (plots) [max {max_plots}]: ", n_plots)
    individuals = _int  ("Individuals: ",                                    individuals)
    r_r         = _float("Repulsion radius (m): ",                           r_r)
    o_r         = _float("Orientation radius (m): ",                         o_r)
    a_r         = _float("Attraction radius (m): ",                          a_r)
    i_r         = _float("Influence radius (m): ",                           i_r)

    _trips       = math.ceil(n_objects / max(individuals, 1))
    _buffer      = int(2 * config.FARMING_AREA_LIMITS * math.sqrt(2) / 0.3)
    _plots_scale = 1.0 + (n_plots - 1) * config.FARMING_PLOTS_TIME_FACTOR / 10.0
    max_iter = int(
        max(
            config.FARMING_MIN_ITER,
            _trips * config.FARMING_ITERS_PER_TRIP,
        ) * _plots_scale
    ) + _buffer

    metrics_report = np.zeros((replicas, 6))
    running_mean   = np.zeros((replicas, 6))

    rep_bar = tqdm(
        total  = replicas,
        desc   = "Replicas  ",
        unit   = "rep",
        ncols  = 72,
        colour = "cyan",
    )
    rep_bar.set_postfix(f1="--", obj=f"0/{n_objects}")

    t0 = time.time()

    for r in range(replicas):
        iter_bar = tqdm(
            total  = max_iter,
            desc   = f"  Rep {r+1:>3}/{replicas}",
            unit   = "iter",
            ncols  = 72,
            leave  = False,
            colour = "green",
        )
        last_t = [0]

        def _cb(t: int, total: int, delivered: int, _b=iter_bar, _l=last_t) -> None:
            _b.update(t - _l[0])
            _b.set_postfix(obj=f"{delivered}/{n_objects}")
            _l[0] = t

        _, _, metrics = run(
            n_objects, n_plots, individuals, r_r, o_r, a_r, i_r,
            animation=False,
            seed=config.SEED + r,
            progress_callback=_cb,
        )
        iter_bar.close()

        metrics_report[r] = [
            metrics["f1"], metrics["f2"], metrics["f3"],
            metrics["f4"], metrics["f5"], metrics["f6"],
        ]
        rep_bar.set_postfix(
            f1=metrics["f1"],
            obj=f"{metrics['delivered']}/{n_objects}",
        )
        rep_bar.update(1)

    rep_bar.close()
    elapsed = time.time() - t0

    final_mean = np.mean(metrics_report, axis=0)
    for r in range(replicas):
        running_mean[r] = np.mean(metrics_report[:r+1], axis=0)

    _print_stats_farming(metrics_report, elapsed, replicas, n_objects)

    np.save("farming_metrics_report", metrics_report)
    np.save("farming_running_mean",   running_mean)
    np.save("farming_final_mean",     final_mean)

    return metrics_report, running_mean, final_mean
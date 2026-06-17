"""
Simulación de tarea de foraging con el modelo RAOI.

En la tarea de foraging el enjambre debe localizar objetos distribuidos en
una zona de caja (objectbox), transportarlos individualmente y depositarlos
en la zona de nest. La tarea termina cuando todos los objetos han sido
entregados o se alcanza el límite de iteraciones.

Lógica de influencia (Opción A — encauzada por RAOI):
  - Sin objeto: la influencia activa apunta hacia el objectbox (zona 'I')
  - Con objeto: la influencia activa apunta hacia el nest (zona 'I')
  En ambos casos el vector I se introduce en active["I"] y pasa por
  combined_direction(), igual que en aggregation. Esto preserva la
  inercia adaptativa y los pesos RAOI del paper.

Gestión de objetos:
  - grip_state[i] = 0: gripper abierto (buscando)
  - grip_state[i] = 1: gripper cerrado (transportando)
  - nest_influence[i] = 0/1: flag que activa navegación hacia nest

Diferencias respecto a aggregation.py:
  - Loop termina por condición de tarea (nestFull==0) o por límite de iters.
  - Report tiene shape (MAX_ITER, N, 8) y se recorta al terminar.
  - objects_report separado con posiciones de objetos en cada iteración.
  - Métricas f1–f6 (ver metrics.foraging_metrics).

Referencia:
  Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
  based on repulsion, attraction and influence. Autonomous Robots.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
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
from .environment import detect_walls


# ══════════════════════════════════════════════════════════════════════════════
# Utilidades internas
# ══════════════════════════════════════════════════════════════════════════════

def _angle_to(from_pos: np.ndarray, to_pos: np.ndarray) -> float:
    """
    Calcula el ángulo de 'from_pos' hacia 'to_pos' en [0, 2π].

    Args:
        from_pos: Posición origen [x, y].
        to_pos:   Posición destino [x, y].

    Returns:
        Ángulo en radianes en [0, 2π].
    """
    dx = to_pos[0] - from_pos[0]
    dy = to_pos[1] - from_pos[1]
    return wrap_angle(math.atan2(dy, dx))


def _detect_influence_foraging(
    robot_pos: np.ndarray,
    robot_theta: float,
    target_pos: np.ndarray,
    target_radius: float,
    fov_influence: float,
    n_repulsion: int,
    n_walls: int,
    stimulus_radius: float = 0.0,
) -> tuple[float, float, int]:
    """
    Detecta si el robot percibe un objetivo (objectbox o nest) y devuelve el vector.

    Versión simplificada de behavior.detect_influence() adaptada para foraging:
    el objetivo puede ser el objectbox (buscando) o el nest (transportando).
    No añade ruido al ángulo para mantener la navegación estable durante el
    transporte — el ruido del sensor de influencia aplica solo en aggregation.

    La detección usa el modelo ri + rs: el robot detecta el objetivo cuando
    su zona sensorial (r_I = target_radius) intersecta el radio físico del
    objetivo (r_s = stimulus_radius). Con stimulus_radius=0 comportamiento original.

    Args:
        robot_pos:      Posición [x, y] del robot (m).
        robot_theta:    Orientación del robot (rad).
        target_pos:     Posición [x, y] del objetivo.
        target_radius:  Radio sensorial del robot r_I hacia el objetivo (m).
        fov_influence:  Campo de visión de la zona de influencia (rad).
        n_repulsion:    Número de vecinos en zona R.
        n_walls:        Número de paredes detectadas.
        stimulus_radius: Radio físico del objetivo r_s (m). Default 0.

    Returns:
        distance : Distancia real al objetivo (m).
        angle    : Ángulo hacia el objetivo (rad), en [0, 2π].
        detected : 1 si el objetivo fue detectado, 0 si no.
    """
    dx       = float(target_pos[0]) - robot_pos[0]
    dy       = float(target_pos[1]) - robot_pos[1]
    distance = math.sqrt(dx**2 + dy**2)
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


def _spawn_objects(
    n_objects: int,
    box_center: float,
    box_limits: float,
    area_limits: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Genera posiciones aleatorias de objetos dentro del rectángulo objectbox.

    Args:
        n_objects:   Número de objetos a generar.
        box_center:  Centro normalizado de la caja (fracción de area_limits).
        box_limits:  Mitad del lado normalizado de la caja.
        area_limits: Lado del área cuadrada (m).
        rng:         Generador NumPy para reproducibilidad.

    Returns:
        Posiciones de objetos, shape (n_objects, 2).
    """
    lo = (box_center - box_limits / 2) * area_limits
    hi = (box_center + box_limits / 2) * area_limits
    return rng.uniform(lo, hi, size=(n_objects, 2))


# ══════════════════════════════════════════════════════════════════════════════
# Simulación principal
# ══════════════════════════════════════════════════════════════════════════════

def run(
    n_objects:   int,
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
    Ejecuta la simulación de tarea de foraging con el modelo RAOI.

    El enjambre parte de la esquina suroeste. Los objetos se distribuyen
    aleatoriamente dentro del objectbox. Cada robot busca objetos de forma
    individual; al recoger uno navega al nest para depositarlo.

    La influencia se encauza por combined_direction() (Opción A):
      - Sin objeto: active["I"] apunta al objectbox.
      - Con objeto:  active["I"] apunta al nest.
    Esto garantiza consistencia con el modelo RAOI del paper 2021.

    Args:
        n_objects:   Número de objetos a recolectar.
        individuals: Número de robots en el enjambre.
        r_r:  Radio adicional de repulsión   (m, se suma a ROBOT_BODY_RADIUS).
        o_r:  Radio adicional de orientación (m, se suma a ROBOT_BODY_RADIUS).
        a_r:  Radio adicional de atracción   (m, se suma a ROBOT_BODY_RADIUS).
        i_r:  Radio sensorial del robot r_I (m). Controla el alcance de
              detección de objetos y objectbox. El rango efectivo es
              i_r + r_s por target. Independiente del nest_radius.
        animation: Si True, reproduce la animación Pygame al terminar.
        seed: Semilla aleatoria. None → usa config.SEED.
        progress_callback: Función opcional f(t, max_iter) llamada al final
              de cada iteración. Usada por single_run() para actualizar tqdm.
              None → sin reporte de progreso (modo silencioso).

    Returns:
        report         : Estado del enjambre, shape (T, N, 8).
                         Columnas: [x, y, z, theta, theta_deg, v, omega, state].
                         T es el número de iteraciones reales ejecutadas.
        objects_report : Posiciones de objetos, shape (T, O, 2).
                         Permite reproducir la animación con objetos en movimiento.
        metrics        : Dict de métricas de desempeño (ver metrics.foraging_metrics).
    """
    _seed = seed if seed is not None else config.SEED
    random.seed(_seed)
    np.random.seed(_seed)
    rng = np.random.default_rng(_seed)

    # ── Parámetros del escenario ──────────────────────────────────────────────
    area_limits = config.AREA_LIMITS
    weights     = config.RAOI_WEIGHTS
    fov         = config.RAOI_FOV
    voltages    = config.VOLTAGE

    r_repulsion   = config.ROBOT_BODY_RADIUS + r_r
    r_orientation = config.ROBOT_BODY_RADIUS + o_r
    r_attraction  = config.ROBOT_BODY_RADIUS + a_r

    # Límite de iteraciones calculado dinámicamente según el problema.
    # Cada robot debe hacer ⌈n_objects/individuals⌉ viajes completos.
    # ITERS_PER_TRIP cubre búsqueda + traslado + retorno con margen de seguridad.
    trips_per_robot = math.ceil(n_objects / max(individuals, 1))
    max_iter = max(
        config.FORAGING_MIN_ITER,
        trips_per_robot * config.FORAGING_ITERS_PER_TRIP,
    )
    nest_pos      = np.array(config.FORAGING_NEST_POSITION, dtype=float)
    nest_radius   = config.FORAGING_NEST_RADIUS   # sensor-independiente (nest beacon)
    nest_area     = config.FORAGING_NEST_AREA_SIDE
    box_center    = config.FORAGING_BOX_CENTER
    box_limits    = config.FORAGING_BOX_LIMITS
    box_radius    = i_r                           # r_I del sensor del robot
    pick_radius   = config.FORAGING_PICK_RADIUS
    deposit_radius= config.FORAGING_DEPOSIT_RADIUS
    r_s_object    = config.FORAGING_OBJECT_STIMULUS_RADIUS
    r_s_nest      = config.FORAGING_NEST_STIMULUS_RADIUS

    # ── Constantes dinámicas precalculadas ────────────────────────────────────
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
    # obv[o] = 1: objeto disponible para recoger; 0: tomado o entregado
    # grip_state[i] = 0/1: gripper abierto/cerrado
    # nest_influence[i] = 0/1: robot navegando al nest
    # carrying[i] = índice del objeto que lleva el robot i (-1 si ninguno)
    # target_object[i] = índice del objeto que el robot está persiguiendo (-1 si ninguno)
    # delivered[o] = True si ya fue entregado al nest
    objects_pos   = _spawn_objects(n_objects, box_center, box_limits, area_limits, rng)
    obv           = np.ones(n_objects, dtype=int)        # 1 = disponible
    delivered     = np.zeros(n_objects, dtype=bool)
    grip_state    = np.zeros(individuals, dtype=int)
    nest_influence= np.zeros(individuals, dtype=int)
    carrying      = np.full(individuals, -1, dtype=int)  # índice de objeto cargado
    target_object = np.full(individuals, -1, dtype=int)  # objeto que persigue cada robot

    # Límites del área del nest para depósito aleatorio
    _nest_lo = nest_pos - nest_area / 2 + 0.05
    _nest_hi = nest_pos + nest_area / 2 - 0.05

    # Métricas auxiliares
    collected_objects = np.zeros((individuals, 4))
    # [0] delivery_time, [1] search_time, [2] n_collected, [3] total_iters

    objectbox_center = np.array([
        box_center * area_limits,
        box_center * area_limits,
    ])

    # ── Posicionamiento inicial de robots ─────────────────────────────────────
    # Los robots spawnean dentro del area del nest (cuadrado SW), igual que farming.
    # spawn_side se amplía si el numero de robots requiere mas espacio.
    spawn_separation = max(config.SPAWN_MIN_SEPARATION, 2.0 * r_repulsion)
    spawn_area_min   = individuals * (spawn_separation ** 2) / 0.5
    spawn_side       = max(
        nest_area,
        math.sqrt(spawn_area_min),
    )
    spawn_side = min(spawn_side, area_limits - r_repulsion)
    spawn_min  = r_repulsion

    for i in range(individuals):
        if i == 0:
            C[i, 0] = random.uniform(spawn_min, spawn_side)
            C[i, 1] = random.uniform(spawn_min, spawn_side)
        else:
            placed = False
            for _ in range(config.SPAWN_MAX_ATTEMPTS):
                C[i, 0] = random.uniform(spawn_min, spawn_side)
                C[i, 1] = random.uniform(spawn_min, spawn_side)
                if all(
                    math.sqrt((C[i, 0] - C[j, 0])**2 + (C[i, 1] - C[j, 1])**2)
                    > spawn_separation
                    for j in range(i)
                ):
                    placed = True
                    break
            if not placed:
                raise ValueError(
                    f"No se pudo ubicar el robot {i} con separación mínima de "
                    f"{spawn_separation:.3f} m en {config.SPAWN_MAX_ATTEMPTS} intentos."
                )
        C[i, 2] = 0.0
        C[i, 3] = wrap_angle(random.uniform(0.0, 2 * math.pi))
        C[i, 4] = 0.0
        C[i, 5] = 0.0

    dir_explore = C[:, 3].copy()

    # ── Loop principal ────────────────────────────────────────────────────────
    nest_remaining = n_objects    # objetos pendientes de entrega
    t = 0

    while nest_remaining > 0 and t < max_iter:
        desired_voltages = np.zeros((individuals, 2))
        desired_thetas   = np.zeros(individuals)

        for i in range(individuals):
            noise        = abs(np.random.normal(0.0, 0.005))
            theta_before = C[i, 3]

            # ── Sensado del entorno ───────────────────────────────────────────
            walls     = detect_walls(C[i, :2], r_repulsion, area_limits)
            neighbors = detect_neighbors(
                i, C, r_repulsion, r_orientation, r_attraction, fov, len(walls)
            )

            # ── Selección del objetivo de influencia según estado del gripper ─
            # Fase 1 (sin objeto):
            #   a) Fuera del objectbox → navegar al centro del box.
            #   b) Dentro del objectbox → perseguir el objeto más cercano disponible.
            # Fase 2 (con objeto): navegar al nest.
            if nest_influence[i] == 0:
                dist_to_box = np.linalg.norm(C[i, :2] - objectbox_center)
                inside_box  = dist_to_box <= box_radius

                if inside_box:
                    # Asignar o mantener el objeto objetivo más cercano disponible
                    if target_object[i] < 0 or obv[target_object[i]] == 0:
                        # Buscar el objeto disponible más cercano
                        available = np.where(obv == 1)[0]
                        if len(available) > 0:
                            dists = np.linalg.norm(
                                objects_pos[available] - C[i, :2], axis=1
                            )
                            target_object[i] = int(available[np.argmin(dists)])
                        else:
                            target_object[i] = -1

                    if target_object[i] >= 0:
                        target_pos    = objects_pos[target_object[i]]
                        target_radius = i_r               # alcance real del sensor del robot
                        target_stim_r = r_s_object
                    else:
                        target_pos    = objectbox_center  # no quedan objetos
                        target_radius = box_radius
                        target_stim_r = r_s_object
                else:
                    target_object[i] = -1  # resetear al salir del box
                    target_pos    = objectbox_center
                    target_radius = box_radius
                    target_stim_r = r_s_object
            else:
                target_pos    = nest_pos
                target_radius = nest_radius
                target_stim_r = r_s_nest

            inf_dist, inf_angle, inf_detected = _detect_influence_foraging(
                C[i, :2], C[i, 3],
                target_pos, target_radius,
                fov["fov_influence"],
                neighbors["n_rep"], len(walls),
                stimulus_radius=target_stim_r,
            )

            # ── Construcción de vectores RAOI activos ─────────────────────────
            active = {}

            all_repulsion = neighbors["rep_neighbors"] + walls
            if all_repulsion:
                rvx, rvy = repulsion_vector(C[i, :2], all_repulsion)
                r_norm   = max(math.sqrt(rvx**2 + rvy**2), 1e-9)
                active["R"] = (rvx / r_norm, rvy / r_norm)

            if neighbors["n_ori"] > 0:
                ovx = sum(neighbors["ox"]); ovy = sum(neighbors["oy"])
                o_n = max(math.sqrt(ovx**2 + ovy**2), 1e-9)
                active["O"] = (ovx / o_n, ovy / o_n)

            if neighbors["n_att"] > 0:
                avx = sum(neighbors["ax"]); avy = sum(neighbors["ay"])
                a_n = max(math.sqrt(avx**2 + avy**2), 1e-9)
                active["A"] = (avx / a_n, avy / a_n)

            # Influencia encauzada por RAOI (Opción A)
            # La zona I jala hacia objectbox o nest según el estado del gripper.
            # El vector se normaliza a unitario antes de entrar a combined_direction().
            if inf_detected:
                active["I"] = (math.cos(inf_angle), math.sin(inf_angle))

            # ── Estado dominante para visualización ───────────────────────────
            if active.get("R"):
                state_now = 1
            elif active.get("I"):
                state_now = 4
            elif active.get("O"):
                state_now = 3
            elif active.get("A"):
                state_now = 2
            else:
                state_now = 0

            state_detected[t, i] = state_now

            # ── Dirección resultante RAOI ─────────────────────────────────────
            if active:
                desired_thetas[i] = combined_direction(C[i, 3], active, weights)
            else:
                # Sin vecinos ni influencia: random walk
                if free_iters[i] < config.EXPLORE_FREE_ITERS:
                    free_iters[i]    += 1
                    desired_thetas[i] = C[i, 3]
                else:
                    dir_explore[i]    = wrap_angle(
                        dir_explore[i] + np.random.normal(0.0, config.EXPLORE_TURN_NOISE)
                    )
                    desired_thetas[i] = dir_explore[i]

            # Resetear contador de exploración libre al salir del estado libre
            if active and state_prev[i] == 0:
                free_iters[i]   = 0
                dir_explore[i]  = wrap_angle(
                    C[i, 3] + np.random.normal(0.0, config.DIREXP_RESET_NOISE)
                )

            # Aplicar dirección resultante a theta
            if active:
                xT = 0.5 * math.cos(C[i, 3]) + 0.5 * math.cos(desired_thetas[i])
                yT = 0.5 * math.sin(C[i, 3]) + 0.5 * math.sin(desired_thetas[i])
                C[i, 3]           = wrap_angle(math.atan2(yT, xT))
                desired_thetas[i] = desired_thetas[i]
            else:
                xT = 0.5 * math.cos(C[i, 3]) + 0.5 * math.cos(dir_explore[i])
                yT = 0.5 * math.sin(C[i, 3]) + 0.5 * math.sin(dir_explore[i])
                C[i, 3]           = wrap_angle(math.atan2(yT, xT))
                desired_thetas[i] = dir_explore[i]

            state_prev[i] = state_now

            desired_voltages[i] = select_voltage(
                active,
                desired_thetas[i], theta_before,
                inf_dist, target_radius, noise, voltages,
                stimulus_radius=target_stim_r,
            )

        # ── Integración dinámica ──────────────────────────────────────────────
        for i in range(individuals):
            C[i], bounced = integrate_robot(
                C[i], desired_voltages[i], dyn, r_repulsion, area_limits,
            )
            if bounced:
                dir_explore[i] = C[i, 3]

        # ── Lógica de recolección y depósito (post-integración) ───────────────
        for i in range(individuals):
            # Actualizar posición del objeto cargado (sigue al robot)
            if grip_state[i] == 1 and carrying[i] >= 0:
                objects_pos[carrying[i]] = C[i, :2].copy()

            # Robot sin objeto: buscar objetos disponibles
            if grip_state[i] == 0:
                for o in range(n_objects):
                    if obv[o] == 0:
                        continue
                    dist_to_obj = np.linalg.norm(C[i, :2] - objects_pos[o])
                    if dist_to_obj <= pick_radius:
                        # Recoger objeto y asignar punto exacto de depósito dentro del nest.
                        # El robot navegará hacia ese punto específico — sin teleportación.
                        grip_state[i]     = 1
                        nest_influence[i] = 1
                        carrying[i]       = o
                        target_object[i]  = -1   # ya no persigue ningún objeto
                        obv[o]            = 0
                        collected_objects[i, 2] += 1
                        break  # un objeto por robot por iteración

            # Robot con objeto: verificar si llegó al nest
            elif grip_state[i] == 1 and carrying[i] >= 0:
                dist_to_deposit = np.linalg.norm(C[i, :2] - nest_pos)
                if dist_to_deposit <= deposit_radius:
                    o = carrying[i]
                    # Posición aleatoria dentro del área del nest al momento de soltar
                    objects_pos[o]  = rng.uniform(_nest_lo, _nest_hi)
                    delivered[o]    = True
                    obv[o]          = 0
                    grip_state[i]   = 0
                    nest_influence[i] = 0
                    carrying[i]     = -1
                    nest_remaining -= 1
                    collected_objects[i, 0] += 1

            # Acumular tiempo de transporte
            if grip_state[i] == 1:
                collected_objects[i, 0] += 1

        # ── Registro del estado post-integración ──────────────────────────────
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
            progress_callback(t, max_iter, int(np.sum(delivered)))

        t += 1

    # ── Recortar buffers al número real de iteraciones ────────────────────────
    report          = report_buf[:t]
    objects_report  = obj_report_buf[:t]
    carrying_report = carrying_report_buf[:t]

    collected_objects[:, 1] = t - collected_objects[:, 0]  # search_time
    collected_objects[:, 3] = t                             # total_iters

    # ── Métricas ──────────────────────────────────────────────────────────────
    foraging_result = mtr.foraging_metrics(
        report          = report,
        objects_report  = objects_report,
        collected_objects = collected_objects,
        n_objects       = n_objects,
        individuals     = individuals,
        iterations      = t,
        nest_pos        = list(nest_pos),
        nest_radius     = nest_radius,
        delivered       = delivered,
    )

    # ── Animación ─────────────────────────────────────────────────────────────
    if animation:
        env = {
            "area_limits":         area_limits,
            "influence_position":  list(objectbox_center),
            "influence_radius":    box_radius,
            "box_radius":          box_radius,
            "nest_position":       list(nest_pos),
            "nest_radius":         nest_radius,
            "nest_area_side":      nest_area,
            "box_center":          box_center,
            "box_limits":          box_limits,
            "objectbox_center":    list(objectbox_center),
        }
        print("Simulation complete. Starting animation...")
        viz.animate_foraging(
            report          = report,
            objects_report  = objects_report,
            carrying_report = carrying_report,
            env             = env,
            interval        = config.ANIMATION_INTERVAL,
            show_zones      = config.SHOW_ZONES,
            show_trail      = config.SHOW_TRAIL,
            trail_length    = config.TRAIL_LENGTH,
            save_path       = config.VIDEO_SAVE_PATH,
            screen_size     = config.SCREEN_SIZE,
        )

    return report, objects_report, foraging_result


# ══════════════════════════════════════════════════════════════════════════════
# Utilidad de impresión de resultados
# ══════════════════════════════════════════════════════════════════════════════

def _print_results_foraging(
    metrics:     dict,
    elapsed:     float,
    iterations:  int,
    max_iter:    int,
    individuals: int,
    n_objects:   int,
    r_r: float, o_r: float, a_r: float,
) -> None:
    """
    Imprime tabla de resultados de una simulación de foraging.

    Args:
        metrics:    Dict de métricas (ver metrics.foraging_metrics).
        elapsed:    Tiempo de ejecución en segundos.
        iterations: Iteraciones reales ejecutadas.
        max_iter:   Límite máximo de iteraciones.
        individuals: Número de robots.
        n_objects:  Número de objetos.
        r_r, o_r, a_r: Radios RAOI usados.
    """
    W = 50
    sep = "━" * W
    tag = "✓ tarea completada" if metrics["f6"] == 0 else f"✗ {metrics['f6']:.0f} obj no entregados"
    ms_iter = elapsed / max(iterations, 1) * 1000

    print(f"\n{sep}")
    print(f"  RAOI — Foraging Task · Results")
    print(sep)
    print(f"  N robots      : {individuals:>4}      Objects      : {n_objects:>6}")
    print(f"  Iterations    : {iterations:>4} / {max_iter}")
    print(f"  r_repulsion   : {r_r:.3f} m    r_orientation: {o_r:.3f} m")
    print(f"  r_attraction  : {a_r:.3f} m")
    print(sep)
    print(f"  f1  Total iterations   : {metrics['f1']:>6}  {tag}")
    print(f"  f2  Energy             : {metrics['f2']:>9.3f}")
    print(f"  f3  N robots           : {metrics['f3']:>6.0f}")
    print(f"  f4  Task inefficiency  : {metrics['f4']:>9.3f}")
    print(f"  f5  Load balance std   : {metrics['f5']:>9.3f}")
    print(f"  f6  Undelivered objs   : {metrics['f6']:>6.0f}")
    print(f"  Delivered              : {metrics['delivered']:>4} / {n_objects}")
    print(f"  Cohesion  (mean)       : {metrics['cohesion']:>9.3f} m")
    print(sep)
    print(f"  Runtime : {elapsed:.2f} s   ({ms_iter:.1f} ms/iter)")
    print(f"{sep}\n")


def _print_stats_foraging(
    metrics_report: np.ndarray,
    elapsed:        float,
    replicas:       int,
    n_objects:      int,
) -> None:
    """
    Imprime tabla estadística de resultados de múltiples réplicas de foraging.

    Args:
        metrics_report: Métricas por réplica, shape (R, 6). Cols: f1–f6.
        elapsed:        Tiempo total de ejecución en segundos.
        replicas:       Número de réplicas.
        n_objects:      Número de objetos por réplica.
    """
    W = 50
    sep = "━" * W
    mean = np.mean(metrics_report, axis=0)
    std  = np.std(metrics_report,  axis=0)
    pct_complete = np.mean(metrics_report[:, 5] == 0) * 100

    print(f"\n{sep}")
    print(f"  RAOI — Foraging · Statistical Results ({replicas} replicas)")
    print(sep)
    print(f"  {'Metric':<28} {'Mean':>7}  {'Std':>7}")
    print(f"  {'─'*28} {'─'*7}  {'─'*7}")
    print(f"  {'f1  Total iterations':<28} {mean[0]:>7.1f}  {std[0]:>7.1f}")
    print(f"  {'f2  Energy':<28} {mean[1]:>7.3f}  {std[1]:>7.3f}")
    print(f"  {'f3  N robots':<28} {mean[2]:>7.0f}  {std[2]:>7.0f}")
    print(f"  {'f4  Task inefficiency':<28} {mean[3]:>7.3f}  {std[3]:>7.3f}")
    print(f"  {'f5  Load balance std':<28} {mean[4]:>7.3f}  {std[4]:>7.3f}")
    print(f"  {'f6  Undelivered objs':<28} {mean[5]:>7.1f}  {std[5]:>7.1f}")
    print(sep)
    print(f"  Task completion rate    : {pct_complete:.1f}% of replicas")
    print(f"  Avg runtime / replica   : {elapsed / replicas:.2f} s")
    print(f"  Total runtime           : {elapsed:.2f} s")
    print(f"{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Runners
# ══════════════════════════════════════════════════════════════════════════════

def single_run(
    n_objects:   Optional[int]   = None,
    individuals: Optional[int]   = None,
    r_r:         Optional[float] = None,
    o_r:         Optional[float] = None,
    a_r:         Optional[float] = None,
    i_r:         Optional[float] = None,
    animation:   Optional[bool]  = None,
) -> tuple:
    """
    Ejecuta una simulación de foraging con barra de progreso y tabla de resultados.

    Todos los parámetros son opcionales: si no se proporcionan, se
    solicitan por consola.

    Args:
        n_objects:   Número de objetos a recolectar.
        individuals: Número de robots.
        r_r, o_r, a_r: Radios adicionales RAOI (m).
        i_r:         Radio sensorial del robot r_I (m).
        animation:   True para mostrar animación al terminar.

    Returns:
        (report, objects_report, metrics) — ídem foraging.run().
    """
    def _int(prompt, val):
        if val is not None:
            return val
        while True:
            try:
                return int(input(prompt))
            except ValueError:
                print("  ✗ Ingresa un número entero.")

    def _float(prompt, val):
        if val is not None:
            return val
        while True:
            try:
                return float(input(prompt))
            except ValueError:
                print("  ✗ Ingresa un número (e.g. 0.5).")

    def _bool(prompt, val):
        if val is not None:
            return val
        while True:
            ans = input(prompt).strip().upper()
            if ans in ("YES", "NO"):
                return ans == "YES"

    n_objects   = _int  ("Objects: ",                  n_objects)
    individuals = _int  ("Individuals: ",               individuals)
    r_r         = _float("Repulsion radius (m): ",      r_r)
    o_r         = _float("Orientation radius (m): ",    o_r)
    a_r         = _float("Attraction radius (m): ",     a_r)
    i_r         = _float("Influence radius (m): ",      i_r)
    animation   = _bool ("Animation? (YES/NO): ",       animation)

    max_iter = max(
        config.FORAGING_MIN_ITER,
        math.ceil(n_objects / max(individuals, 1)) * config.FORAGING_ITERS_PER_TRIP,
    )
    print(f"  Max iterations (dynamic): {max_iter}  "
          f"({math.ceil(n_objects/individuals)} trips × {config.FORAGING_ITERS_PER_TRIP} iters/trip)")

    # Barra de progreso: máximo = max_iter, pero puede terminar antes
    bar = tqdm(
        total      = max_iter,
        desc       = "Foraging  ",
        unit       = "iter",
        ncols      = 72,
        colour     = "yellow",
    )
    bar.set_postfix(obj=f"0/{n_objects}")
    last_t = [0]

    def _cb(t: int, total: int, delivered: int) -> None:
        bar.update(t - last_t[0])
        bar.set_postfix(obj=f"{delivered}/{n_objects}")
        last_t[0] = t

    t0 = time.time()
    report, objects_report, metrics = run(
        n_objects, individuals, r_r, o_r, a_r, i_r, animation,
        progress_callback=_cb,
    )
    # Cerrar la barra al número real de iteraciones
    bar.update(report.shape[0] - last_t[0])
    bar.set_postfix(obj=f"{metrics['delivered']}/{n_objects}")
    bar.close()
    elapsed = time.time() - t0

    _print_results_foraging(
        metrics, elapsed, report.shape[0], max_iter,
        individuals, n_objects, r_r, o_r, a_r,
    )

    np.save("foraging_report",         report)
    np.save("foraging_objects_report", objects_report)

    return report, objects_report, metrics


def statistical_run(
    replicas:    int,
    n_objects:   Optional[int]   = None,
    individuals: Optional[int]   = None,
    r_r:         Optional[float] = None,
    o_r:         Optional[float] = None,
    a_r:         Optional[float] = None,
    i_r:         Optional[float] = None,
) -> tuple:
    """
    Ejecuta múltiples réplicas de foraging con barra de progreso y tabla estadística.

    Cada réplica usa config.SEED + replica_index como semilla.

    Args:
        replicas:    Número de réplicas a ejecutar.
        n_objects, individuals, r_r, o_r, a_r: ídem single_run().

    Returns:
        metrics_report : Métricas [f1–f6] por réplica, shape (R, 6).
        running_mean   : Promedio acumulado de métricas, shape (R, 6).
        final_mean     : Media global de métricas, shape (6,).
    """
    def _int(p, v):
        if v is not None:
            return v
        while True:
            try:
                return int(input(p))
            except ValueError:
                print("  ✗ Ingresa un número entero.")

    def _float(p, v):
        if v is not None:
            return v
        while True:
            try:
                return float(input(p))
            except ValueError:
                print("  ✗ Ingresa un número (e.g. 0.5).")

    n_objects   = _int  ("Objects: ",               n_objects)
    individuals = _int  ("Individuals: ",             individuals)
    r_r         = _float("Repulsion radius (m): ",    r_r)
    o_r         = _float("Orientation radius (m): ",  o_r)
    a_r         = _float("Attraction radius (m): ",   a_r)
    i_r         = _float("Influence radius (m): ",    i_r)

    max_iter = max(
        config.FORAGING_MIN_ITER,
        math.ceil(n_objects / max(individuals, 1)) * config.FORAGING_ITERS_PER_TRIP,
    )
    metrics_report = np.zeros((replicas, 6))
    running_mean   = np.zeros((replicas, 6))

    # Barra exterior: progreso de réplicas
    rep_bar = tqdm(
        total      = replicas,
        desc       = "Replicas  ",
        unit       = "rep",
        ncols      = 72,
        colour     = "cyan",
    )
    rep_bar.set_postfix(f1="—", obj=f"0/{n_objects}")

    t0 = time.time()

    for r in range(replicas):
        iter_bar = tqdm(
            total      = max_iter,
            desc       = f"  Rep {r+1:>3}/{replicas}",
            unit       = "iter",
            ncols      = 72,
            leave      = False,
            colour     = "yellow",
        )
        last_t = [0]

        def _cb(t: int, total: int, delivered: int, _b=iter_bar, _l=last_t) -> None:
            _b.update(t - _l[0])
            _b.set_postfix(obj=f"{delivered}/{n_objects}")
            _l[0] = t

        _, _, metrics = run(
            n_objects, individuals, r_r, o_r, a_r, i_r,
            animation=False,
            seed=config.SEED + r,
            progress_callback=_cb,
        )
        iter_bar.close()

        metrics_report[r] = [
            metrics["f1"], metrics["f2"], metrics["f3"],
            metrics["f4"], metrics["f5"], metrics["f6"],
        ]
        rep_bar.set_postfix(f1=metrics["f1"], obj=f"{metrics['delivered']}/{n_objects}")
        rep_bar.update(1)

    rep_bar.close()
    elapsed = time.time() - t0

    final_mean = np.mean(metrics_report, axis=0)
    for r in range(replicas):
        running_mean[r] = np.mean(metrics_report[:r+1], axis=0)

    _print_stats_foraging(metrics_report, elapsed, replicas, n_objects)

    np.save("foraging_metrics_report", metrics_report)
    np.save("foraging_running_mean",   running_mean)
    np.save("foraging_final_mean",     final_mean)

    return metrics_report, running_mean, final_mean
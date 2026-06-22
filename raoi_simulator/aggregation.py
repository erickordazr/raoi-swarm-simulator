"""
Simulación de tarea de agregación con el modelo RAOI.

En la tarea de agregación el enjambre debe localizar una fuente de
influencia ubicada en el área y converger hacia ella. La métrica
principal es f1: el tiempo (en iteraciones) en que una fracción
config.LOCALIZATION_THRESHOLD del enjambre alcanza el radio de la fuente.

El loop principal orquesta cuatro etapas por iteración:
  1. Sensado: detección de paredes y vecinos por zona RAOI.
  2. Comportamiento: cálculo de vectores y dirección resultante.
  3. Dinámica: integración RK4 del modelo diferencial.
  4. Registro: almacenamiento del estado en el reporte.

Referencia:
  Ordaz-Rivas et al. (2018). Collective Tasks for a Flock of Robots
  Using Influence Factor. J. Intelligent & Robotic Systems.

  Ordaz-Rivas & Torres-Treviño (2024). Improving performance in swarm
  robots using multi-objective optimization. Mathematics and Computers
  in Simulation, 223, 433–457.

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
    detect_influence,
    select_voltage,
)
from .dynamics import DynamicsConstants, integrate_robot
from .environment import detect_walls


# ══════════════════════════════════════════════════════════════════════════════
# Simulación principal
# ══════════════════════════════════════════════════════════════════════════════

def run(
    iterations: int,
    individuals: int,
    r_r: float,
    o_r: float,
    a_r: float,
    i_r: float,
    animation: bool,
    seed: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Ejecuta la simulación de tarea de agregación con el modelo RAOI.

    El enjambre parte de una zona de spawn en la esquina suroeste del área
    y debe localizar la fuente de influencia ubicada en (0.75·L, 0.75·L).

    Parámetros de zona (r_r, o_r, r_a) se suman al radio físico del robot
    (config.ROBOT_BODY_RADIUS) para obtener los radios efectivos de percepción.
    La separación mínima en el spawn se ajusta automáticamente a
    max(SPAWN_MIN_SEPARATION, 2·r_repulsion) para evitar arranques en zona R.

    Args:
        iterations:  Número de pasos de tiempo de la simulación.
        individuals: Número de robots en el enjambre.
        r_r:  Radio adicional de repulsión   (m, se suma a ROBOT_BODY_RADIUS).
        o_r:  Radio adicional de orientación (m, se suma a ROBOT_BODY_RADIUS).
        a_r:  Radio adicional de atracción   (m, se suma a ROBOT_BODY_RADIUS).
        i_r:  Radio de la zona de influencia (m).
        animation: Si True, reproduce la animación Pygame al terminar.
        seed: Semilla aleatoria. None → usa config.SEED.
        progress_callback: Función opcional f(t, total) llamada al final de
              cada iteración. Usada por single_run() para actualizar tqdm.
              None → sin reporte de progreso (modo silencioso).

    Returns:
        report  : Estado completo del enjambre, shape (iterations, N, 8).
                  Columnas: [x, y, z, theta, theta_deg, v, omega, state].
                  El reporte refleja el estado POST-integración de cada paso.
        data    : Estadísticas en 3 snapshots (t=0, t_mid, t_final),
                  shape (3, 5). Columnas: [mean_x, mean_y, std_x, std_y, area].
        metrics : Dict de métricas de desempeño (ver metrics.compute_all).
    """
    _seed = seed if seed is not None else config.SEED
    random.seed(_seed)
    np.random.seed(_seed)

    # ── Parámetros del escenario ──────────────────────────────────────────────
    area_limits        = config.AREA_LIMITS
    influence_position = config.INFLUENCE_POSITION
    weights            = config.RAOI_WEIGHTS
    fov                = config.RAOI_FOV
    voltages           = config.VOLTAGE

    r_repulsion   = config.ROBOT_BODY_RADIUS + r_r
    r_orientation = config.ROBOT_BODY_RADIUS + o_r
    r_attraction  = config.ROBOT_BODY_RADIUS + a_r
    r_influence   = i_r

    # ── Constantes dinámicas precalculadas ────────────────────────────────────
    dyn = DynamicsConstants()

    # ── Arreglos de estado ────────────────────────────────────────────────────
    C              = np.zeros((individuals, 6))
    report         = np.zeros((iterations, individuals, 8))
    state_detected = np.zeros((iterations, individuals))
    free_iters     = np.zeros(individuals, dtype=int)
    state_prev     = np.full(individuals, -1, dtype=int)

    index_mid = min(round(iterations / 2), iterations - 2)

    # ── Posicionamiento inicial ───────────────────────────────────────────────
    # Los robots spawnean dentro del cuadrado SW que se dibuja en la animacion.
    # spawn_side = AGGREGATION_SPAWN_SIDE (configurable), ampliado si el numero
    # de robots lo requiere para respetar la separacion minima.
    spawn_separation = max(config.SPAWN_MIN_SEPARATION, 2.0 * r_repulsion)
    spawn_area_min   = individuals * (spawn_separation ** 2) / 0.5
    spawn_side       = max(
        config.AGGREGATION_SPAWN_SIDE,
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
                safe = sum(
                    1 for j in range(i)
                    if math.sqrt((C[i, 0] - C[j, 0])**2 +
                                 (C[i, 1] - C[j, 1])**2) > spawn_separation
                )
                if safe == i:
                    placed = True
                    break
            if not placed:
                raise ValueError(
                    f"No se pudo ubicar el robot {i} con separación mínima de "
                    f"{spawn_separation:.3f} m en {config.SPAWN_MAX_ATTEMPTS} intentos. "
                    f"Reduce el número de robots, aumenta el área de spawn o reduce r_r."
                )
        C[i, 2] = 0.0
        C[i, 3] = wrap_angle(random.uniform(0.0, 2 * math.pi))
        C[i, 4] = 0.0
        C[i, 5] = 0.0

    dir_explore = C[:, 3].copy()

    # ── Loop principal ────────────────────────────────────────────────────────
    for t in range(iterations):
        desired_voltages = np.zeros((individuals, 2))
        desired_thetas   = np.zeros(individuals)

        for i in range(individuals):
            noise = abs(np.random.normal(0.0, 0.005))
            theta_before = C[i, 3]

            # Sensado del entorno
            walls     = detect_walls(C[i, :2], r_repulsion, area_limits)
            neighbors = detect_neighbors(
                i, C, r_repulsion, r_orientation, r_attraction, fov, len(walls)
            )
            inf_dist, inf_angle, inf_detected = detect_influence(
                C[i, :2], C[i, 3],
                influence_position, r_influence,
                fov, neighbors["n_rep"], len(walls),
            )

            # Construcción de vectores RAOI activos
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

            if inf_detected:
                active["I"] = (math.cos(inf_angle), math.sin(inf_angle))

            # Estado dominante para visualización y métricas
            if active.get("R"):
                state_now = 1
            elif inf_detected:
                state_now = 4
            elif neighbors["n_att"] > 0:
                state_now = 2
            elif neighbors["n_ori"] > 0:
                state_now = 3
            else:
                state_now = 0
            state_detected[t, i] = state_now

            # Actualización del contador de exploración libre
            if state_now == 0:
                free_iters[i] += 1
            else:
                free_iters[i] = 0

            # Dirección resultante
            if active:
                new_theta        = combined_direction(C[i, 3], active, weights)
                C[i, 3]          = new_theta
                dir_explore[i]   = wrap_angle(new_theta)
                desired_thetas[i] = new_theta
            else:
                # Transición a estado libre: reiniciar dirección de exploración
                if state_prev[i] != 0 and state_prev[i] != -1:
                    dir_explore[i] = wrap_angle(
                        C[i, 3] + np.random.normal(0.0, config.DIREXP_RESET_NOISE)
                    )

                # Random walk tardío: activar tras EXPLORE_FREE_ITERS pasos libres
                if free_iters[i] >= config.EXPLORE_FREE_ITERS:
                    dir_explore[i] = wrap_angle(
                        dir_explore[i] + np.random.normal(0.0, config.EXPLORE_TURN_NOISE)
                    )

                xT = 0.5 * math.cos(C[i, 3]) + 0.5 * math.cos(dir_explore[i])
                yT = 0.5 * math.sin(C[i, 3]) + 0.5 * math.sin(dir_explore[i])
                C[i, 3]           = wrap_angle(math.atan2(yT, xT))
                desired_thetas[i] = dir_explore[i]

            state_prev[i] = state_now

            desired_voltages[i] = select_voltage(
                active,
                desired_thetas[i], theta_before,
                inf_dist, r_influence, noise, voltages,
            )

        # Integración dinámica y corrección de rebote
        for i in range(individuals):
            C[i], bounced = integrate_robot(
                C[i], desired_voltages[i], dyn, r_repulsion, area_limits,
            )
            if bounced:
                dir_explore[i] = C[i, 3]

        # Registro del estado post-integración
        report[t, :, 0] = C[:, 0]
        report[t, :, 1] = C[:, 1]
        report[t, :, 2] = C[:, 2]
        report[t, :, 3] = C[:, 3]
        report[t, :, 4] = np.degrees(C[:, 3])
        report[t, :, 5] = C[:, 4]
        report[t, :, 6] = C[:, 5]
        report[t, :, 7] = state_detected[t, :]

        if progress_callback is not None:
            progress_callback(t, iterations)

    # ── Métricas y snapshots ──────────────────────────────────────────────────
    metrics_result = mtr.compute_all(report, influence_position, r_influence)

    snap_indices = [0, index_mid, iterations - 1]
    data = np.zeros((3, 5))
    for k, idx in enumerate(snap_indices):
        s        = mtr.snapshot_stats(report[idx, :, :2])
        data[k]  = [s["mean_x"], s["mean_y"], s["std_x"], s["std_y"], s["area"]]

    # ── Animación ─────────────────────────────────────────────────────────────
    if animation:
        env = {
            "area_limits":        area_limits,
            "influence_position": influence_position,
            "influence_radius":   r_influence,
        }
        print("Simulation complete. Starting animation...")
        viz.animate_report(
            report, env,
            interval     = config.ANIMATION_INTERVAL,
            show_zones   = config.SHOW_ZONES,
            show_trail   = config.SHOW_TRAIL,
            trail_length = config.TRAIL_LENGTH,
            save_path    = config.VIDEO_SAVE_PATH,
            screen_size  = config.SCREEN_SIZE,
        )

    return report, data, metrics_result


# ══════════════════════════════════════════════════════════════════════════════
# Utilidad de impresión de resultados
# ══════════════════════════════════════════════════════════════════════════════

def _print_results_aggregation(
    metrics:     dict,
    elapsed:     float,
    iterations:  int,
    individuals: int,
    r_r: float, o_r: float, a_r: float, i_r: float,
) -> None:
    """
    Imprime tabla de resultados de una simulación de agregación.

    Args:
        metrics:    Dict de métricas (ver metrics.compute_all).
        elapsed:    Tiempo de ejecución en segundos.
        iterations: Número de iteraciones ejecutadas.
        individuals: Número de robots.
        r_r, o_r, a_r, i_r: Radios RAOI usados.
    """
    W = 50
    sep = "━" * W
    tag = "✓" if metrics["completion_time"] < iterations else "✗ (no convergió)"
    print(f"\n{sep}")
    print(f"  RAOI — Aggregation Task · Results")
    print(sep)
    print(f"  N robots      : {individuals:>4}      Iterations   : {iterations:>6}")
    print(f"  r_repulsion   : {r_r:.3f} m    r_orientation: {o_r:.3f} m")
    print(f"  r_attraction  : {a_r:.3f} m    r_influence  : {i_r:.3f} m")
    print(sep)
    print(f"  completion_time          : {metrics['completion_time']:>6}  {tag}")
    print(f"  success_fraction         : {metrics['success_fraction']:>9.3f}")
    print(f"  swarm_area_mean          : {metrics['swarm_area_mean']:>9.3f} m²")
    print(f"  max_simultaneous_outliers: {metrics['max_simultaneous_outliers']:>6.0f}")
    print(f"  cohesion_mean            : {metrics['cohesion_mean']:>9.3f} m")
    print(f"  cohesion_final           : {metrics['cohesion_final']:>9.3f} m")
    print(f"  mean_speed               : {metrics['mean_speed']:>9.3f} m/s")
    print(sep)
    ms_iter = elapsed / iterations * 1000
    print(f"  Runtime : {elapsed:.2f} s   ({ms_iter:.1f} ms/iter)")
    print(f"{sep}\n")


def _print_stats_aggregation(
    metrics_report: np.ndarray,
    elapsed:        float,
    replicas:       int,
) -> None:
    """
    Imprime tabla estadística de resultados de múltiples réplicas de agregación.

    Args:
        metrics_report: Métricas por réplica, shape (R, 4). Cols: f1,f2,f3,f4.
        elapsed:        Tiempo total de ejecución en segundos.
        replicas:       Número de réplicas ejecutadas.
    """
    W = 50
    sep = "━" * W
    mean = np.mean(metrics_report, axis=0)
    std  = np.std(metrics_report,  axis=0)
    best = np.min(metrics_report[:, 0])   # mejor f1

    print(f"\n{sep}")
    print(f"  RAOI — Aggregation · Statistical Results ({replicas} replicas)")
    print(sep)
    print(f"  {'Metric':<26} {'Mean':>8}  {'Std':>8}")
    print(f"  {'─'*26} {'─'*8}  {'─'*8}")
    print(f"  {'f1  Localization iter':<26} {mean[0]:>8.1f}  {std[0]:>8.1f}")
    print(f"  {'f2  Mean swarm area (m²)':<26} {mean[1]:>8.3f}  {std[1]:>8.3f}")
    print(f"  {'f3  Max robots out':<26} {mean[2]:>8.1f}  {std[2]:>8.1f}")
    print(f"  {'f4  N robots':<26} {mean[3]:>8.0f}  {std[3]:>8.0f}")
    print(sep)
    print(f"  Best f1 across replicas : {best:.0f} iters")
    print(f"  Avg runtime / replica   : {elapsed / replicas:.2f} s")
    print(f"  Total runtime           : {elapsed:.2f} s")
    print(f"{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Runners
# ══════════════════════════════════════════════════════════════════════════════

def single_run(
    iterations:  Optional[int]   = None,
    individuals: Optional[int]   = None,
    r_r:         Optional[float] = None,
    o_r:         Optional[float] = None,
    a_r:         Optional[float] = None,
    i_r:         Optional[float] = None,
    animation:   Optional[bool]  = None,
) -> tuple:
    """
    Ejecuta una simulación simple con barra de progreso y tabla de resultados.

    Todos los parámetros son opcionales: si no se proporcionan, se
    solicitan por consola.

    Args:
        iterations:    Número de iteraciones.
        individuals:   Número de robots.
        r_r, o_r, a_r: Radios adicionales RAOI (m).
        i_r:           Radio de influencia (m).
        animation:     True para mostrar animación al terminar.

    Returns:
        (report, data, metrics) — ídem aggregation.run().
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

    iterations  = _int  ("Iterations: ",             iterations)
    individuals = _int  ("Individuals: ",            individuals)
    r_r         = _float("Repulsion radius (m): ",   r_r)
    o_r         = _float("Orientation radius (m): ", o_r)
    a_r         = _float("Attraction radius (m): ",  a_r)
    i_r         = _float("Influence radius (m): ",   i_r)
    animation   = _bool ("Animation? (YES/NO): ",    animation)

    # Barra de progreso de iteraciones
    bar = tqdm(
        total      = iterations,
        desc       = "Aggregation",
        unit       = "iter",
        ncols      = 72,
        colour     = "green",
    )

    def _cb(t: int, total: int) -> None:
        bar.update(1)

    t0 = time.time()
    report, data, metrics = run(
        iterations, individuals, r_r, o_r, a_r, i_r, animation,
        progress_callback=_cb,
    )
    bar.close()
    elapsed = time.time() - t0

    _print_results_aggregation(metrics, elapsed, iterations, individuals,
                               r_r, o_r, a_r, i_r)

    np.save("report",  report)
    np.save("data",    data)
    np.save("metrics", np.array(list(metrics.values())))
    return report, data, metrics


def statistical_run(
    replicas:    int,
    iterations:  Optional[int]   = None,
    individuals: Optional[int]   = None,
    r_r:         Optional[float] = None,
    o_r:         Optional[float] = None,
    a_r:         Optional[float] = None,
    i_r:         Optional[float] = None,
) -> tuple:
    """
    Ejecuta múltiples réplicas con barra de progreso y tabla estadística final.

    Cada réplica usa config.SEED + replica_index como semilla.

    Args:
        replicas:    Número de réplicas a ejecutar.
        iterations, individuals, r_r, o_r, a_r, i_r: ídem single_run().

    Returns:
        data_report   : Estadísticas de snapshots por réplica, shape (R, 3, 5).
        data_mean     : Media de data_report sobre réplicas, shape (3, 5).
        metrics_report: Métricas [f1,f2,f3,f4] por réplica, shape (R, 4).
        running_mean  : Promedio acumulado de métricas, shape (R, 4).
        final_mean    : Media global de métricas, shape (4,).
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

    iterations  = _int  ("Iterations: ",             iterations)
    individuals = _int  ("Individuals: ",            individuals)
    r_r         = _float("Repulsion radius (m): ",   r_r)
    o_r         = _float("Orientation radius (m): ", o_r)
    a_r         = _float("Attraction radius (m): ",  a_r)
    i_r         = _float("Influence radius (m): ",   i_r)

    data_report    = np.zeros((replicas, 3, 5))
    metrics_report = np.zeros((replicas, 4))
    running_mean   = np.zeros((replicas, 4))

    # Barra exterior: progreso de réplicas
    rep_bar = tqdm(
        total      = replicas,
        desc       = "Replicas  ",
        unit       = "rep",
        ncols      = 72,
        colour     = "cyan",
    )
    rep_bar.set_postfix(ct="—")

    t0 = time.time()

    for r in range(replicas):
        # Barra interior: progreso de iteraciones de esta réplica
        iter_bar = tqdm(
            total      = iterations,
            desc       = f"  Rep {r+1:>3}/{replicas}",
            unit       = "iter",
            ncols      = 72,
            leave      = False,
            colour     = "green",
        )

        def _cb(t: int, total: int, _b=iter_bar) -> None:
            _b.update(1)

        _, data, metrics = run(
            iterations, individuals, r_r, o_r, a_r, i_r,
            animation=False,
            seed=config.SEED + r,
            progress_callback=_cb,
        )
        iter_bar.close()

        data_report[r]    = data
        metrics_report[r] = [metrics["completion_time"], metrics["swarm_area_mean"],
                              metrics["max_simultaneous_outliers"], metrics["success_fraction"]]
        rep_bar.set_postfix(ct=metrics["completion_time"])
        rep_bar.update(1)

    rep_bar.close()
    elapsed = time.time() - t0

    data_mean  = np.mean(data_report, axis=0)
    final_mean = np.mean(metrics_report, axis=0)
    for r in range(replicas):
        running_mean[r] = np.mean(metrics_report[:r+1], axis=0)

    _print_stats_aggregation(metrics_report, elapsed, replicas)

    np.save("data_report",    data_report)
    np.save("data_mean",      data_mean)
    np.save("metrics_report", metrics_report)
    np.save("running_mean",   running_mean)
    np.save("final_mean",     final_mean)

    return data_report, data_mean, metrics_report, running_mean, final_mean
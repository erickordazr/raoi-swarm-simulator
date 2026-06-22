# -*- coding: utf-8 -*-
"""
Métricas de desempeño del enjambre RAOI.

Implementa las funciones objetivo para evaluar el desempeño del enjambre
en las cuatro tareas del simulador: aggregation, foraging, farming y
prey-predator.

Convención de nombres:
  Todas las métricas usan nombres descriptivos (sin codigos f1-f6).
  Las 4 tareas comparten un núcleo común de 5 métricas con la misma
  definición exacta:
    completion_time  — iteración de finalización de la tarea
    success_fraction — fracción de unidades de tarea completadas
    cohesion_mean    — distancia media al centroide durante la corrida
    swarm_area_mean  — área elíptica media del enjambre durante la corrida
    mean_speed       — velocidad lineal media de todos los robots

Las funciones son stateless: reciben el reporte completo de la simulación
y devuelven diccionarios. Esto permite su uso desde cualquier script de
análisis sin dependencia del estado interno del simulador.

Referencias:
  Ordaz-Rivas et al. (2018). Collective Tasks for a Flock of Robots
  Using Influence Factor. J. Intelligent & Robotic Systems.

  Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
  based on repulsion, attraction and influence. Autonomous Robots.

  Ordaz-Rivas & Torres-Treviño (2024). Improving performance in swarm
  robots using multi-objective optimization. Mathematics and Computers
  in Simulation, 223, 433–457.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import math

import numpy as np

from . import config


# ══════════════════════════════════════════════════════════════════════════════
# Funciones auxiliares compartidas
# ══════════════════════════════════════════════════════════════════════════════

def cohesion(positions: np.ndarray) -> float:
    """
    Calcula la cohesión del enjambre como distancia media al centroide.

    Una cohesión baja indica enjambre compacto; alta indica dispersión.
    Definición según Ordaz-Rivas et al. (2018).

    Args:
        positions: Posiciones de los robots, shape (N, 2).

    Returns:
        Distancia media al centroide (m).
    """
    centroid  = np.mean(positions, axis=0)
    distances = np.linalg.norm(positions - centroid, axis=1)
    return float(np.mean(distances))


def swarm_area(positions: np.ndarray) -> float:
    """
    Estima el área ocupada por el enjambre como elipse de desviaciones estándar.

    Área = π · σ_x · σ_y (aproximación elíptica, Ordaz-Rivas et al. 2018).
    Acotada a config.AREA_COVERAGE_MAX_FRACTION del área total del escenario.

    Args:
        positions: Posiciones de los robots, shape (N, 2).

    Returns:
        Área estimada (m²).
    """
    centroid = np.mean(positions, axis=0)
    std_x    = math.sqrt(float(np.mean((positions[:, 0] - centroid[0])**2)))
    std_y    = math.sqrt(float(np.mean((positions[:, 1] - centroid[1])**2)))
    area     = math.pi * std_x * std_y
    max_area = (config.AREA_LIMITS**2) * config.AREA_COVERAGE_MAX_FRACTION
    return min(area, max_area)


def localization_time(
    report: np.ndarray,
    influence_position: list,
    influence_radius: float,
    threshold: float = config.LOCALIZATION_THRESHOLD,
    stimulus_radius: float = 0.0,
) -> int:
    """
    Iteración en que la fracción 'threshold' del enjambre alcanzó la fuente.

    El umbral de llegada usa el rango efectivo de detección ri + rs:
    un robot se considera "en la fuente" cuando está dentro de
    influence_radius + stimulus_radius. Con stimulus_radius=0 se recupera
    el comportamiento original. Según Ordaz-Rivas et al. (2021).

    Args:
        report:             Estado completo, shape (iterations, N, 8).
        influence_position: Posición [x, y] de la fuente.
        influence_radius:   Radio sensorial del robot r_I (m).
        threshold:          Fracción mínima del enjambre (default config).
        stimulus_radius:    Radio físico del estímulo r_s (m). Default 0.

    Returns:
        Iteración de localización, o iterations si el umbral no se alcanzó.
    """
    iterations, n_robots, _ = report.shape
    inf_pos         = np.array(influence_position)
    effective_range = influence_radius + stimulus_radius

    for t in range(iterations):
        distances = np.linalg.norm(report[t, :, :2] - inf_pos, axis=1)
        if np.sum(distances < effective_range) / n_robots >= threshold:
            return t

    return iterations


def snapshot_stats(positions: np.ndarray) -> dict:
    """
    Calcula estadísticas de posición para un instante de tiempo único.

    Usado por la simulación para los 3 snapshots canónicos
    (t=0, t_medio, t_final).

    Args:
        positions: Posiciones de los robots, shape (N, 2).

    Returns:
        Dict con 'mean_x', 'mean_y', 'std_x', 'std_y', 'area'.
    """
    mean_x = float(np.mean(positions[:, 0]))
    mean_y = float(np.mean(positions[:, 1]))
    std_x  = float(np.std(positions[:, 0]))
    std_y  = float(np.std(positions[:, 1]))
    area   = swarm_area(positions)
    return {
        "mean_x": mean_x,
        "mean_y": mean_y,
        "std_x":  std_x,
        "std_y":  std_y,
        "area":   area,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de la tarea de AGGREGATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_all(
    report: np.ndarray,
    influence_position: list,
    influence_radius: float,
    stimulus_radius: float = 0.0,
) -> dict:
    """
    Calcula todas las métricas de desempeño de la tarea de aggregation.

    Métricas del núcleo común:
      completion_time         — primera iteración en que ≥ LOCALIZATION_THRESHOLD
                                del enjambre alcanza la fuente de influencia.
      success_fraction        — fracción del enjambre dentro de la fuente en la
                                última iteración.
      cohesion_mean           — distancia media al centroide durante la corrida.
      swarm_area_mean         — área elíptica media del enjambre (m²).
      mean_speed              — velocidad lineal media de todos los robots (m/s).

    Métricas específicas de aggregation:
      max_simultaneous_outliers — máximo de robots fuera de la zona de influencia
                                  en una sola iteración. Un valor alto indica que
                                  el enjambre nunca convergió de forma estable.
      cohesion_final          — cohesión en la última iteración (instantánea).

    Args:
        report:             Estado completo, shape (iterations, N, 8).
        influence_position: Posición [x, y] de la fuente.
        influence_radius:   Radio sensorial del robot r_I (m).
        stimulus_radius:    Radio físico del estímulo r_s (m). Default 0.

    Returns:
        Dict con las métricas descritas arriba.
    """
    iterations, n_robots, _ = report.shape
    inf_pos         = np.array(influence_position)
    threshold       = config.LOCALIZATION_THRESHOLD
    effective_range = influence_radius + stimulus_radius

    completion_time = iterations
    ct_found        = False
    areas           = np.zeros(iterations)
    cohs            = np.zeros(iterations)
    max_out         = 0

    for t in range(iterations):
        positions = report[t, :, :2]
        distances = np.linalg.norm(positions - inf_pos, axis=1)

        if not ct_found:
            if np.sum(distances < effective_range) / n_robots >= threshold:
                completion_time = t
                ct_found        = True

        max_out  = max(max_out, int(np.sum(distances >= effective_range)))
        areas[t] = swarm_area(positions)
        cohs[t]  = cohesion(positions)

    # success_fraction: fracción dentro de la fuente en la última iteración
    last_distances   = np.linalg.norm(report[-1, :, :2] - inf_pos, axis=1)
    success_fraction = float(np.sum(last_distances < effective_range) / n_robots)

    mean_speed = float(np.mean(report[:, :, 5]))

    return {
        "completion_time":           completion_time,
        "success_fraction":          success_fraction,
        "cohesion_mean":             float(np.mean(cohs)),
        "cohesion_final":            float(cohs[-1]),
        "swarm_area_mean":           float(np.mean(areas)),
        "mean_speed":                mean_speed,
        "max_simultaneous_outliers": float(max_out),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de la tarea de FORAGING
# ══════════════════════════════════════════════════════════════════════════════

def foraging_metrics(
    report:            np.ndarray,
    objects_report:    np.ndarray,
    collected_objects: np.ndarray,
    n_objects:         int,
    individuals:       int,
    iterations:        int,
    last_delivery_t:   int,
    delivered:         np.ndarray,
) -> dict:
    """
    Calcula las métricas de desempeño de la tarea de foraging.

    Métricas del núcleo común:
      completion_time       — primera iteración en que todos los objetos fueron
                              entregados, o `iterations` si no se completó.
      success_fraction      — fracción de objetos entregados al finalizar.
      cohesion_mean         — distancia media al centroide durante la corrida.
      swarm_area_mean       — área elíptica media del enjambre (m²).
      mean_speed            — velocidad lineal media de todos los robots (m/s).

    Métricas específicas de foraging:
      mean_transport_fraction — fracción de iteraciones-robot gastadas en
                                transporte activo (carrying → nest). Proxy de
                                carga de trabajo. Minimizar.
      idle_fraction         — fracción de iteraciones sin ningún robot
                              transportando activamente (1 - actividad). Si es
                              alto, el enjambre pasa mucho tiempo buscando o
                              reagrupándose sin transportar. Minimizar.
      load_balance_std      — desviación estándar de objetos recolectados por
                              robot. 0 = carga perfectamente balanceada.
                              Minimizar.
      objects_undelivered   — objetos no entregados al finalizar. Minimizar.
      mean_search_time      — iteraciones medias buscando un objeto antes de
                              encontrarlo. Si es alto, el cuello de botella
                              está en la exploración, no en el transporte.
      mean_delivery_time    — iteraciones medias transportando un objeto desde
                              la recogida hasta el nest. Complementa a
                              mean_search_time para diagnosticar el cuello de
                              botella exacto de la tarea.

    Args:
        report:            Estado del enjambre, shape (T, N, 8).
        objects_report:    Posiciones de objetos, shape (T, O, 2).
        collected_objects: Array (N, 4): [delivery_iters, search_iters,
                           n_collected, total_iters].
        n_objects:         Número total de objetos.
        individuals:       Número de robots.
        iterations:        Iteraciones reales ejecutadas.
        last_delivery_t:   Iteración de la última entrega (o iterations si
                           no se completó la tarea).
        delivered:         Array booleano (O,): True si el objeto fue entregado.

    Returns:
        Dict con las métricas descritas arriba.
    """
    n_delivered     = int(np.sum(delivered))
    n_not_delivered = n_objects - n_delivered

    # ── Núcleo común ──────────────────────────────────────────────────────────
    completion_time  = last_delivery_t if n_delivered == n_objects else iterations
    success_fraction = n_delivered / max(n_objects, 1)

    cohs  = np.array([cohesion(report[t, :, :2]) for t in range(iterations)])
    areas = np.array([swarm_area(report[t, :, :2]) for t in range(iterations)])
    mean_speed = float(np.mean(report[:, :, 5]))

    # ── Específicas de foraging ───────────────────────────────────────────────
    total_transport    = float(np.sum(collected_objects[:, 0]))
    mean_transport_fraction = total_transport / max(iterations * individuals, 1)

    active_iters = int(np.sum(np.any(report[:, :, 7] == 4, axis=1)))
    idle_fraction = 1.0 - (active_iters / max(iterations, 1))

    load_balance_std = float(np.std(collected_objects[:, 2]))

    # search_time y delivery_time: medias sobre robots que recolectaron algo
    robots_active = collected_objects[:, 2] > 0
    if np.any(robots_active):
        mean_search_time   = float(np.mean(
            collected_objects[robots_active, 1] /
            collected_objects[robots_active, 2]
        ))
        mean_delivery_time = float(np.mean(
            collected_objects[robots_active, 0] /
            collected_objects[robots_active, 2]
        ))
    else:
        mean_search_time   = float(iterations)
        mean_delivery_time = float(iterations)

    return {
        "completion_time":        completion_time,
        "success_fraction":       float(success_fraction),
        "cohesion_mean":          float(np.mean(cohs)),
        "swarm_area_mean":        float(np.mean(areas)),
        "mean_speed":             mean_speed,
        "mean_transport_fraction": mean_transport_fraction,
        "idle_fraction":          idle_fraction,
        "load_balance_std":       load_balance_std,
        "objects_undelivered":    float(n_not_delivered),
        "mean_search_time":       mean_search_time,
        "mean_delivery_time":     mean_delivery_time,
        "delivered":              n_delivered,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de la tarea de FARMING
# ══════════════════════════════════════════════════════════════════════════════

def farming_metrics(
    report:            np.ndarray,
    objects_report:    np.ndarray,
    collected_objects: np.ndarray,
    n_objects:         int,
    individuals:       int,
    iterations:        int,
    last_delivery_t:   int,
    delivered:         np.ndarray,
    n_plots:           int,
) -> dict:
    """
    Calcula las métricas de desempeño de la tarea de farming.

    Mismas métricas del núcleo común y específicas que foraging_metrics(),
    más una métrica exclusiva de farming:

      plot_balance_std — desviación estándar del número de objetos
                         recolectados por parcela. Revela si alguna
                         parcela quedó desatendida, algo que load_balance_std
                         (por robot) no puede mostrar porque un robot puede
                         cambiar de parcela durante la corrida. 0 = todas las
                         parcelas recibieron la misma atención. Minimizar.

    Args:
        report:            Estado del enjambre, shape (T, N, 8).
        objects_report:    Posiciones de objetos, shape (T, O, 2).
        collected_objects: Array (N, 4): [delivery_iters, search_iters,
                           n_collected, total_iters].
        n_objects:         Número total de objetos.
        individuals:       Número de robots.
        iterations:        Iteraciones reales ejecutadas.
        last_delivery_t:   Iteración de la última entrega (o iterations si
                           no se completó la tarea).
        delivered:         Array booleano (O,): True si el objeto fue entregado.
        n_plots:           Número de parcelas en el escenario. Los objetos se
                           distribuyeron uniformemente entre parcelas al inicio
                           (floor(n_objects/n_plots) por parcela), por lo que
                           la asignación original se puede reconstruir aquí.

    Returns:
        Dict con las mismas claves que foraging_metrics() más 'plot_balance_std'.
    """
    # Reutilizar toda la lógica de foraging
    base = foraging_metrics(
        report            = report,
        objects_report    = objects_report,
        collected_objects = collected_objects,
        n_objects         = n_objects,
        individuals       = individuals,
        iterations        = iterations,
        last_delivery_t   = last_delivery_t,
        delivered         = delivered,
    )

    # plot_balance_std: reconstruir cuántos objetos corresponden a cada parcela
    # Los objetos se distribuyeron con floor(n_objects/n_plots) por parcela
    # (+ 1 en las primeras extra = n_objects % n_plots), igual que _place_objects.
    objs_per_plot = np.zeros(n_plots, dtype=int)
    base_per_plot = n_objects // max(n_plots, 1)
    extra         = n_objects  % max(n_plots, 1)
    for p in range(n_plots):
        objs_per_plot[p] = base_per_plot + (1 if p < extra else 0)

    # Objetos entregados por parcela: los primeros objs_per_plot[0] objetos
    # son de la parcela 0, los siguientes objs_per_plot[1] de la parcela 1, etc.
    delivered_per_plot = np.zeros(n_plots)
    obj_idx = 0
    for p in range(n_plots):
        for _ in range(objs_per_plot[p]):
            if obj_idx < len(delivered):
                delivered_per_plot[p] += int(delivered[obj_idx])
            obj_idx += 1

    plot_balance_std = float(np.std(delivered_per_plot))

    base["plot_balance_std"] = plot_balance_std
    return base


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de la tarea de PREY-PREDATOR
# ══════════════════════════════════════════════════════════════════════════════

def prey_predator_metrics(
    report:       np.ndarray,
    alive_report: np.ndarray,
    n_predators:  int,
    n_preys:      int,
    capture_time: np.ndarray,
    iterations:   int,
) -> dict:
    """
    Calcula las métricas de desempeño de la tarea de prey-predator.

    Métricas del núcleo común:
      completion_time  — iteración en que la última presa fue capturada,
                         o `iterations` si no se capturaron todas.
      success_fraction — fracción de presas capturadas al finalizar.
      cohesion_mean    — distancia media al centroide de los predadores.
      swarm_area_mean  — área elíptica media del enjambre de predadores (m²).
      mean_speed       — velocidad lineal media de todos los robots (m/s).

    Métricas específicas de prey-predator:
      n_captured       — número absoluto de presas capturadas (int).
      capture_time_std — desviación estándar de los tiempos de captura
                         individuales de cada presa. Con una presa vale 0.
                         Con varias, un valor bajo indica capturas casi
                         simultáneas (enjambre disperso y paralelo); un valor
                         alto indica capturas escalonadas (enjambre secuencial).
                         Cuantifica empíricamente el tradeoff de repulsión /
                         dispersión documentado en el paper 2021b.
      predator_engagement_fraction — fracción de iteraciones-predador en estado
                         de persecución activa (estado I = influencia). Un valor
                         alto indica que el enjambre pasó la mayor parte del
                         tiempo cazando, no explorando ni dispersándose.
      dispersion       — raíz cuadrada de la varianza total de posición de los
                         predadores (√(σx² + σy²)). Complementa cohesion_mean
                         (que usa distancia al centroide) con una medida de
                         dispersión espacial isotrópica, equivalente a las
                         δx, δy del paper 2021b combinadas en un solo escalar.

    Args:
        report:       Estado completo, shape (T, N, 8). Predadores en
                      [0, n_predators), presas en [n_predators, N).
        alive_report: Estado vivo/capturada de cada presa, shape (T, n_preys).
        n_predators:  Número de robots predadores.
        n_preys:      Número de robots presa.
        capture_time: Iteración de captura de cada presa, shape (n_preys,).
                      Vale `iterations` si nunca fue capturada.
        iterations:   Número real de iteraciones ejecutadas.

    Returns:
        Dict con las métricas descritas arriba.
    """
    pred_pos = report[:, :n_predators, :2]

    cohs  = np.array([cohesion(pred_pos[t]) for t in range(iterations)])
    areas = np.array([swarm_area(pred_pos[t]) for t in range(iterations)])
    mean_speed = float(np.mean(report[:, :, 5]))

    n_captured = int(np.sum(~alive_report[-1])) if n_preys > 0 else 0

    # completion_time: iteración de la última captura si se completó
    if n_captured == n_preys:
        completion_time = int(np.max(capture_time))
    else:
        completion_time = int(iterations)

    success_fraction = n_captured / max(n_preys, 1)

    # capture_time_std: solo sobre presas efectivamente capturadas
    captured_times = capture_time[capture_time < iterations]
    capture_time_std = float(np.std(captured_times)) if len(captured_times) > 1 else 0.0

    # predator_engagement_fraction: estado I = 4 en predadores
    pred_states = report[:, :n_predators, 7]
    total_pred_iters = iterations * n_predators
    engagement = float(np.sum(pred_states == 4)) / max(total_pred_iters, 1)

    # dispersion: sqrt(var_x + var_y) sobre todas las iteraciones y predadores
    all_pred_x = pred_pos[:, :, 0].flatten()
    all_pred_y = pred_pos[:, :, 1].flatten()
    dispersion = float(math.sqrt(float(np.var(all_pred_x)) + float(np.var(all_pred_y))))

    return {
        "completion_time":               completion_time,
        "success_fraction":              float(success_fraction),
        "cohesion_mean":                 float(np.mean(cohs)),
        "swarm_area_mean":               float(np.mean(areas)),
        "mean_speed":                    mean_speed,
        "n_captured":                    n_captured,
        "capture_time_std":              capture_time_std,
        "predator_engagement_fraction":  engagement,
        "dispersion":                    dispersion,
    }
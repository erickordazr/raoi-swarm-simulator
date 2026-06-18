# -*- coding: utf-8 -*-
"""
Métricas de desempeño del enjambre RAOI.

Implementa las funciones objetivo usadas para evaluar el desempeño
del enjambre en las tareas de agregación y foraging, más métricas
auxiliares de cohesión y área ocupada.

Las funciones son stateless: reciben el reporte completo de la simulación
y devuelven escalares o diccionarios. Esto permite su uso desde cualquier
script de análisis sin dependencia del estado interno del simulador.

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
    f1: Iteración en que la fracción 'threshold' del enjambre alcanzó la fuente.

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
    inf_pos        = np.array(influence_position)
    effective_range = influence_radius + stimulus_radius

    for t in range(iterations):
        distances = np.linalg.norm(report[t, :, :2] - inf_pos, axis=1)
        if np.sum(distances < effective_range) / n_robots >= threshold:
            return t

    return iterations


def mean_area(report: np.ndarray) -> float:
    """
    f2: Área media ocupada por el enjambre a lo largo de la simulación.

    Promedio de swarm_area() sobre todas las iteraciones. Un f2 bajo
    indica que el enjambre permaneció compacto durante la búsqueda.

    Args:
        report: Estado completo, shape (iterations, N, 8).

    Returns:
        Área media (m²).
    """
    areas = np.array([swarm_area(report[t, :, :2]) for t in range(report.shape[0])])
    return float(np.mean(areas))


def max_failure(
    report: np.ndarray,
    influence_position: list,
    influence_radius: float,
) -> float:
    """
    f3: Máximo número de robots fuera de la zona de influencia en una iteración.

    Un f3 alto indica que hubo iteraciones con muchos robots sin localizar.

    Args:
        report:             Estado completo, shape (iterations, N, 8).
        influence_position: Posición [x, y] de la fuente.
        influence_radius:   Radio de la zona de influencia (m).

    Returns:
        Máximo de robots fuera de la zona en cualquier iteración.
    """
    inf_pos = np.array(influence_position)
    max_out = 0

    for t in range(report.shape[0]):
        distances = np.linalg.norm(report[t, :, :2] - inf_pos, axis=1)
        max_out   = max(max_out, int(np.sum(distances >= influence_radius)))

    return float(max_out)


def compute_all(
    report: np.ndarray,
    influence_position: list,
    influence_radius: float,
    stimulus_radius: float = 0.0,
) -> dict:
    """
    Calcula todas las métricas de desempeño en una sola pasada.

    Más eficiente que llamar cada función por separado porque reutiliza
    el cómputo de distancias a la fuente en cada iteración.

    Args:
        report:             Estado completo, shape (iterations, N, 8).
        influence_position: Posición [x, y] de la fuente.
        influence_radius:   Radio sensorial del robot r_I (m).
        stimulus_radius:    Radio físico del estímulo r_s (m). Default 0.

    Returns:
        Dict con las siguientes claves:
          'f1'             : iteración de localización (int).
          'f2'             : área media durante la simulación (float, m²).
          'f3'             : máximo robots fuera de zona (float).
          'f4'             : número de robots (int).
          'cohesion'       : cohesión media durante la simulación (float, m).
          'cohesion_final' : cohesión en la última iteración (float, m).
    """
    iterations, n_robots, _ = report.shape
    inf_pos         = np.array(influence_position)
    threshold       = config.LOCALIZATION_THRESHOLD
    effective_range = influence_radius + stimulus_radius

    f1       = iterations
    f1_found = False
    areas    = np.zeros(iterations)
    cohs     = np.zeros(iterations)
    max_out  = 0.0

    for t in range(iterations):
        positions = report[t, :, :2]
        distances = np.linalg.norm(positions - inf_pos, axis=1)

        if not f1_found:
            if np.sum(distances < effective_range) / n_robots >= threshold:
                f1       = t
                f1_found = True

        max_out  = max(max_out, int(np.sum(distances >= effective_range)))
        areas[t] = swarm_area(positions)
        cohs[t]  = cohesion(positions)

    return {
        "f1":             f1,
        "f2":             float(np.mean(areas)),
        "f3":             max_out,
        "f4":             n_robots,
        "cohesion":       float(np.mean(cohs)),
        "cohesion_final": float(cohs[-1]),
    }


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
    std_x  = math.sqrt(float(np.mean((positions[:, 0] - mean_x)**2)))
    std_y  = math.sqrt(float(np.mean((positions[:, 1] - mean_y)**2)))
    return {
        "mean_x": mean_x,
        "mean_y": mean_y,
        "std_x":  std_x,
        "std_y":  std_y,
        "area":   math.pi * std_x * std_y,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Métricas exclusivas de la tarea de FORAGING
# (no modificar ni reutilizar para aggregation)
# ══════════════════════════════════════════════════════════════════════════════
# Referencia:
#   Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
#   based on repulsion, attraction and influence. Autonomous Robots.
#   Ordaz-Rivas & Torres-Treviño (2024). Improving performance in swarm
#   robots using multi-objective optimization. Mathematics and Computers
#   in Simulation, 223, 433–457.

def foraging_metrics(
    report:            np.ndarray,
    objects_report:    np.ndarray,
    collected_objects: np.ndarray,
    n_objects:         int,
    individuals:       int,
    iterations:        int,
    nest_pos:          list,
    nest_radius:       float,
    delivered:         np.ndarray,
) -> dict:
    """
    Calcula las seis funciones objetivo de la tarea de foraging.

    Las métricas f1–f6 corresponden a las funciones objetivo del paper 2021
    (Ordaz-Rivas et al.) y a los criterios de optimización del paper 2024.

    Definiciones:
      f1 — Tiempo de ejecución: iteraciones totales hasta completar la tarea
           (o MAX_ITER si no se completó). Minimizar.
      f2 — Energía usada: suma de iteraciones en transporte sobre todos los
           robots normalizada por (iterations * individuals). Minimizar.
      f3 — Tamaño del enjambre: número de robots. Minimizar (si es variable).
      f4 — Eficiencia de tarea: fracción de tiempo en la que al menos un robot
           estuvo en transporte activo. Maximizar → se devuelve 1-f4 para
           formulación de minimización.
      f5 — Balance de carga: desviación estándar de objetos recolectados por
           robot. 0 = carga perfectamente balanceada. Minimizar.
      f6 — Objetos no entregados al nest al finalizar la simulación. Minimizar.

    Args:
        report:            Estado del enjambre, shape (T, N, 8).
        objects_report:    Posiciones de objetos, shape (T, O, 2).
        collected_objects: Array (N, 4): [delivery_time, search_time,
                           n_collected, total_iters].
        n_objects:         Número total de objetos en la simulación.
        individuals:       Número de robots.
        iterations:        Número real de iteraciones ejecutadas.
        nest_pos:          Posición [x, y] del nest (m).
        nest_radius:       Radio del nest (m).
        delivered:         Array booleano (O,): True si el objeto fue entregado.

    Returns:
        Dict con claves 'f1' a 'f6' y métricas auxiliares:
          'f1'          : iteraciones totales (int).
          'f2'          : energía normalizada (float, [0, 1]).
          'f3'          : número de robots (int).
          'f4'          : 1 - eficiencia (float, [0, 1]).
          'f5'          : std de objetos recolectados por robot (float).
          'f6'          : objetos no entregados (int).
          'delivered'   : número de objetos entregados (int).
          'cohesion'    : cohesión media del enjambre durante la simulación (float, m).
    """
    n_delivered = int(np.sum(delivered))
    n_not_delivered = n_objects - n_delivered

    # f1: tiempo de ejecución (iteraciones reales)
    f1 = iterations

    # f2: fracción de iteraciones-robot gastadas en transporte
    total_transport = float(np.sum(collected_objects[:, 0]))
    f2 = total_transport / max(iterations * individuals, 1)

    # f3: tamaño del enjambre
    f3 = individuals

    # f4: 1 - fracción de iteraciones con al menos un robot en transporte
    #     (reformulado para minimización)
    active_iters = 0
    for t in range(report.shape[0]):
        states = report[t, :, 7]
        # Estado 4 = influencia activa → robot navegando al nest con objeto
        if np.any(states == 4):
            active_iters += 1
    f4 = 1.0 - (active_iters / max(iterations, 1))

    # f5: balance de carga entre robots
    n_collected_per_robot = collected_objects[:, 2]
    f5 = float(np.std(n_collected_per_robot))

    # f6: objetos no entregados
    f6 = float(n_not_delivered)

    # Cohesión media (métrica auxiliar, misma definición que en aggregation)
    cohs = np.array([cohesion(report[t, :, :2]) for t in range(report.shape[0])])

    return {
        "f1":        f1,
        "f2":        f2,
        "f3":        f3,
        "f4":        f4,
        "f5":        f5,
        "f6":        f6,
        "delivered": n_delivered,
        "cohesion":  float(np.mean(cohs)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Métricas exclusivas de la tarea de FARMING
# (no modificar ni reutilizar para aggregation ni foraging)
# ══════════════════════════════════════════════════════════════════════════════
# Referencia:
#   Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
#   based on repulsion, attraction and influence. Autonomous Robots.
#   Ordaz-Rivas & Torres-Treviño (2024). Improving performance in swarm
#   robots using multi-objective optimization. Mathematics and Computers
#   in Simulation, 223, 433–457.

def farming_metrics(
    report:            np.ndarray,
    objects_report:    np.ndarray,
    collected_objects: np.ndarray,
    n_objects:         int,
    individuals:       int,
    iterations:        int,
    nest_pos:          list,
    nest_radius:       float,
    delivered:         np.ndarray,
) -> dict:
    """
    Calcula las seis funciones objetivo de la tarea de farming.

    Misma semántica que foraging_metrics(). Las parcelas no alteran
    la definición de las métricas — solo el escenario es distinto.

    Definiciones:
      f1 — Tiempo de ejecución: iteraciones totales. Minimizar.
      f2 — Energía usada: fracción de iteraciones-robot en transporte. Minimizar.
      f3 — Tamaño del enjambre: número de robots. Minimizar.
      f4 — 1 - eficiencia de tarea (fracción iters con transporte activo). Minimizar.
      f5 — Balance de carga: std de objetos recolectados por robot. Minimizar.
      f6 — Objetos no entregados al nest al finalizar. Minimizar.

    Args:
        report:            Estado del enjambre, shape (T, N, 8).
        objects_report:    Posiciones de objetos, shape (T, O, 2).
        collected_objects: Array (N, 4): [delivery_time, search_time,
                           n_collected, total_iters].
        n_objects:         Número total de objetos.
        individuals:       Número de robots.
        iterations:        Iteraciones reales ejecutadas.
        nest_pos:          Posición [x, y] del nest (m).
        nest_radius:       Radio del nest (m).
        delivered:         Array booleano (O,): True si fue entregado.

    Returns:
        Dict con claves 'f1' a 'f6' y métricas auxiliares:
          'f1'          : iteraciones totales (int).
          'f2'          : energía normalizada (float, [0, 1]).
          'f3'          : número de robots (int).
          'f4'          : 1 - eficiencia (float, [0, 1]).
          'f5'          : std de objetos recolectados por robot (float).
          'f6'          : objetos no entregados (int).
          'delivered'   : número de objetos entregados (int).
          'cohesion'    : cohesión media del enjambre (float, m).
    """
    n_delivered     = int(np.sum(delivered))
    n_not_delivered = n_objects - n_delivered

    # f1: tiempo de ejecución
    f1 = iterations

    # f2: fracción de iteraciones-robot en transporte
    total_transport = float(np.sum(collected_objects[:, 0]))
    f2 = total_transport / max(iterations * individuals, 1)

    # f3: tamaño del enjambre
    f3 = individuals

    # f4: 1 - fracción de iters con al menos un robot transportando
    active_iters = 0
    for t in range(report.shape[0]):
        if np.any(report[t, :, 7] == 4):
            active_iters += 1
    f4 = 1.0 - (active_iters / max(iterations, 1))

    # f5: balance de carga
    f5 = float(np.std(collected_objects[:, 2]))

    # f6: objetos no entregados
    f6 = float(n_not_delivered)

    # Cohesión media
    cohs = np.array([cohesion(report[t, :, :2]) for t in range(report.shape[0])])

    return {
        "f1":        f1,
        "f2":        f2,
        "f3":        f3,
        "f4":        f4,
        "f5":        f5,
        "f6":        f6,
        "delivered": n_delivered,
        "cohesion":  float(np.mean(cohs)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Métricas exclusivas de la tarea de PREY-PREDATOR (paper 2021b)
# ══════════════════════════════════════════════════════════════════════════════

def prey_predator_metrics(
    report: np.ndarray,
    alive_report: np.ndarray,
    n_predators: int,
    n_preys: int,
    capture_time: np.ndarray,
    iterations: int,
) -> dict:
    """
    Calcula métricas de desempeño para la tarea de prey-predator.

    Se reutilizan las métricas ya existentes del simulador (cohesión y área
    cubierta, aplicadas solo a los predadores) en lugar de implementar las
    métricas exactas del paper 2021b (centro de masa, dispersión, elipse).
    Esas métricas adicionales pueden integrarse en una iteración futura.

    Args:
        report:       Estado completo de todos los robots, shape (T, N, 8).
                      Predadores en [0, n_predators), presas en [n_predators, N).
        alive_report: Estado vivo/capturada de cada presa por iteración,
                      shape (T, n_preys), booleano.
        n_predators:  Número de robots predadores.
        n_preys:      Número de robots presa.
        capture_time: Iteración de captura de cada presa, shape (n_preys,).
                      Vale `iterations` (o max_iter) si nunca fue capturada.
        iterations:   Número real de iteraciones ejecutadas.

    Returns:
        Dict con:
          'capture_time' : iteración en que la última presa fue capturada,
                           o `iterations` si no todas fueron capturadas (int).
          'cohesion'     : cohesión media de los predadores (float, m).
          'swarm_area'   : área media cubierta por los predadores (float, m²).
          'n_captured'   : número de presas capturadas al finalizar (int).
    """
    pred_positions = report[:, :n_predators, :2]

    cohs  = np.array([cohesion(pred_positions[t]) for t in range(iterations)])
    areas = np.array([swarm_area(pred_positions[t]) for t in range(iterations)])

    n_captured = int(np.sum(~alive_report[-1])) if n_preys > 0 else 0

    # Si todas las presas fueron capturadas, el tiempo de captura es el de
    # la última en caer; si alguna sobrevivió, se usa `iterations` (peor caso).
    if n_captured == n_preys:
        capture_t = int(np.max(capture_time))
    else:
        capture_t = int(iterations)

    return {
        "capture_time": capture_t,
        "cohesion":     float(np.mean(cohs)),
        "swarm_area":   float(np.mean(areas)),
        "n_captured":   n_captured,
    }
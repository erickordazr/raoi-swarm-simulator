"""
Entorno de simulación: detección de paredes y gestión del escenario.

Las paredes se tratan como fuentes de repulsión virtual — sus puntos más
cercanos se añaden a la misma lista que los vecinos repulsivos del robot,
lo que garantiza consistencia con el modelo RAOI sin lógica especial.

Para añadir elementos al entorno (obstáculos estáticos, zonas objetivo,
fuentes de influencia múltiples): agregar funciones aquí. La simulación
principal solo necesita llamar estas funciones y pasar los resultados
al módulo behavior.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import numpy as np


def detect_walls(
    pos: np.ndarray,
    repulsion_radius: float,
    area_limits: float,
) -> list:
    """
    Detecta las paredes del área dentro del radio de repulsión.

    Devuelve los puntos más cercanos de cada pared detectada como posiciones
    virtuales, idénticas en formato a las posiciones de robots vecinos. Esto
    permite que behavior.repulsion_vector() trate paredes y robots de la misma
    forma, sin código de caso especial.

    Paredes consideradas: sur (y=0), norte (y=L), oeste (x=0), este (x=L).
    En una esquina pueden detectarse hasta 2 paredes simultáneamente.

    Args:
        pos:              Posición [x, y] del robot (m).
        repulsion_radius: Radio de repulsión efectivo (m).
        area_limits:      Lado del área cuadrada (m).

    Returns:
        Lista de posiciones virtuales [[x, y], ...] de paredes detectadas.
        Vacía si ninguna pared está dentro del radio.
    """
    wall_points = []
    x, y = float(pos[0]), float(pos[1])

    if y < repulsion_radius:                    # pared sur
        wall_points.append([x, 0.0])
    if y > area_limits - repulsion_radius:      # pared norte
        wall_points.append([x, area_limits])
    if x < repulsion_radius:                    # pared oeste
        wall_points.append([0.0, y])
    if x > area_limits - repulsion_radius:      # pared este
        wall_points.append([area_limits, y])

    return wall_points

# -*- coding: utf-8 -*-
"""
raoi_simulator — Simulador de enjambre de robots con modelo RAOI.

Paquete principal. Expone la API pública del simulador para uso
desde código externo o desde scripts de análisis.

Uso básico:
    from raoi_simulator.aggregation import single_run, statistical_run
    from raoi_simulator.foraging    import single_run as foraging_run
    from raoi_simulator import config

Variantes disponibles:
    raoi_simulator.aggregation — Tarea de agregación / localización.
    raoi_simulator.foraging    — Búsqueda, recolección y depósito.

Autores:
    Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
    FIME — Universidad Autónoma de Nuevo León

Referencia principal:
    Ordaz-Rivas et al. (2018). Collective Tasks for a Flock of Robots
    Using Influence Factor. J. Intelligent & Robotic Systems.
"""

from .aggregation import (
    run             as aggregation_run,
    single_run      as aggregation_single_run,
    statistical_run as aggregation_statistical_run,
)
from .foraging import (
    run             as foraging_run,
    single_run      as foraging_single_run,
    statistical_run as foraging_statistical_run,
)
from .farming import (
    run             as farming_run,
    single_run      as farming_single_run,
    statistical_run as farming_statistical_run,
)
from .prey_predator import (
    run             as prey_predator_run,
    single_run      as prey_predator_single_run,
    statistical_run as prey_predator_statistical_run,
)
from . import config, metrics, behavior, dynamics, environment, visualization

__all__ = [
    # Aggregation
    "aggregation_run",
    "aggregation_single_run",
    "aggregation_statistical_run",
    # Foraging
    "foraging_run",
    "foraging_single_run",
    "foraging_statistical_run",
    # Farming
    "farming_run",
    "farming_single_run",
    "farming_statistical_run",
    # Prey-Predator
    "prey_predator_run",
    "prey_predator_single_run",
    "prey_predator_statistical_run",
    # Módulos
    "config",
    "metrics",
    "behavior",
    "dynamics",
    "environment",
    "visualization",
]
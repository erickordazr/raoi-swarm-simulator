# -*- coding: utf-8 -*-
"""
Punto de entrada interactivo del simulador RAOI.

Ejecutar con:
    python main.py

O desde código externo:
    from raoi_simulator.aggregation import single_run, statistical_run
    from raoi_simulator.foraging    import single_run as foraging_single_run

    # Simulación de agregación directa
    report, data, metrics = single_run(
        iterations=200, individuals=20,
        r_r=0.1, o_r=0.5, a_r=1.5, i_r=2.0,
        animation=True,
    )

    # Simulación de foraging directa
    report, objects_report, metrics = foraging_single_run(
        n_objects=10, individuals=20,
        r_r=0.1, o_r=0.5, a_r=1.5,
        animation=True,
    )
"""

from raoi_simulator.aggregation import single_run as agg_single, statistical_run as agg_stat
from raoi_simulator.foraging    import single_run as for_single, statistical_run as for_stat
from raoi_simulator.farming     import single_run as farm_single, statistical_run as farm_stat


def main() -> None:
    """Menú interactivo del simulador RAOI — Aggregation, Foraging y Farming."""
    menu = """
    ╔══════════════════════════════════════════════════╗
    ║       RAOI Swarm Simulator — Main Menu           ║
    ╠══════════════════════════════════════════════════╣
    ║  Aggregation task                                ║
    ║    1. Single simulation                          ║
    ║    2. Statistical run (multiple replicas)        ║
    ╠══════════════════════════════════════════════════╣
    ║  Foraging task                                   ║
    ║    3. Single simulation                          ║
    ║    4. Statistical run (multiple replicas)        ║
    ╠══════════════════════════════════════════════════╣
    ║  Farming task                                    ║
    ║    5. Single simulation                          ║
    ║    6. Statistical run (multiple replicas)        ║
    ╠══════════════════════════════════════════════════╣
    ║    7. Exit                                       ║
    ╚══════════════════════════════════════════════════╝
    """
    print(menu)

    while True:
        try:
            choice = int(input("Option: "))
        except ValueError:
            print("Please enter a number.")
            continue

        if choice == 1:
            agg_single()
            break
        elif choice == 2:
            try:
                replicas = int(input("Number of replicas: "))
            except ValueError:
                print("Invalid number.")
                continue
            agg_stat(replicas)
            break
        elif choice == 3:
            for_single()
            break
        elif choice == 4:
            try:
                replicas = int(input("Number of replicas: "))
            except ValueError:
                print("Invalid number.")
                continue
            for_stat(replicas)
            break
        elif choice == 5:
            farm_single()
            break
        elif choice == 6:
            try:
                replicas = int(input("Number of replicas: "))
            except ValueError:
                print("Invalid number.")
                continue
            farm_stat(replicas)
            break
        elif choice == 7:
            break
        else:
            print("Invalid option. Choose 1–7.")


if __name__ == "__main__":
    main()
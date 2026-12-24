# RAOI Swarm Simulator

Simulador de enjambre de robots basado en el modelo **RAOI** (Repulsión, Atracción, Orientación, Influencia), desarrollado en el grupo de investigación del **Dr. Erick Ordaz-Rivas** en la Facultad de Ingeniería Mecánica y Eléctrica (FIME) de la Universidad Autónoma de Nuevo León (UANL).

El modelo extiende las reglas de Reynolds (1987) y Couzin et al. (2002) incorporando una componente de **Influencia** que permite dirigir al enjambre hacia tareas específicas sin comprometer la autonomía individual ni la naturaleza descentralizada del sistema.

---

## Contenido

- [Características](#características)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Instalación](#instalación)
- [Uso rápido](#uso-rápido)
- [Modelo RAOI](#modelo-raoi)
- [Variantes de tarea](#variantes-de-tarea)
- [Parámetros de configuración](#parámetros-de-configuración)
- [Métricas de desempeño](#métricas-de-desempeño)
- [Visualización](#visualización)
- [Referencias](#referencias)

---

## Características

- **Modelo RAOI completo** con cuatro zonas de percepción: Repulsión, Orientación, Atracción e Influencia.
- **Modelo dinámico realista**: robot diferencial con masa, inercia y motores DC.
- **Integrador RK4 vectorizado** con subdivisiones configurables para precisión numérica.
- **Cuatro variantes de tarea** implementadas:
  - `aggregation` — Localización de una fuente de influencia.
  - `foraging` — Búsqueda, recolección y transporte de objetos al nido.
  - `farming` — Foraging con múltiples parcelas agrícolas con obstáculos de repulsión.
  - `prey_predator` — Caza cooperativa con encierro angular configurable.
- **Detección ri+rs**: modelo de sensor + radio físico del estímulo para las cuatro tareas.
- **Gestión de paredes** como vecinos virtuales RAOI, sin lógica especial.
- **Campo de visión (FOV) configurable** por zona de percepción.
- **Inercia adaptativa**: el peso de inercia escala automáticamente con el peso dominante.
- **Animación en tiempo real** con Pygame y grabación de video con OpenCV.
- **Snapshots estáticos** para publicación con Matplotlib.
- **Métricas descriptivas** compartidas entre las 4 tareas + específicas por tarea.
- **Barra de progreso** en consola para simulaciones simples y estadísticas.
- **API pura** (`run()`) sin I/O, lista para conectar con optimizadores externos.
- **Semillas independientes por réplica** para reproducibilidad estadística.

---

## Estructura del proyecto

```
raoi_simulator/
├── raoi_simulator/
│   ├── __init__.py          API pública: run(), single_run(), statistical_run()
│   ├── config.py            Todos los parámetros (modelo, escenario, visualización)
│   ├── dynamics.py          Modelo dinámico RK4 vectorizado + DynamicsConstants
│   ├── behavior.py          Reglas RAOI stateless (vectores, dirección, voltaje)
│   ├── environment.py       Detección de paredes y parcelas como vecinos virtuales
│   ├── metrics.py           Métricas descriptivas compartidas y específicas por tarea
│   ├── aggregation.py       Tarea de localización / agregación
│   ├── foraging.py          Tarea de recolección con FSM por robot
│   ├── farming.py           Tarea de recolección con parcelas agrícolas
│   ├── prey_predator.py     Tarea de caza cooperativa depredador-presa
│   └── visualization.py     Animación Pygame + grabación OpenCV + snapshots Matplotlib
├── main.py                  Menú interactivo
├── requirements.txt
├── .gitignore
└── README.md
```

### Responsabilidad de cada módulo

| Módulo | Responsabilidad |
|--------|----------------|
| `config.py` | Único punto de configuración. Ningún módulo contiene valores literales. |
| `behavior.py` | Cálculo de vectores RAOI y selección de voltajes. Completamente stateless. |
| `dynamics.py` | Integración RK4 del modelo diferencial. Stateless, vectorizado sobre N robots. |
| `environment.py` | Detección de paredes y parcelas como puntos virtuales de repulsión. |
| `metrics.py` | Métricas descriptivas compartidas + específicas por tarea. Stateless. |
| `aggregation.py` | Loop principal de agregación + runners con barra de progreso. |
| `foraging.py` | Loop principal de foraging con FSM por robot + runners. |
| `farming.py` | Loop principal de farming con parcelas agrícolas + runners. |
| `prey_predator.py` | Loop principal de caza cooperativa con encierro angular + runners. |
| `visualization.py` | Toda la lógica de renderizado, separada de la lógica de simulación. |

---

## Instalación

### Requisitos

- Python 3.10 o superior
- Conda (recomendado) o pip

### Con Conda

```bash
conda create -n SwarmRobotics python=3.11
conda activate SwarmRobotics
pip install -r requirements.txt
```

### Con pip

```bash
pip install -r requirements.txt
```

### Verificar instalación

```bash
python main.py
```

Debe aparecer el menú interactivo del simulador.

---

## Uso rápido

### Menú interactivo

```bash
python main.py
```

```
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
║  Prey-Predator task                              ║
║    7. Single simulation                          ║
║    8. Statistical run (multiple replicas)        ║
╠══════════════════════════════════════════════════╣
║    9. Exit                                       ║
╚══════════════════════════════════════════════════╝
```

### Desde código

```python
# Aggregation
from raoi_simulator.aggregation import single_run

report, data, metrics = single_run(
    iterations=500, individuals=20,
    r_r=0.1, o_r=0.5, a_r=1.5, i_r=2.0,
    animation=True,
)
print(f"Localización en iteración: {metrics['completion_time']}")

# Foraging
from raoi_simulator.foraging import single_run as foraging_run

report, objects_report, metrics = foraging_run(
    n_objects=20, individuals=10,
    r_r=0.2, o_r=0.6, a_r=1.2,
    animation=True,
)
print(f"Objetos entregados: {metrics['delivered']}/20")

# Farming
from raoi_simulator.farming import single_run as farming_run

report, objects_report, metrics = farming_run(
    n_objects=12, n_plots=3, individuals=10,
    r_r=0.2, o_r=0.6, a_r=1.2,
    animation=True,
)
print(f"Balance por parcela: {metrics['plot_balance_std']:.3f}")

# Prey-Predator
from raoi_simulator.prey_predator import single_run as pp_run

report, alive_report, metrics = pp_run(
    n_predators=6, n_preys=2,
    r_r=0.15, o_r=0.5, a_r=1.5, i_r=2.0, prey_r_r=0.6,
    animation=True,
)
print(f"Capturadas: {metrics['n_captured']}/{2}")

# API pura para optimizadores externos (sin I/O)
from raoi_simulator.aggregation import run

report, data, metrics = run(
    iterations=500, individuals=20,
    r_r=0.1, o_r=0.5, a_r=1.5, i_r=2.0,
    animation=False,
    seed=42,
)
```

---

## Modelo RAOI

Cada robot percibe su entorno en cuatro zonas concéntricas definidas por distancia euclidiana:

| Zona | Condición | Comportamiento |
|------|-----------|---------------|
| Repulsión | `d_ij < r_r` | Alejarse — prioridad máxima absoluta |
| Orientación | `r_r ≤ d_ij < r_o` | Alinearse con la dirección de vecinos |
| Atracción | `r_o ≤ d_ij < r_a` | Acercarse a vecinos lejanos |
| Influencia | señal ambiental | Modular hacia la tarea específica |

### Vectores de comportamiento

```
R_i = Σ (p_i - p_j) / ||p_i - p_j||    # repulsión
O_i = Σ v_j / ||v_j||                   # orientación
A_i = Σ (p_j - p_i) / ||p_j - p_i||    # atracción
I_i = f(señal_ambiente)                  # influencia
```

Todos los vectores se normalizan antes de componer. Se usa `max(norm, 1e-9)` para evitar división por cero.

### Prioridad de zonas

```python
if repulsion_neighbors:
    delta_v = r_vector                       # solo repulsión
elif orientation_neighbors or attraction_neighbors:
    delta_v = w_o * o_vector + w_a * a_vector
    delta_v += w_I * influence_vector        # influencia siempre suma
else:
    delta_v = influence_vector               # exploración libre
```

### Inercia adaptativa

El robot no cambia de dirección instantáneamente. La inercia se calcula como `1 - max_weight`, donde `max_weight` es el peso normalizado de la zona dominante. Con `w_r = 1.0` la prioridad de repulsión es absoluta (inercia = 0); con pesos intermedios, el giro es gradual.

### Modelo dinámico

Robot diferencial con motores DC (Khepera III). Integración RK4 con `config.RK4_SUBSTEPS` subdivisiones internas:

```
v_c     = (r/2) * (ω_r + ω_l)
ω_c     = (r / 2R) * (ω_r - ω_l)
x(t+1)  = x(t) + v_c · cos(θ) · dt
y(t+1)  = y(t) + v_c · sin(θ) · dt
θ(t+1)  = θ(t) + ω_c · dt
```

---

## Variantes de tarea

### Aggregation

El enjambre parte de una zona de spawn en la esquina suroeste y debe localizar la fuente de influencia ubicada en `(0.75·L, 0.75·L)`. La tarea se considera completada cuando una fracción `LOCALIZATION_THRESHOLD` del enjambre alcanza el radio de influencia.

**Métrica principal:** f1 — iteración de localización.

### Foraging

El enjambre busca objetos distribuidos en una zona (objectbox) ubicada en la esquina noreste, los transporta individualmente y los deposita en el nido (nest) ubicado en la esquina suroeste.

**Navegación en dos fases:**
1. Fuera del objectbox → influencia hacia el centro del box.
2. Dentro del objectbox → influencia hacia el objeto disponible más cercano.
3. Con objeto → influencia hacia el nest.

**Límite de tiempo dinámico:**
```
max_iter = max(MIN_ITER, ⌈n_objects / n_robots⌉ × ITERS_PER_TRIP)
```

**Métrica principal:** f6 — objetos no entregados al finalizar.

---

## Parámetros de configuración

Todos los parámetros residen en `raoi_simulator/config.py`. Los más relevantes:

### Modelo RAOI

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `RAOI_RADII["r_repulsion"]` | `0.075 m` | Radio de zona de repulsión |
| `RAOI_RADII["r_orientation"]` | `1.0 m` | Radio de zona de orientación |
| `RAOI_RADII["r_attraction"]` | `2.0 m` | Radio de zona de atracción |
| `RAOI_WEIGHTS["w_r"]` | `0.8` | Peso de repulsión |
| `RAOI_WEIGHTS["w_o"]` | `0.5` | Peso de orientación |
| `RAOI_WEIGHTS["w_a"]` | `0.3` | Peso de atracción |
| `RAOI_WEIGHTS["w_I"]` | `0.2` | Peso de influencia |

### Simulación

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `DT` | `1.0 s` | Paso de tiempo |
| `RK4_SUBSTEPS` | `10` | Subdivisiones del integrador |
| `SEED` | `42` | Semilla aleatoria global |
| `N_ROBOTS` | — | Se pasa como argumento a `run()` |

### Foraging

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `FORAGING_ITERS_PER_TRIP` | `400` | Iteraciones estimadas por viaje completo |
| `FORAGING_MIN_ITER` | `500` | Mínimo de iteraciones garantizado |
| `FORAGING_PICK_RADIUS` | `0.4 m` | Radio de recolección de objetos |
| `FORAGING_DEPOSIT_RADIUS` | `0.4 m` | Radio de depósito en el nido |
| `FORAGING_BOX_RADIUS` | `2.5 m` | Radio de detección del objectbox |
| `FORAGING_NEST_RADIUS` | `4.0 m` | Radio de detección del nido |

### Visualización

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `SHOW_ZONES` | `False` | Mostrar radios de percepción RAOI |
| `SHOW_TRAIL` | `False` | Mostrar rastro de trayectoria |
| `SHOW_ROBOT_IDS` | `True` | Mostrar ID numérico sobre cada robot |
| `SCREEN_SIZE` | `800 px` | Tamaño de la ventana Pygame |
| `ANIMATION_INTERVAL` | `100 ms` | Tiempo entre frames (≈10 fps) |
| `VIDEO_SAVE_PATH` | `"simulation.mp4"` | Ruta de grabación. `None` desactiva |

---

## Métricas de desempeño

Todas las métricas usan nombres descriptivos. Las 4 tareas comparten un
núcleo común de 5 métricas con la misma definición exacta, más métricas
específicas según la naturaleza de cada tarea.

### Núcleo común (las 4 tareas)

| Métrica | Descripción | Objetivo |
|---|---|---|
| `completion_time` | Primera iteración en que se cumple el criterio de éxito de la tarea, o `max_iter` si no se completó | Minimizar |
| `success_fraction` | Fracción de "unidades de tarea" completadas al finalizar (robots localizados / objetos entregados / presas capturadas) | Maximizar |
| `cohesion_mean` | Distancia media al centroide del enjambre durante toda la corrida (m) | Minimizar |
| `swarm_area_mean` | Área elíptica media ocupada por el enjambre: π·σx·σy (m²) | Minimizar |
| `mean_speed` | Velocidad lineal media de todos los robots durante la corrida (m/s) | Minimizar |

### Aggregation

| Métrica | Descripción | Objetivo |
|---|---|---|
| `max_simultaneous_outliers` | Máximo de robots fuera de la zona de influencia en una sola iteración | Minimizar |
| `cohesion_final` | Cohesión del enjambre en la última iteración (instantánea, m) | Minimizar |

### Foraging

| Métrica | Descripción | Objetivo |
|---|---|---|
| `mean_transport_fraction` | Fracción de iteraciones-robot gastadas en transporte activo | Minimizar |
| `idle_fraction` | Fracción de iteraciones sin ningún robot transportando (1 − actividad) | Minimizar |
| `load_balance_std` | Desviación estándar de objetos recolectados por robot | Minimizar |
| `mean_search_time` | Iteraciones medias buscando un objeto antes de encontrarlo | Minimizar |
| `mean_delivery_time` | Iteraciones medias transportando un objeto hasta el nest | Minimizar |
| `objects_undelivered` | Objetos no entregados al finalizar | Minimizar |

### Farming

Mismas métricas que Foraging, más:

| Métrica | Descripción | Objetivo |
|---|---|---|
| `plot_balance_std` | Desviación estándar de objetos entregados por parcela — detecta parcelas desatendidas | Minimizar |

### Prey-Predator

| Métrica | Descripción | Objetivo |
|---|---|---|
| `n_captured` | Número absoluto de presas capturadas | Maximizar |
| `capture_time_std` | Desviación estándar de los tiempos de captura individuales — bajo: capturas en paralelo; alto: capturas secuenciales | Minimizar |
| `predator_engagement_fraction` | Fracción de iteraciones-predador en estado de persecución activa (estado I) | Maximizar |
| `dispersion` | √(σx² + σy²) de posiciones de predadores — dispersión espacial isotrópica del enjambre | — |

---

## Visualización

### Colores por estado RAOI

| Color | Estado |
|-------|--------|
| ⚫ Gris | Sin vecinos — exploración libre |
| 🔴 Rojo | Repulsión activa |
| 🔵 Azul | Atracción activa |
| 🟢 Verde | Orientación activa |
| 🟡 Dorado | Influencia activa |

### Controles durante la animación

| Tecla | Acción |
|-------|--------|
| `SPACE` | Pausar / reanudar |
| `ESC` | Cerrar |

### Grabación de video

La animación se graba automáticamente en `simulation.mp4` si `VIDEO_SAVE_PATH` no es `None`. Requiere `ffmpeg` instalado. Para desactivar la grabación:

```python
# En config.py
VIDEO_SAVE_PATH = None
```

---

## Diagnóstico de comportamientos

| Síntoma | Causa probable | Parámetro a revisar |
|---------|---------------|---------------------|
| Robots se aglutinan | `r_repulsion` muy pequeño o `w_a >> w_r` | `RAOI_RADII`, `RAOI_WEIGHTS` |
| Enjambre se dispersa | `r_attraction` insuficiente para N robots | `RAOI_RADII["r_attraction"]` |
| No responde a influencia | `w_I` muy bajo o robots en repulsión constante | `RAOI_WEIGHTS["w_I"]` |
| Oscilaciones / vibración | `dt` muy grande o `KP_TURN` alto | `DT`, `KP_TURN` |
| Robots estáticos | Ningún vecino en ninguna zona | Densidad de robots vs. radios |
| Robots no recogen objetos | `pick_radius` menor que desplazamiento por iteración | `FORAGING_PICK_RADIUS` |
| Robots no llegan al nest | `deposit_radius` o `nest_radius` insuficientes | `FORAGING_DEPOSIT_RADIUS`, `FORAGING_NEST_RADIUS` |

---

## Referencias

```bibtex
@article{ordaz2018collective,
  title   = {Collective Tasks for a Flock of Robots Using Influence Factor},
  author  = {Ordaz-Rivas, Erick and Rodriguez-Liñan, America and Torres-Treviño, Luis},
  journal = {Journal of Intelligent \& Robotic Systems},
  year    = {2018}
}

@article{ordaz2021foraging,
  title   = {Autonomous foraging with a pack of robots based on repulsion,
             attraction and influence},
  author  = {Ordaz-Rivas, Erick and Torres-Treviño, Luis},
  journal = {Autonomous Robots},
  year    = {2021}
}

@article{ordaz2021flock,
  title   = {Flock of Robots with Self-Cooperation for Prey-Predator Task},
  author  = {Ordaz-Rivas, Erick and Torres-Treviño, Luis},
  year    = {2021}
}

@article{ordaz2024improving,
  title   = {Improving performance in swarm robots using multi-objective optimization},
  author  = {Ordaz-Rivas, Erick and Torres-Treviño, Luis},
  journal = {Mathematics and Computers in Simulation},
  volume  = {223},
  pages   = {433--457},
  year    = {2024}
}
```

---

## Autores

**Dr. Erick Ordaz-Rivas**
Facultad de Ingeniería Mecánica y Eléctrica (FIME)
Universidad Autónoma de Nuevo León (UANL)
`erick.ordazrv@uanl.edu.mx`

---

## Licencia

Este proyecto es parte de una investigación académica activa en FIME-UANL.
Se distribuye bajo la licencia GNU GPL v3.0 (ver el archivo LICENSE).

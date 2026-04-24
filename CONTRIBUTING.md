# Guía de contribución — RAOI Swarm Simulator

Esta guía está dirigida a alumnos de tesis, colaboradores y cualquier persona que desee extender o modificar el simulador. Seguir estas convenciones garantiza que el código sea legible, reproducible y compatible con el resto del proyecto.

---

## Convenciones de código

### Idioma

- **Código** (nombres de variables, funciones, clases, archivos): **inglés**.
- **Comentarios y docstrings**: **español**.
- **Mensajes en consola** (`print`, barras de progreso): **inglés**.

```python
# Correcto
def compute_repulsion_vector(robot_pos, neighbors):
    """Calcula el vector de repulsión para el robot i."""
    ...

# Incorrecto
def calcular_vector_repulsion(pos_robot, vecinos):
    """Computes the repulsion vector."""
    ...
```

### Type hints

Obligatorios en todas las funciones públicas (las que no comienzan con `_`).

```python
# Correcto
def repulsion_vector(
    robot_pos: np.ndarray,
    neighbor_positions: list,
) -> tuple[float, float]:
    ...

# Incorrecto
def repulsion_vector(robot_pos, neighbor_positions):
    ...
```

### Docstrings

Formato NumPy. Incluir siempre: descripción, `Args` y `Returns`. Para funciones internas (`_nombre`) la descripción es suficiente.

```python
def localization_time(report, influence_position, influence_radius, threshold):
    """
    f1: Iteración en que la fracción 'threshold' del enjambre alcanzó la fuente.

    Args:
        report:             Estado completo, shape (iterations, N, 8).
        influence_position: Posición [x, y] de la fuente.
        influence_radius:   Radio de detección de la fuente (m).
        threshold:          Fracción mínima del enjambre.

    Returns:
        Iteración de localización, o iterations si el umbral no se alcanzó.
    """
```

### Normalización de vectores

Siempre usar `max(norm, 1e-9)` para evitar división por cero:

```python
norm = max(math.sqrt(dx**2 + dy**2), 1e-9)
vx = dx / norm
vy = dy / norm
```

---

## Parámetros

**Regla absoluta**: ningún valor literal en el código. Todo parámetro va en `config.py`.

```python
# Correcto — en config.py
FORAGING_PICK_RADIUS: float = 0.4

# Correcto — en foraging.py
pick_radius = config.FORAGING_PICK_RADIUS

# Incorrecto
if dist < 0.4:   # ← valor hardcoded
    ...
```

Al agregar una nueva variante, crear una sección separada en `config.py` con comentario de sección claro:

```python
# ══════════════════════════════════════════════════════
# Parámetros exclusivos de la tarea de PREY-PREDATOR
# ══════════════════════════════════════════════════════
PREDATOR_DETECTION_RADIUS: float = 3.0
```

---

## Semilla aleatoria

La semilla global es `config.SEED`. En réplicas estadísticas usar `config.SEED + replica_index` para garantizar independencia entre réplicas y reproducibilidad:

```python
# Correcto
for r in range(replicas):
    run(..., seed=config.SEED + r)

# Incorrecto — todas las réplicas son idénticas
for r in range(replicas):
    run(..., seed=config.SEED)
```

---

## Estructura de módulos

### Módulos stateless (no modificar estado interno)

`behavior.py`, `dynamics.py`, `environment.py` y `metrics.py` son completamente stateless: reciben arrays y devuelven arrays. **No agregar estado interno** (atributos de clase, variables globales mutables).

Esto permite reutilizarlos en cualquier variante sin modificarlos.

### Agregar una nueva variante de tarea

1. Crear `raoi_simulator/nueva_variante.py`.
2. Importar y reutilizar `behavior`, `dynamics`, `environment` y `metrics` sin modificarlos.
3. Agregar parámetros específicos al final de `config.py` en sección separada.
4. Agregar métricas específicas al final de `metrics.py` con comentario de sección.
5. Agregar la función de animación al final de `visualization.py`, antes de `save_figure()`.
6. Exponer los runners en `__init__.py`.
7. Agregar opciones al menú en `main.py`.

### Separación lógica / visualización

La lógica de simulación nunca debe llamar a Pygame ni Matplotlib directamente, excepto al final de `run()` cuando `animation=True`. La visualización siempre vive en `visualization.py`.

---

## API de `run()`

Cada variante debe implementar `run()` con esta firma mínima:

```python
def run(
    ...,                    # parámetros específicos de la variante
    animation: bool,
    seed: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple:
    ...
```

- `animation=False` y `progress_callback=None` garantizan que `run()` sea silencioso para uso desde optimizadores.
- `seed` permite reproducibilidad completa.
- `progress_callback(t, total)` es llamado al final de cada iteración para actualizar barras de progreso.

---

## Reporte de estado

El array `report` tiene shape `(T, N, 8)` con columnas fijas:

| Columna | Contenido |
|---------|-----------|
| 0 | x (m) |
| 1 | y (m) |
| 2 | z (reservado, siempre 0) |
| 3 | theta (rad) |
| 4 | theta (grados) |
| 5 | v — velocidad lineal (m/s) |
| 6 | omega — velocidad angular (rad/s) |
| 7 | state — estado RAOI (0–4) |

Los estados RAOI son:

| Valor | Estado |
|-------|--------|
| 0 | Sin vecinos — exploración libre |
| 1 | Repulsión activa |
| 2 | Atracción activa |
| 3 | Orientación activa |
| 4 | Influencia activa |

**No agregar columnas nuevas** al reporte existente. Si una variante necesita datos adicionales, crear un array separado (como `objects_report` en foraging).

---

## Pruebas rápidas antes de un commit

```python
# 1. Verificar que aggregation corre sin errores
from raoi_simulator.aggregation import run
report, data, metrics = run(
    iterations=50, individuals=5,
    r_r=0.1, o_r=0.5, a_r=1.5, i_r=2.0,
    animation=False, seed=42,
)
assert report.shape == (50, 5, 8)
assert 0 <= metrics["f1"] <= 50
print("aggregation OK")

# 2. Verificar que foraging corre sin errores
from raoi_simulator.foraging import run as frun
report, obj_rep, metrics = frun(
    n_objects=5, individuals=5,
    r_r=0.2, o_r=0.6, a_r=1.2,
    animation=False, seed=42,
)
assert report.shape[1] == 5
assert report.shape[2] == 8
print("foraging OK")

# 3. Verificar sintaxis de todos los módulos
import py_compile, os
for f in os.listdir("raoi_simulator"):
    if f.endswith(".py"):
        py_compile.compile(f"raoi_simulator/{f}", doraise=True)
        print(f"  sintaxis OK: {f}")
```

---

## Contacto

**Dr. Erick Ordaz-Rivas**
`erick.ordazrv@uanl.edu.mx`
FIME — Universidad Autónoma de Nuevo León

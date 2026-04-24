"""
Configuración global del simulador RAOI.

Todos los parámetros del modelo, del escenario y de la visualización
residen aquí. Ningún módulo debe contener valores literales —
siempre importar desde este archivo.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import math

# ── Reproducibilidad ──────────────────────────────────────────────────────────

SEED: int = 42
"""Semilla global. Cada réplica usa SEED + replica_index para independencia estadística."""

# ── Simulación ────────────────────────────────────────────────────────────────

DT: float = 1.0
"""
Paso de tiempo en segundos.

Los voltajes del modelo dinámico están calibrados para DT=1.0 s.
Reducir DT sin recalibrar los voltajes produce desplazamientos
imperceptibles. Si se requiere un paso más fino, escalar los voltajes
proporcionalmente o recalibrar el modelo.
"""

RK4_SUBSTEPS: int = 10
"""
Subdivisiones internas del integrador RK4.

10 subdivisiones dan precisión equivalente al integrador odeint original.
Reducir a 4–5 para mayor velocidad con menor precisión numérica.
"""

# ── Parámetros RAOI ───────────────────────────────────────────────────────────

RAOI_WEIGHTS: dict = {
    "w_r": 0.8,   # Peso de repulsión  (dominante)
    "w_o": 0.5,   # Peso de orientación
    "w_a": 0.3,   # Peso de atracción
    "w_I": 0.2,   # Peso de influencia
}
"""
Pesos de cada zona de percepción.

Con w_r=1.0 y el resto en 0 se reproduce la prioridad absoluta del paper 2018.
Con pesos intermedios se obtiene comportamiento combinado con inercia adaptativa:
la inercia del robot escala como (1 - max_weight), de modo que el robot con
w_r=0.8 gira más suavemente que con w_r=1.0.
"""

ROBOT_BODY_RADIUS: float = 0.075
"""Radio físico del robot (m). Corresponde al Khepera III / e-puck."""

RAOI_RADII: dict = {
    "r_repulsion":   0.075,
    "r_orientation": 1.0,
    "r_attraction":  2.0,
}
"""
Radios de zona RAOI en metros.

Estos valores se suman a ROBOT_BODY_RADIUS en tiempo de ejecución.
Rangos típicos según la literatura: r_r ∈ [0, 0.2], r_o ∈ [0.4, 0.6], r_a ∈ [1, 1.2].
"""

RAOI_FOV: dict = {
    "fov_repulsion":   math.pi,        # ±90°  — frontal
    "fov_orientation": 2 * math.pi,    # 360°  — omnidireccional
    "fov_attraction":  math.pi,        # ±90°  — frontal
    "fov_influence":   math.pi,        # ±90°  — frontal
}
"""
Campos de visión por zona (radianes).

math.pi  → 180° (semicírculo frontal).
2*math.pi → 360° (omnidireccional).
"""

# ── Modelo dinámico — robot diferencial ──────────────────────────────────────

ROBOT_MASS: float       = 0.38      # Masa total (kg)
ROBOT_INERTIA: float    = 0.005     # Momento de inercia (kg·m²)
ROBOT_D: float          = 0.02      # Distancia centroide → eje de ruedas (m)
ROBOT_WHEEL_R: float    = 0.03      # Radio de rueda (m)
ROBOT_WHEEL_SEP: float  = 0.05      # Semiseparación entre ruedas (m)

MOTOR_Ts: float = 0.434             # Constante de tiempo del motor (s)
MOTOR_Ks: float = 2.745             # Ganancia de velocidad (rad / s·N·m)
MOTOR_Kl: float = 1460.2705         # Ganancia de corriente (rad / s·V)

VOLTAGE: dict = {
    "repulsion":   2.0,   # ~15 cm/s
    "orientation": 2.7,   # ~20 cm/s
    "attraction":  3.7,   # ~30 cm/s
}
"""
Voltajes de referencia por estado RAOI (V).

La influencia usa interpolación lineal entre V_repulsion y V_attraction
en función de la distancia normalizada a la fuente.
"""

# ── Límites físicos del Khepera III ───────────────────────────────────────────

OMEGA_MAX: float    = 10.0   # Velocidad angular máxima (rad/s)
V_MAX_LINEAR: float = 0.5    # Velocidad lineal máxima (m/s)

# ── Controlador de giro proporcional ─────────────────────────────────────────

KP_TURN: float = 0.8
"""
Ganancia del controlador de voltaje diferencial.

v_diff = KP_TURN * theta_error  →  voltajes = [v_base + v_diff, v_base - v_diff]

KP_TURN = 0.0 → voltajes simétricos (sin giro activo)
KP_TURN = 0.5 → giro suave
KP_TURN = 2.0 → giro agresivo
"""

# ── Escenario ─────────────────────────────────────────────────────────────────

AREA_LIMITS: float = 10.0
"""Lado del área cuadrada de simulación (m)."""

INFLUENCE_POSITION: list = [AREA_LIMITS * 0.75, AREA_LIMITS * 0.75]
"""Posición [x, y] de la fuente de influencia (punto de agregación)."""

# ── Zona de spawn ─────────────────────────────────────────────────────────────

SPAWN_FRACTION: float     = 0.22
"""Fracción del lado del área usada como zona de spawn inicial."""

SPAWN_MIN_SEPARATION: float = 0.3
"""
Separación mínima entre robots en el spawn (m).

En tiempo de ejecución se eleva automáticamente a 2*r_repulsion si
este valor resulta menor, para evitar que los robots arranquen en
zona de repulsión mutua.
"""

SPAWN_MAX_ATTEMPTS: int = 10_000
"""Intentos máximos para ubicar un robot con la separación requerida."""

# ── Ruido del sensor de influencia ───────────────────────────────────────────

INFLUENCE_NOISE_AMP: float = 0.05
"""
Amplitud del ruido gaussiano añadido al ángulo percibido de la fuente (rad).

El ruido modela incertidumbre en la dirección del estímulo, no en la
detección (radio de detección permanece determinístico).
"""

# ── Exploración libre ─────────────────────────────────────────────────────────

EXPLORE_FREE_ITERS: int   = 10
"""
Iteraciones consecutivas en estado libre antes de activar el random walk.

Durante las primeras EXPLORE_FREE_ITERS iteraciones sin vecinos el robot
mantiene su última dirección activa. Después de ese umbral, la dirección
acumula un giro gaussiano por iteración (EXPLORE_TURN_NOISE).
"""

EXPLORE_TURN_NOISE: float = 0.15
"""
Amplitud del giro gaussiano por iteración en estado de exploración activa (rad).

0.15 rad ≈ ±8.6° — exploración en arco suave.
Aumentar para cobertura más agresiva del área.
"""

DIREXP_RESET_NOISE: float = 0.1
"""
Perturbación gaussiana aplicada a dirExp al entrar en estado libre (rad).

Rompe la inercia de la última dirección activa sin redirigir bruscamente.
"""

# ── Métricas ──────────────────────────────────────────────────────────────────

LOCALIZATION_THRESHOLD: float = 0.6
"""
Fracción mínima del enjambre que debe estar dentro del radio de influencia
para considerar la tarea de localización completada (f1).
"""

AREA_COVERAGE_MAX_FRACTION: float = 0.8
"""Cota superior del área ocupada como fracción del área total."""

# ── Visualización ─────────────────────────────────────────────────────────────

ROBOT_VISUAL_SCALE: float = 1.5
"""
Multiplicador del radio visual del robot en la animación Pygame.

1.5 es apropiado para 20 robots en un área de 10×10 m con pantalla de 800 px.
Aumentar para pocos robots, reducir para enjambres grandes.
"""

SHOW_ROBOT_IDS: bool  = True
"""Mostrar número de ID sobre cada robot en la animación."""

SHOW_ZONES: bool      = False
"""Mostrar radios de percepción RAOI alrededor de cada robot."""

SHOW_TRAIL: bool      = False
"""Mostrar rastro de trayectoria de los últimos TRAIL_LENGTH pasos."""

TRAIL_LENGTH: int     = 15
"""Número de pasos mostrados en el rastro de trayectoria."""

ANIMATION_INTERVAL: int = 100
"""
Milisegundos entre frames en la animación (FuncAnimation / Pygame).

100 ms = 10 fps (reproducción acelerada).
1000 ms = 1 fps = tiempo real (1 iteración ≡ 1 segundo físico simulado).
"""

SCREEN_SIZE: int       = 800
"""Tamaño de la ventana Pygame en píxeles (cuadrada)."""

VIDEO_SAVE_PATH: str   = "simulation.mp4"
"""
Ruta del archivo de video grabado con OpenCV.

Cambiar a None para desactivar la grabación.
Requiere ffmpeg instalado para el codec mp4v.
"""

FIGURE_SIZE: tuple     = (10, 10)
"""Tamaño de la figura Matplotlib para snapshots estáticos (pulgadas)."""

STATE_COLORS: dict = {
    0: "gray",    # Sin vecinos — exploración libre
    1: "red",     # Repulsión activa
    2: "blue",    # Atracción activa
    3: "green",   # Orientación activa
    4: "orange",  # Influencia activa
}
"""Colores Matplotlib por estado RAOI, usados en snapshots estáticos."""


# ══════════════════════════════════════════════════════════════════════════════
# Parámetros exclusivos de la tarea de FORAGING
# ══════════════════════════════════════════════════════════════════════════════
# Referencia:
#   Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
#   based on repulsion, attraction and influence. Autonomous Robots.

FORAGING_ITERS_PER_TRIP: int = 400
"""
Iteraciones estimadas por viaje completo de un robot (búsqueda + traslado + retorno).

Con área 10×10 m, velocidad ~0.3 m/s y DT=1.0 s, un viaje en condiciones
ideales toma ~150 iters. El valor 400 incluye un factor de seguridad ×2.5
para absorber tiempo de búsqueda y congestión entre robots.

El límite real se calcula en run() como:
  max_iter = max(FORAGING_MIN_ITER, ⌈n_objects / individuals⌉ × ITERS_PER_TRIP)
"""

FORAGING_MIN_ITER: int = 500
"""
Piso mínimo de iteraciones para foraging, independientemente del cálculo dinámico.

Evita límites demasiado bajos con muchos robots y pocos objetos.
"""

# ── Nest ──────────────────────────────────────────────────────────────────────

FORAGING_NEST_AREA_SIDE: float = 0.2 * 10.0   # = nest_arealimits * area_limits
"""
Lado del área cuadrada del nest (m).

Los robots depositan objetos en posiciones aleatorias dentro de este cuadrado,
evitando superposición en el punto exacto del nest.
"""

FORAGING_NEST_POSITION: list = [
    FORAGING_NEST_AREA_SIDE / 2,
    FORAGING_NEST_AREA_SIDE / 2,
]
"""Posición [x, y] del centro del nest (m). Esquina suroeste del área."""

FORAGING_NEST_RADIUS: float = 4.0
"""
Radio de detección del nest (m).

Un robot con objeto detecta el nest cuando está dentro de este radio
y en su campo de visión de influencia.
"""

FORAGING_DEPOSIT_RADIUS: float = 0.4
"""
Radio de depósito efectivo (m).

Un robot deposita el objeto cuando su distancia al nest es ≤ este valor.
Debe ser mayor que el desplazamiento por iteración (~0.3 m/iter con DT=1.0).
"""

# ── Objectbox ─────────────────────────────────────────────────────────────────

FORAGING_BOX_CENTER: float = 0.75
"""
Centro normalizado del objectbox (fracción de AREA_LIMITS).

Con AREA_LIMITS=10: centro en (7.5, 7.5).
"""

FORAGING_BOX_LIMITS: float = 0.2
"""
Mitad del lado normalizado del objectbox.

Con BOX_CENTER=0.75 y BOX_LIMITS=0.2:
  objetos distribuidos en x ∈ [5.5, 9.5], y ∈ [5.5, 9.5].
"""

FORAGING_BOX_RADIUS: float = 2.5
"""
Radio de detección del objectbox (m).

Un robot sin objeto detecta la zona de caja cuando está dentro de este radio
y en su campo de visión de influencia.
"""

FORAGING_PICK_RADIUS: float = 0.4
"""
Radio de recolección efectivo (m).

Un robot recoge un objeto disponible cuando su distancia al objeto es ≤ este valor.
Debe ser mayor que el desplazamiento por iteración (~0.3 m/iter con DT=1.0)
para garantizar que el robot no pase por encima del objeto sin detectarlo.
"""

# -*- coding: utf-8 -*-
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
"""Radio físico del robot (m). Ajustable según el diseño del robot."""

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
"""
Lado del area cuadrada de simulacion para aggregation y foraging (m).
Farming usa FARMING_AREA_LIMITS definido en su propia seccion.
"""

FARMING_AREA_LIMITS: float = 100.0
"""Lado del área cuadrada de simulación (m)."""

INFLUENCE_POSITION: list = [AREA_LIMITS * 0.75, AREA_LIMITS * 0.75]
"""Posición [x, y] de la fuente de influencia (punto de agregación)."""

INFLUENCE_STIMULUS_RADIUS: float = 0.3
"""
Radio físico del estímulo de aggregation (m). Componente r_s del modelo ri + rs.

La detección ocurre cuando la zona sensorial del robot (r_I = i_r) intersecta
el radio del estímulo: dist(robot, estímulo) ≤ i_r + r_s.
Con i_r + r_s se normaliza también E2 del fuzzy y la escala de voltaje.
"""

# ── Zona de spawn ─────────────────────────────────────────────────────────────

SPAWN_FRACTION: float     = 0.22
"""Fraccion del area usada como zona de spawn para aggregation (lado del cuadrado SW)."""

AGGREGATION_SPAWN_SIDE: float = AREA_LIMITS * SPAWN_FRACTION
"""
Lado del cuadrado de spawn para aggregation (m).
Coincide exactamente con el cuadrado gris que se dibuja en la animacion.
Con AREA_LIMITS=10 y SPAWN_FRACTION=0.22: 2.2 m de lado.
"""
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

FARMING_ANIMATION_INTERVAL: int = 20
"""
Milisegundos entre frames en la animación de farming (Pygame).

Farming usa un área 100x100 m con miles de iteraciones, por lo que se
reproduce a mayor velocidad (20 ms = 50 fps). La simulación física no
cambia — solo la velocidad de reproducción de la animación.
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

FORAGING_DEFAULT_INFLUENCE_RADIUS: float = 2.35
"""
Radio de influencia por defecto del robot en foraging (m). Componente r_I.

Valor usado cuando no se especifica i_r en run(). El rango efectivo de
detección de objetos es i_r + FORAGING_OBJECT_STIMULUS_RADIUS = 2.5 m.
Ajustable según el alcance real del sensor del robot.
"""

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

FORAGING_NEST_AREA_SIDE: float = 0.2 * AREA_LIMITS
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

FORAGING_NEST_RADIUS: float = 3.6
"""
Radio sensor del robot hacia el nest (m). Componente r_I del modelo ri + rs.

El rango efectivo de detección es FORAGING_NEST_RADIUS + FORAGING_NEST_STIMULUS_RADIUS
= 4.0 m — igual al valor original, ahora descompuesto explícitamente.
"""

FORAGING_NEST_STIMULUS_RADIUS: float = 0.4
"""
Radio físico del nest como estímulo de influencia (m). Componente r_s.

Modela el tamaño físico del área de depósito: el robot empieza a detectar
el nest cuando su sensor (r_I) toca este radio.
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

FORAGING_BOX_RADIUS: float = 2.35
"""
Radio sensor del robot hacia el objectbox (m). Componente r_I del modelo ri + rs.

El rango efectivo de detección es FORAGING_BOX_RADIUS + FORAGING_OBJECT_STIMULUS_RADIUS
= 2.5 m — igual al valor original, ahora descompuesto explícitamente.
"""

FORAGING_OBJECT_STIMULUS_RADIUS: float = 0.15
"""
Radio físico de los objetos como estímulo de influencia (m). Componente r_s.

Modela el tamaño físico del objeto/zona de objetos: el robot empieza a
detectar el objectbox cuando su sensor (r_I) toca este radio.
Aplica tanto a la detección de la zona general (box_radius) como a la
detección de objetos individuales (pick_radius * 6).
"""

FORAGING_PICK_RADIUS: float = 0.4
"""
Radio de recolección efectivo (m).

Un robot recoge un objeto disponible cuando su distancia al objeto es ≤ este valor.
Debe ser mayor que el desplazamiento por iteración (~0.3 m/iter con DT=1.0)
para garantizar que el robot no pase por encima del objeto sin detectarlo.
"""

# ══════════════════════════════════════════════════════════════════════════════
# Parámetros exclusivos de la tarea de FARMING
# ══════════════════════════════════════════════════════════════════════════════
# Referencia:
#   Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
#   based on repulsion, attraction and influence. Autonomous Robots.

# ── Parcelas ──────────────────────────────────────────────────────────────────

FARMING_PLOT_LENGTH: float = 75.0
"""
Longitud de cada segmento de parcela (m).

El segmento se centra en X dentro del área. Con FARMING_AREA_LIMITS=100:
el segmento va de x=(10-6)/2=2.0 a x=8.0.
Debe ser < AREA_LIMITS para dejar pasillos laterales navegables.
"""

FARMING_PLOT_REPULSION: float = 0.3
"""
Radio de repulsión virtual de las parcelas (m).

Los robots detectan la parcela como fuente repulsiva cuando su distancia
al punto más cercano del segmento es ≤ este valor. Debe ser ≥ pick_radius
para evitar que un robot intente recoger un objeto y colisione con la parcela.
"""

FARMING_STRIP_WIDTH: float = 1.0

FARMING_PLOT_SEPARATION: float = 4
"""
Distancia centro a centro entre parcelas adyacentes (m).

Con STRIP_WIDTH=4.0 y PLOT_REPULSION=1.0:
  corredor libre entre franjas = 12 - 2*4 - 2*1 = 2 m — suficiente para robots Khepera III.
"""

FARMING_MAX_PLOTS: int = 20
"""
Número máximo de parcelas que caben en el área con los parámetros actuales.

Calculado como: floor((FARMING_AREA_LIMITS - 2*FARMING_PLOT_MARGIN_Y - 2*(STRIP_WIDTH+REPULSION))
                      / SEPARATION) + 1
Se recalcula automáticamente en run() y se usa para validar n_plots del usuario.
"""

FARMING_PLOT_MARGIN_Y: float = 15.0
"""
Margen en Y en los extremos del área (m).

Reserva espacio para el nest (esquina SW) y para maniobra libre de robots
en los bordes superior e inferior sin interferir con las parcelas.
"""

"""
Ancho de la franja de objetos a cada lado de la parcela (m).

Los objetos se distribuyen aleatoriamente en y ∈ [y_plot + REPULSION, y_plot + REPULSION + STRIP_WIDTH]
(franja superior) y simétricamente en la franja inferior.
"""

# ── Nest ──────────────────────────────────────────────────────────────────────

FARMING_NEST_AREA_SIDE: float = 0.2 * FARMING_AREA_LIMITS
"""Lado del área cuadrada del nest (m). Idéntico a foraging."""

FARMING_NEST_POSITION: list = [
    FARMING_NEST_AREA_SIDE / 2,
    FARMING_NEST_AREA_SIDE / 2,
]
"""Posición [x, y] del centro del nest (m). Esquina suroeste del área."""

FARMING_NEST_RADIUS: float = 38.5
"""
Radio sensor del robot hacia el nest (m). Componente r_I del modelo ri + rs.

El rango efectivo de detección es FARMING_NEST_RADIUS + FARMING_NEST_STIMULUS_RADIUS
= 40.0 m — igual al valor original, ahora descompuesto explícitamente.
En farming el nest debe cubrir la diagonal completa del área para garantizar
que cualquier robot con objeto siempre detecte el nest.
"""

FARMING_NEST_STIMULUS_RADIUS: float = 1.5
"""
Radio físico del nest de farming como estímulo de influencia (m). Componente r_s.
"""

FARMING_DEPOSIT_RADIUS: float = 0.5
"""
Radio de depósito efectivo (m).
Debe ser > desplazamiento por iteración (~0.3 m/iter con DT=1.0).
"""

# ── Recolección ───────────────────────────────────────────────────────────────

FARMING_PICK_RADIUS: float = 0.4
"""
Radio de recolección efectivo (m).

Debe ser > desplazamiento por iteración (~0.3 m/iter con DT=1.0) para
garantizar que el robot no pase por encima del objeto sin detectarlo.
Calibrado igual que FORAGING_PICK_RADIUS para consistencia entre variantes.
"""

FARMING_OBJECT_STIMULUS_RADIUS: float = 0.2
"""
Radio físico de los objetos de farming como estímulo de influencia (m). Componente r_s.
Aplica tanto a FARMING_INFLUENCE_RADIUS (objeto individual) como a
FARMING_CORRIDOR_RADIUS (señal de zona de corredor).
"""

FARMING_INFLUENCE_RADIUS: float = 7.8
"""
Radio sensor del robot hacia el objeto objetivo (m). Componente r_I del modelo ri + rs.

El rango efectivo de detección es FARMING_INFLUENCE_RADIUS + FARMING_OBJECT_STIMULUS_RADIUS
= 8.0 m — igual al valor original, ahora descompuesto explícitamente.
"""

FARMING_CORRIDOR_RADIUS: float = 11.8
"""
Radio sensor del robot hacia el corredor lateral (m). Componente r_I del modelo ri + rs.

El rango efectivo de detección es FARMING_CORRIDOR_RADIUS + FARMING_OBJECT_STIMULUS_RADIUS
= 12.0 m — igual al valor original, ahora descompuesto explícitamente.
Debe superar a FARMING_INFLUENCE_RADIUS para que el robot siempre tenga
señal de navegación de área aunque no vea objetos individuales.
"""

# ── Limite de iteraciones ──────────────────────────────────────────────────────

FARMING_DEFAULT_INFLUENCE_RADIUS: float = 7.8
"""
Radio de influencia por defecto del robot en farming (m). Componente r_I.

Valor usado cuando no se especifica i_r en run(). El rango efectivo de
detección de objetos es i_r + FARMING_OBJECT_STIMULUS_RADIUS = 8.0 m.
Ajustable según el alcance real del sensor del robot (max ~4 m para
ultrasónico, mayor para LiDAR/ToF).
"""

FARMING_CORRIDOR_RATIO: float = 1.5
"""
Ratio corredor / objeto para el radio de detección de zona de corredor.

corridor_radius = i_r * FARMING_CORRIDOR_RATIO
Preserva la relación corredor > objeto para cualquier valor de i_r,
garantizando que el robot siempre tenga señal de navegación de área
aunque no detecte objetos individuales.
Valor 1.5 reproduce el comportamiento original (12.0 / 8.0 = 1.5).
"""

FARMING_ITERS_PER_TRIP: int = 8000
"""
Iteraciones estimadas por viaje completo (busqueda + traslado + retorno).

Con area 100x100 m, diagonal ~141 m y velocidad ~0.3 m/s, un viaje completo
en peor caso ronda 940 iters solo de movimiento. Con rodeos obligatorios por
parcelas y congestion entre robots el overhead real puede duplicar ese valor.
El factor 8000 da margen suficiente para escenarios densos y bajo ratio
robots/objetos. Se escala adicionalmente por n_plots con PLOTS_TIME_FACTOR.
"""

FARMING_MIN_ITER: int = 2000
"""Piso minimo de iteraciones para farming."""

FARMING_PLOTS_TIME_FACTOR: float = 2.5
"""
Factor multiplicador de max_iter por cada parcela presente en el escenario.

Con muchas parcelas los robots deben rodear mas barreras, lo que incrementa
el tiempo efectivo por viaje. El max_iter se escala como:
  max_iter_final = max_iter_base * (1 + (n_plots - 1) * PLOTS_TIME_FACTOR / 10)
Con 1 parcela el factor es 1.0 (sin cambio). Con 5 parcelas y factor=2.5:
  escalado = 1 + 4 * 2.5 / 10 = 2.0 --> doble de tiempo base.
"""

FARMING_CHASE_TIMEOUT: int = 500
"""
Iteraciones maximas que un robot persigue el mismo objeto sin recogerlo.

Si un robot mantiene target_object[i] >= 0 durante este numero de iteraciones
sin lograr recoger el objeto, libera el target y reasigna al siguiente objeto
disponible mas cercano en una franja diferente. Evita que objetos de franjas
internas queden inalcanzables de forma indefinida.
"""

# ══════════════════════════════════════════════════════════════════════════════
# Parámetros exclusivos de la tarea de PREY-PREDATOR (paper 2021b)
# ══════════════════════════════════════════════════════════════════════════════
# Predadores: RAOI completo (R, O, A entre ellos; I apunta a la presa más
# cercana detectada, tratada como estímulo móvil con el modelo ri+rs).
# Presas: solo repulsión (huyen de predadores, paredes y otras presas);
# sin orientación, atracción ni influencia. Sin repulsión activa, exploran
# libremente con el mismo mecanismo de random-walk que el resto del simulador.
#
# Condición de captura — "sectores de escape": cada predador dentro del
# radio de cooperación bloquea un arco angular alrededor de la presa; cada
# pared cercana bloquea el arco que apunta hacia afuera del área. Si el hueco
# libre máximo entre los arcos bloqueados es menor al umbral, y hay al menos
# MIN_PREDATORS_FOR_CAPTURE predadores cooperando, la presa queda atrapada
# (cubre tanto "rodeada en el centro" como "arrinconada en una pared" con la
# misma fórmula).

PREY_STIMULUS_RADIUS: float = 0.3
"""
Radio de "brillo" de la presa como estímulo de influencia (m). Componente r_s.

La presa emite señal omnidireccional (FOV 360°) — los predadores la detectan
cuando su sensor (i_r, parámetro de run()) toca este radio:
    dist(predador, presa) ≤ i_r + PREY_STIMULUS_RADIUS
Análogo a la baliza de aggregation.
"""

PREY_REPULSION_RADIUS_RECOMMENDED: float = 0.6
"""
Valor recomendado (no forzado) para el radio adicional de repulsión de la
presa (prey_r_r en run()), mostrado como sugerencia en el prompt de consola.

Se recomienda que sea mayor que el r_r típico de los predadores para que la
presa empiece a huir desde más lejos que la distancia de colisión física
entre predadores. El valor final lo decide el usuario en cada corrida.
"""

COOPERATION_RADIUS_USES_ATTRACTION: bool = True
"""
Si True, el radio de cooperación para la detección de encierro (cuántos
predadores "cuentan" para bloquear un sector angular) reutiliza r_attraction
(a_r + ROBOT_BODY_RADIUS) — el mismo radio donde los predadores ya se
consideran agrupados. Evita introducir un parámetro arbitrario adicional.
"""

ENCIRCLEMENT_BLOCK_MODEL: str = "geometric"
"""
Modelo usado para el ancho angular que bloquea cada predador alrededor de
la presa. "geometric" calcula el ancho dinámicamente según la distancia
real: half_width = asin(r_repulsion_predator / distancia), igual que el
ángulo subtendido por un obstáculo circular. Un predador que toca a la
presa bloquea hasta 180°; uno lejano bloquea un arco angosto. Este modelo
reemplazó a un ángulo fijo (40°) que en pruebas resultó insuficiente para
producir capturas incluso con varios predadores en contacto directo —
el bloqueo angular real de un robot depende físicamente de cuán cerca
está, no es una constante independiente de la distancia.
"""

WALL_BLOCK_ANGLE: float = math.radians(180)
"""
Ancho angular (rad) que bloquea una pared detectada cerca de la presa.
Centrado en la dirección que apunta hacia afuera del área (perpendicular
a la pared). Una pared bloquea efectivamente medio círculo de escape.
"""

ENCIRCLEMENT_GAP_THRESHOLD: float = math.radians(20)
"""
Hueco angular libre máximo (rad) por debajo del cual la presa se considera
sin ruta de escape. Si el espacio libre más grande entre todos los arcos
bloqueados (predadores + paredes) es menor a este umbral, la presa es
capturada en esa iteración.

Reducido de 30° a 20° para exigir un cerco genuinamente cerrado — con 30°
una presa todavía tenía un hueco angular notorio (equivalente a ~0.5 m de
ancho libre a 1.5 m de distancia) y se consideraba "atrapada" de forma
permisiva.
"""

MIN_PREDATORS_FOR_CAPTURE: int = 3
"""
Número mínimo de predadores dentro del radio de cooperación requerido para
que la captura sea válida. Evita que una presa arrinconada sin suficientes
predadores cerca se marque como capturada solo por geometría de pared.

Aumentado de 2 a 3 — con solo 2 predadores cooperando el cerco rara vez es
genuinamente inescapable; el paper describe la captura como un esfuerzo
colectivo de varios robots, no de un par.
"""

PREY_SPEED_FACTOR: float = 1.15
"""
Factor multiplicativo aplicado a config.VOLTAGE para las presas, dándoles
una ventaja de velocidad moderada sobre los predadores (que usan los
voltajes base sin escalar). Con los voltajes de referencia actuales
(15-30 cm/s) el resultado se mantiene muy por debajo de V_MAX_LINEAR
(0.5 m/s), así que el incremento se refleja realmente en la velocidad
lineal sin saturar el límite físico.
"""

PREY_PREDATOR_ITERS_PER_CAPTURE: int = 600
"""
Iteraciones estimadas para que el enjambre de predadores capture una presa,
usado en el cálculo dinámico de max_iter:
    max_iter = max(PREY_PREDATOR_MIN_ITER, n_preys * ITERS_PER_CAPTURE)
"""

PREY_PREDATOR_MIN_ITER: int = 1500
"""Piso mínimo de iteraciones para prey-predator."""

PREY_PREDATOR_PRED_SPAWN_SIDE: float = AREA_LIMITS * SPAWN_FRACTION
"""
Lado (m) del cuadrado de spawn de los predadores, en la esquina suroeste
del área — mismo criterio que AGGREGATION_SPAWN_SIDE, igual que el resto
de las tareas del simulador.
"""

PREY_PREDATOR_PREY_SPAWN_SIDE: float = AREA_LIMITS * SPAWN_FRACTION * 0.6
"""
Lado (m) del cuadrado de spawn de las presas, centrado en el área
(área_limits/2, área_limits/2). Más pequeño que el de los predadores ya
que normalmente hay menos presas que predadores.
"""

import numpy as np
import pyvista as pv

# ============================================================
# 1. Simulation parameters
# ============================================================

nx, ny, nz = 60, 20, 20

dx = 0.01
alpha = 1.2e-3

# Stable explicit timestep for 1D conduction
dt = 0.40 * dx**2 / alpha

# ============================================================
# 2. Initial temperature
# ============================================================

T = np.full((nx, ny, nz), 20.0, dtype=np.float64)

# Hot left section
T[4:21, 5:15, 5:15] = 100.0

# Solid mask
solid_mask = np.zeros((nx, ny, nz), dtype=bool)
solid_mask[4:56, 5:15, 5:15] = True

# ============================================================
# 3. Heat conduction solver (X direction only)
# ============================================================

def step_heat(temp, mask):

    left = np.empty_like(temp)
    right = np.empty_like(temp)

    left[1:] = temp[:-1]
    left[0] = temp[0]

    right[:-1] = temp[1:]
    right[-1] = temp[-1]

    # Insulated boundaries
    left_mask = np.zeros_like(mask)
    right_mask = np.zeros_like(mask)

    left_mask[1:] = mask[:-1]
    right_mask[:-1] = mask[1:]

    left[mask & ~left_mask] = temp[mask & ~left_mask]
    right[mask & ~right_mask] = temp[mask & ~right_mask]

    laplacian = (
        left - 2.0 * temp + right
    ) / dx**2

    next_T = temp.copy()

    next_T[mask] += alpha * dt * laplacian[mask]

    return next_T


# ============================================================
# 4. Build longitudinal cross-section
# ============================================================

# A single plane through the middle of the block.
# Cell dimensions: nx x 1 x nz

section_grid = pv.ImageData(
    dimensions=(nx + 1, 2, nz + 1),
    spacing=(dx, dx, dx),
    origin=(0, 10 * dx, 0),
)

# Use the center Y row of the simulation
section_grid.cell_data["Temperature"] = (
    T[:, 10, :].ravel(order="F").copy()
)

section_grid.cell_data["Solid"] = (
    solid_mask[:, 10, :].ravel(order="F").astype(float)
)

section = section_grid.threshold(
    0.5, scalars="Solid"
)

# ============================================================
# 5. Plotter
# ============================================================

plotter = pv.Plotter(
    window_size=(1200, 800),
    title="3D Heat Conduction - Left to Right"
)

plotter.set_background("#202735")
plotter.enable_lightkit()

# Temperature-colored longitudinal section
plotter.add_mesh(
    section,
    scalars="Temperature",
    preference="cell",
    cmap="turbo",
    clim=[20, 100],
    show_edges=False,
    scalar_bar_args={
        "title": "Temperature (°C)",
        "vertical": True,
    }
)

# 3D outline
outline = pv.Cube(
    center=(30 * dx, 10 * dx, 10 * dx),
    x_length=52 * dx,
    y_length=10 * dx,
    z_length=10 * dx,
)

plotter.add_mesh(
    outline,
    style="wireframe",
    color="white",
    line_width=2,
)

# Contact interface marker
contact = pv.Plane(
    center=(21 * dx, 10 * dx, 10 * dx),
    direction=(1, 0, 0),
    i_size=10 * dx,
    j_size=10 * dx,
)

plotter.add_mesh(
    contact,
    color="#ffd166",
    style="wireframe",
    line_width=3,
)

# Labels
plotter.add_point_labels(
    [
        (12 * dx, 10 * dx, 10 * dx),
        (40 * dx, 10 * dx, 10 * dx),
    ],
    ["HOT END", "COLD END"],
    font_size=16,
    text_color="white",
    point_size=0,
    shape=None,
)

time_text = plotter.add_text(
    "Time: 0.00 s",
    position="upper_left",
    font_size=16,
    color="white",
)

plotter.add_text(
    "TRANSIENT HEAT CONDUCTION",
    position="upper_edge",
    font_size=18,
    color="white",
)

plotter.camera_position = [
    (0.30, -0.55, 0.72),
    (0.30, 0.10, 0.10),
    (0, 0, 1),
]

# ============================================================
# 6. Animation
# ============================================================

sim_time = 0.0
substeps = 10

def animate(step):

    global T, sim_time

    # Advance numerical simulation
    for _ in range(substeps):
        T = step_heat(T, solid_mask)
        sim_time += dt

    # Update cross-section temperature
    values = T[:, 10, :].ravel(order="F").copy()

    section.cell_data["Temperature"] = values

    section.GetCellData().GetArray(
        "Temperature"
    ).Modified()

    section.Modified()

    # Update displayed time
    time_text.SetText(
        0, f"Time: {sim_time:.2f} s"
    )

    # Diagnostics
    if step % 20 == 0:

        print(
            f"Time: {sim_time:.2f}s | "
            f"Hot: {T[10,10,10]:.2f}°C | "
            f"Interface: {T[20,10,10]:.2f}°C | "
            f"Cold: {T[40,10,10]:.2f}°C"
        )


# ============================================================
# 7. Start animation
# ============================================================

plotter.add_timer_event(
    max_steps=1000000,
    duration=30,
    callback=animate,
)

# Closing the window exits the event loop
plotter.show()

import numpy as np
import pyvista as pv

# 1. Grid and simulation parameters
nx, ny, nz = 60, 20, 20
dx = 0.01  # m
alpha = 1.2e-3  # thermal diffusivity tuned so conduction is clearly visible
dt = 0.20 * (dx**2) / (6.0 * alpha)

# Initial temperatures: left block hot (100 C), right block cool (20 C)
T = np.full((nx, ny, nz), 20.0, dtype=np.float64)
T[4:21, 5:15, 5:15] = 100.0
T[21:56, 5:15, 5:15] = 20.0

# Solid mask for both touching blocks (contact interface at x = 21 * dx)
solid_mask = np.zeros((nx, ny, nz), dtype=bool)
solid_mask[4:56, 5:15, 5:15] = True

# Build PyVista grid and extract surface of the two touching solid blocks
grid = pv.ImageData(
    dimensions=(nx, ny, nz), spacing=(dx, dx, dx), origin=(0.0, 0.0, 0.0)
)
grid.point_data["Solid"] = solid_mask.ravel(order="F").astype(float)

bodies_surf = grid.threshold(value=0.5, scalars="Solid").extract_surface()

# Map surface vertices to grid indices once
body_pts = bodies_surf.points
ix = np.clip(np.round(body_pts[:, 0] / dx).astype(int), 0, nx - 1)
iy = np.clip(np.round(body_pts[:, 1] / dx).astype(int), 0, ny - 1)
iz = np.clip(np.round(body_pts[:, 2] / dx).astype(int), 0, nz - 1)

bodies_surf["Temperature (C)"] = T[ix, iy, iz]



def step_heat(temp, mask, dt_step, dx_step, diff):

    # Only X-direction heat conduction
    padded = np.pad(temp, ((1, 1), (0, 0), (0, 0)), mode="edge")

    d2T_dx2 = (
        padded[2:, :, :]
        - 2.0 * padded[1:-1, :, :]
        + padded[:-2, :, :]
    ) / dx_step**2

    next_T = temp.copy()

    next_T[mask] += diff * dt_step * d2T_dx2[mask]

    return next_T



# 2. Plotter setup
plotter = pv.Plotter()
plotter.set_background("#bfcc97")
plotter.enable_lightkit()

plotter.add_mesh(
    bodies_surf,
    scalars="Temperature (C)",
    cmap="coolwarm",
    clim=[20.0, 100.0],
    lighting=True,
    scalar_bar_args={"title": "Temperature (°C)"},
)

# Subtle edges and contact boundary marker at x = 21 * dx
plotter.add_mesh(
    bodies_surf.extract_all_edges(), color="#222222", opacity=0.12, line_width=1
)

contact_x = 21 * dx
contact_plane = pv.Plane(
    center=(contact_x, 10 * dx, 10 * dx),
    direction=(1.0, 0.0, 0.0),
    i_size=10 * dx,
    j_size=10 * dx,
)
plotter.add_mesh(contact_plane, color="#ffd166", style="wireframe", line_width=2)

time_text = plotter.add_text(
    "t = 0.000 s", position="upper_left", font_size=12, color="#111111"
)

plotter.camera_position = [
    (0.30, -0.55, 0.42),
    (0.30, 0.10, 0.10),
    (0.0, 0.0, 1.0),
]

# 3. Interactive update loop (bypasses timer-event backend quirks)
plotter.title = "3D Heat Conduction Simulation"
plotter.show(interactive_update=True, auto_close=False)

sim_time = 0.0
substeps = 120

try:
    while True:
        for _ in range(substeps):
            T = step_heat(T, solid_mask, dt, dx, alpha)
            sim_time += dt

        bodies_surf["Temperature (C)"] = T[ix, iy, iz]
        time_text.SetText(0, f"t = {sim_time:.3f} s")
        plotter.update()
except (KeyboardInterrupt, AttributeError, RuntimeError):
    pass
finally:
    plotter.close()
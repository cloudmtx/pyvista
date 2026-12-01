import numpy as np
import pyvista as pv


def s_curve_x(y, R):
    """
    Returns x along the Taijitu S-curve for y in [-R, R].
    - Top half (0 <= y <= R): circle centered at (0, +R/2) with radius R/2 -> x = -sqrt((R/2)^2 - (y - R/2)^2)
    - Bottom half (-R <= y < 0): circle centered at (0, -R/2) with radius R/2 -> x = +sqrt((R/2)^2 - (y + R/2)^2)
    """
    r_half = R / 2.0
    y_arr = np.asarray(y, dtype=float)
    x_out = np.zeros_like(y_arr)

    top_mask = y_arr >= 0.0
    if np.any(top_mask):
        dy = np.clip(y_arr[top_mask] - r_half, -r_half, r_half)
        x_out[top_mask] = -np.sqrt(np.maximum(0.0, r_half**2 - dy**2))

    bot_mask = ~top_mask
    if np.any(bot_mask):
        dy = np.clip(y_arr[bot_mask] + r_half, -r_half, r_half)
        x_out[bot_mask] = +np.sqrt(np.maximum(0.0, r_half**2 - dy**2))

    return x_out


def make_side_prism(side, R, H, n_y=240, n_u=20):
    """
    Builds a non-overlapping 3D extruded mesh for side='right' (Yin) or side='left' (Yang)
    bounded between the S-curve and the outer circle of radius R.
    """
    # Avoid exact +/-R poles where x_left == x_right == 0 by clamping slightly inside (-R, R)
    eps_y = 1e-6 * R
    y_vals = np.linspace(-R + eps_y, R - eps_y, n_y)
    u_vals = np.linspace(0.0, 1.0, n_u)

    # U along y (rows), V along u (cols)
    Y, U = np.meshgrid(y_vals, u_vals, indexing="ij")
    xs = s_curve_x(Y, R)
    r_outer_x = np.sqrt(np.maximum(0.0, R**2 - Y**2))

    if side == "right":
        x_end = +r_outer_x
    elif side == "left":
        x_end = -r_outer_x
    else:
        raise ValueError("side must be 'right' or 'left'")

    X = xs + U * (x_end - xs)

    z0 = -H / 2.0
    z1 = +H / 2.0
    grid = pv.StructuredGrid(
        np.stack([X, X], axis=-1),
        np.stack([Y, Y], axis=-1),
        np.stack([np.full_like(X, z0), np.full_like(X, z1)], axis=-1),
    )
    return grid.extract_surface().triangulate().clean()


def build_taichi(R=2.0, H=0.3):
    yin_half = make_side_prism("right", R=R, H=H)
    yang_half = make_side_prism("left", R=R, H=H)

    # Inner eyes placed cleanly on top/bottom faces
    dot_R = R / 6.0
    dot_H = 0.05
    z_top = H / 2.0 + dot_H / 2.0 + 0.001
    z_bot = -H / 2.0 - dot_H / 2.0 - 0.001

    black_dot = pv.Cylinder(
        center=(0.0, -R / 2.0, z_top),
        direction=(0.0, 0.0, 1.0),
        radius=dot_R,
        height=dot_H,
        resolution=72,
    ).merge(
        pv.Cylinder(
            center=(0.0, -R / 2.0, z_bot),
            direction=(0.0, 0.0, 1.0),
            radius=dot_R,
            height=dot_H,
            resolution=72,
        )
    )

    white_dot = pv.Cylinder(
        center=(0.0, R / 2.0, z_top),
        direction=(0.0, 0.0, 1.0),
        radius=dot_R,
        height=dot_H,
        resolution=72,
    ).merge(
        pv.Cylinder(
            center=(0.0, R / 2.0, z_bot),
            direction=(0.0, 0.0, 1.0),
            radius=dot_R,
            height=dot_H,
            resolution=72,
        )
    )

    # Outer border ring
    outer_ring = pv.Disc(inner=R, outer=R + 0.12, r_res=1, c_res=180).extrude(
        [0.0, 0.0, H + 0.04], capping=True
    )
    outer_ring.translate((0.0, 0.0, -(H + 0.04) / 2.0), inplace=True)

    return yin_half, yang_half, black_dot, white_dot, outer_ring


yin_half, yang_half, black_dot, white_dot, outer_ring = build_taichi()

plotter = pv.Plotter()
plotter.set_background("#2b303a")

plotter.add_mesh(yin_half, color="#E8BF46", smooth_shading=True)
plotter.add_mesh(yang_half, color="#ed2828", smooth_shading=True)
plotter.add_mesh(black_dot, color="#E8BF46", smooth_shading=True)
plotter.add_mesh(white_dot, color="#ed2828", smooth_shading=True)
plotter.add_mesh(
    outer_ring, color="#e7e29d", metallic=0.6, roughness=0.3, smooth_shading=True
)

plotter.view_isometric()
plotter.title = "Taijitu Model"
plotter.show()
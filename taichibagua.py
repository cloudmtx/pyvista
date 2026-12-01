import numpy as np
import pyvista as pv


def s_curve_x(y, R):
    """Returns x along the Taijitu S-curve for y in [-R, R]."""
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


def make_side_prism(side, R, H, n_y=220, n_u=20):
    """Builds a non-overlapping 3D extruded mesh for 'right' or 'left' half."""
    eps_y = 1e-6 * R
    y_vals = np.linspace(-R + eps_y, R - eps_y, n_y)
    u_vals = np.linspace(0.0, 1.0, n_u)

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


def make_bar_block(length, width, height, center, angle_deg):
    """Creates an oriented 3D box at `center` rotated by `angle_deg` around Z."""
    box = pv.Cube(
        center=(0.0, 0.0, 0.0), x_length=length, y_length=width, z_length=height
    )
    box.rotate_z(angle_deg, point=(0.0, 0.0, 0.0), inplace=True)
    box.translate(center, inplace=True)
    return box.triangulate().clean()


def make_trigram_bars(
    lines, radial_start, angle_deg, bar_len, bar_thick, bar_gap, gap_split, z_center, bar_h
):
    """
    Builds 3 bars for one trigram.
    `lines` is a 3-element tuple/list of 1 (solid) or 0 (broken).
    Radial direction points outward along `angle_deg`.
    """
    ang_rad = np.radians(angle_deg)
    rad_dir = np.array([np.cos(ang_rad), np.sin(ang_rad), 0.0])
    tan_dir = np.array([-np.sin(ang_rad), np.cos(ang_rad), 0.0])

    parts = []
    for idx, is_solid in enumerate(lines):
        r_mid = radial_start + idx * (bar_thick + bar_gap) + bar_thick / 2.0
        if is_solid:
            c = rad_dir * r_mid + np.array([0.0, 0.0, z_center])
            parts.append(make_bar_block(bar_thick, bar_len, bar_h, c, angle_deg))
        else:
            seg_len = (bar_len - gap_split) / 2.0
            offset_tan = gap_split / 2.0 + seg_len / 2.0
            c1 = rad_dir * r_mid + tan_dir * offset_tan + np.array([0.0, 0.0, z_center])
            c2 = rad_dir * r_mid - tan_dir * offset_tan + np.array([0.0, 0.0, z_center])
            parts.append(make_bar_block(bar_thick, seg_len, bar_h, c1, angle_deg))
            parts.append(make_bar_block(bar_thick, seg_len, bar_h, c2, angle_deg))

    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p)
    return merged.clean()


def build_bagua_tu(R_taiji=1.35, R_outer=2.45, H=0.25):
    # 1. Central Taijitu halves (symmetric in Z: -H/2 to +H/2)
    yin_half = make_side_prism("right", R=R_taiji, H=H)
    yang_half = make_side_prism("left", R=R_taiji, H=H)

    dot_R = R_taiji / 6.0
    dot_H = 0.05
    z_top = H / 2.0 + dot_H / 2.0 + 0.001
    z_bot = -(H / 2.0 + dot_H / 2.0 + 0.001)

    black_dot = pv.Cylinder(
        center=(0.0, -R_taiji / 2.0, z_top),
        direction=(0.0, 0.0, 1.0),
        radius=dot_R,
        height=dot_H,
        resolution=64,
    ).merge(
        pv.Cylinder(
            center=(0.0, -R_taiji / 2.0, z_bot),
            direction=(0.0, 0.0, 1.0),
            radius=dot_R,
            height=dot_H,
            resolution=64,
        )
    )

    white_dot = pv.Cylinder(
        center=(0.0, R_taiji / 2.0, z_top),
        direction=(0.0, 0.0, 1.0),
        radius=dot_R,
        height=dot_H,
        resolution=64,
    ).merge(
        pv.Cylinder(
            center=(0.0, R_taiji / 2.0, z_bot),
            direction=(0.0, 0.0, 1.0),
            radius=dot_R,
            height=dot_H,
            resolution=64,
        )
    )

    # 2. Outer disc/ring base (symmetric around z = 0)
    ring_H = H * 0.92
    bagua_disc = pv.Disc(inner=R_taiji, outer=R_outer, r_res=1, c_res=180).extrude(
        [0.0, 0.0, ring_H], capping=True
    )
    bagua_disc.translate((0.0, 0.0, -ring_H / 2.0), inplace=True)

    # Divider ring between Taijitu and trigram band (symmetric around z = 0)
    div_H = H + 0.03
    divider_ring = pv.Disc(
        inner=R_taiji - 0.03, outer=R_taiji + 0.05, r_res=1, c_res=180
    ).extrude([0.0, 0.0, div_H], capping=True)
    divider_ring.translate((0.0, 0.0, -div_H / 2.0), inplace=True)

    # Outer circular border ring (symmetric around z = 0)
    rim_H = H + 0.03
    outer_rim = pv.Disc(
        inner=R_outer - 0.03, outer=R_outer + 0.03, r_res=1, c_res=180
    ).extrude([0.0, 0.0, rim_H], capping=True)
    outer_rim.translate((0.0, 0.0, -rim_H / 2.0), inplace=True)

    # 3. Eight Trigrams (Earlier Heaven arrangement, mirrored symmetrically on +Z and -Z)
    trigrams = [
        (90.0, [1, 1, 1]),   # Qian (Heaven)
        (45.0, [1, 1, 0]),   # Dui (Lake)
        (0.0, [1, 0, 1]),    # Li (Fire)
        (-45.0, [1, 0, 0]),  # Zhen (Thunder)
        (-90.0, [0, 0, 0]),  # Kun (Earth)
        (-135.0, [0, 0, 1]), # Gen (Mountain)
        (180.0, [0, 1, 0]),  # Kan (Water)
        (135.0, [0, 1, 1]),  # Xun (Wind)
    ]

    bar_len = 0.96
    bar_thick = 0.09
    bar_gap = 0.07
    gap_split = 0.11
    radial_start = R_taiji + 0.32
    bar_h = 0.06
    z_bar_top = ring_H / 2.0 + bar_h / 2.0 + 0.002
    z_bar_bot = -(ring_H / 2.0 + bar_h / 2.0 + 0.002)

    bars_mesh = None
    for angle_deg, lines in trigrams:
        top_bars = make_trigram_bars(
            lines, radial_start, angle_deg, bar_len, bar_thick, bar_gap, gap_split, z_bar_top, bar_h
        )
        bot_bars = make_trigram_bars(
            lines, radial_start, angle_deg, bar_len, bar_thick, bar_gap, gap_split, z_bar_bot, bar_h
        )
        combined_bars = top_bars.merge(bot_bars)
        bars_mesh = combined_bars if bars_mesh is None else bars_mesh.merge(combined_bars)

    return yin_half, yang_half, black_dot, white_dot, bagua_disc, divider_ring, outer_rim, bars_mesh.clean()


yin_half, yang_half, black_dot, white_dot, bagua_disc, divider_ring, outer_rim, bars_mesh = build_bagua_tu()

plotter = pv.Plotter()
plotter.set_background("#2b303a")

plotter.add_mesh(yin_half, color="#E8BF46", smooth_shading=True)
plotter.add_mesh(yang_half, color="#ed2828", smooth_shading=True)
plotter.add_mesh(black_dot, color="#E8BF46", smooth_shading=True)
plotter.add_mesh(white_dot, color="#ed2828", smooth_shading=True)

plotter.add_mesh(bagua_disc, color="#7a5bcf", smooth_shading=True)
plotter.add_mesh(divider_ring, color="#e7e29d", metallic=0.6, roughness=0.3, smooth_shading=True)
plotter.add_mesh(outer_rim, color="#e7e29d", metallic=0.6, roughness=0.3, smooth_shading=True)
plotter.add_mesh(bars_mesh, color="#f5f5f5", smooth_shading=True)

plotter.view_isometric()
plotter.title = "Taijitu and Bagua 3D Model"
plotter.show()
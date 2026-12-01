
import sys
import numpy as np
import pyvista as pv

from pyvista import examples
from pyvistaqt import QtInteractor
from qtpy.QtWidgets import QApplication, QMainWindow
from qtpy.QtCore import QTimer

# --------------------------------------------------
# Qt application
# --------------------------------------------------
app = QApplication.instance()
if app is None:
    app = QApplication(sys.argv)

window = QMainWindow()
window.setWindowTitle("Animated Earth - PyVista")
window.resize(1000, 800)

plotter = QtInteractor(window)
window.setCentralWidget(plotter)

# --------------------------------------------------
# Load Earth
# --------------------------------------------------
globe = examples.load_globe()
texture = examples.load_globe_texture()

original_points = globe.points.copy()

# Random scalar values
globe.point_data["scalars"] = np.random.rand(globe.n_points)

# --------------------------------------------------
# Display Earth
# --------------------------------------------------
actor = plotter.add_mesh(
    globe,
    texture=texture,
    scalars="scalars",
    cmap="turbo",
    show_edges=False,
    lighting=False,
)

plotter.set_background("black")
plotter.view_isometric()
plotter.reset_camera()

# --------------------------------------------------
# Animation
# --------------------------------------------------
frame = 0
scalars = np.random.rand(globe.n_points)

def animate():
    global frame, scalars

    # Shrink and expand
    scale = 0.35 + 0.65 * (1 + np.cos(frame * 0.055)) / 2

    globe.points = original_points * scale

    # Gradually change scalar values
    new_scalars = np.random.rand(globe.n_points)
    scalars = scalars * 0.95 + new_scalars * 0.05

    globe.point_data["scalars"] = scalars

    globe.Modified()
    globe.GetPoints().Modified()

    plotter.render()

    frame += 1

# --------------------------------------------------
# Qt timer
# --------------------------------------------------
timer = QTimer(window)
timer.timeout.connect(animate)
timer.start(40)

window.show()

app.exec()

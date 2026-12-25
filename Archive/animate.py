import time
import pyvista as pv

cube = pv.Cube()
plotter = pv.Plotter()
actor = plotter.add_mesh(cube, color="orange", show_edges=True)
plotter.add_axes()

running = True

def on_exit(obj, event):
    global running
    running = False

plotter.show(interactive_update=True)

if plotter.iren is not None and plotter.iren.interactor is not None:
    plotter.iren.interactor.AddObserver("ExitEvent", on_exit)

def is_window_open() -> bool:
    if not running:
        return False
    if getattr(plotter, "_closed", False):
        return False
    if plotter.render_window is None:
        return False
    if plotter.iren is not None and not getattr(plotter.iren, "initialized", True):
        return False
    return True

try:
    for _ in range(1000):
        if not is_window_open():
            break

        actor.RotateY(2)
        actor.RotateX(1)

        try:
            plotter.update()
        except Exception:
            break

        time.sleep(0.03)
except KeyboardInterrupt:
    pass
finally:
    try:
        plotter.close()
    except Exception:
        pass
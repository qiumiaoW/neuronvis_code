import ctypes
import time,os
import tempfile
import numpy as np
from itertools import cycle
from vispy import app, scene, io
from vispy.color import get_colormaps, BaseColormap
from vispy.visuals.transforms import STTransform




class Volume:
    def __init__(self) -> None:
        pass

class VolumeRender:
    def __init__(self) -> None:
        pass





ll = ctypes.cdll.LoadLibrary
current_path = os.path.dirname(__file__)
dllpath = os.path.join(current_path, "./plugins/fnt_libpy.dll")
 
print(dllpath)
imageLoader = ctypes.WinDLL(dllpath)


imageLoader.create.restype = ctypes.POINTER(ctypes.c_int)
# handler = imageLoader.create(b'../resource/y00004352.x00022272.hevc')

import urllib.request
url='http://10.10.48.110/data/221473/ch00hevc/z00002490/y00004352.x00021248.hevc'
response=urllib.request.urlopen(url)
buf=response.read()


print(len(buf))

with tempfile.TemporaryFile(suffix  = '.hevc',delete = False) as fp:
    fp.write(buf)
    fp.close()
    # os.remove(fp.name)
    handler = imageLoader.create(bytes(fp.name, encoding = "utf8"))
    
    print(handler)
    w = ctypes.c_longlong(0)
    h = ctypes.c_longlong(0)
    d = ctypes.c_longlong(0)
    imageLoader.getSizes.restype = ctypes.c_bool
    tag = imageLoader.getSizes(handler,ctypes.byref(w),ctypes.byref(h),ctypes.byref(d))
    print(tag,w,h,d)
    imageLoader.close(handler)
    ptr = (ctypes.c_char*(d.value*w.value*h.value*2))()

    x0 = ctypes.c_long(0)
    y0 = ctypes.c_long(0)
    z0 = ctypes.c_long(0)
    ystride = ctypes.c_longlong(w.value*2)
    zstride = ctypes.c_longlong(w.value*h.value*2)
    imageLoader.readData.restype = ctypes.c_bool
    tag = imageLoader.readData(handler,ptr,x0,y0,z0,ystride,zstride)
    tmp = np.frombuffer(ptr, dtype=np.uint16)

    os.remove(fp.name)


# Read volume

# vol1 = np.load(io.load_data_file('brain/mri.npz'))['data']
vol1 =tmp
vol1=vol1.reshape(d.value,w.value,h.value)

# Prepare canvas
canvas = scene.SceneCanvas(keys='interactive', size=(800, 600), show=True)
canvas.measure_fps()

# Set up a viewbox to display the image with interactive pan/zoom
view = canvas.central_widget.add_view()

# Create the volume visuals, only one is visible
volume1 = scene.visuals.Volume(vol1, parent=view.scene, threshold=0.025)
volume1.transform = scene.STTransform(translate=(64,64,0),scale=(0.325, 0.325, 1, 1))

# Create three cameras (Fly, Turntable and Arcball)
fov = 60.
cam1 = scene.cameras.FlyCamera(parent=view.scene, fov=fov, name='Fly')
cam2 = scene.cameras.TurntableCamera(parent=view.scene, fov=fov,
                                     name='Turntable')
cam3 = scene.cameras.ArcballCamera(parent=view.scene, fov=fov, name='Arcball')
view.camera = cam3  # Select turntable at first

# Create an XYZAxis visual
axis = scene.visuals.XYZAxis(parent=view)
s = STTransform(translate=(0, 0), scale=(50, 50, 150, 1))
affine = s.as_matrix()
axis.transform = affine


# create colormaps that work well for translucent and additive volume rendering
class TransFire(BaseColormap):
    glsl_map = """
    vec4 translucent_fire(float t) {
        return vec4(pow(t, 0.5), t, t*t, max(0, t*1.05 - 0.05));
    }
    """


class TransGrays(BaseColormap):
    glsl_map = """
    vec4 translucent_grays(float t) {
        return vec4(t*2, t*2, t*2, t*0.05);
    }
    """

# Setup colormap iterators
opaque_cmaps = cycle(get_colormaps())
translucent_cmaps = cycle([TransFire(), TransGrays()])
opaque_cmap = next(opaque_cmaps)
translucent_cmap = next(translucent_cmaps)

interp_methods = cycle(volume1.interpolation_methods)
interp = next(interp_methods)


# Implement axis connection with cam2
@canvas.events.mouse_move.connect
def on_mouse_move(event):
    if event.button == 1 and event.is_dragging:
        axis.transform.reset()

        axis.transform.rotate(cam2.roll, (0, 0, 1))
        axis.transform.rotate(cam2.elevation, (1, 0, 0))
        axis.transform.rotate(cam2.azimuth, (0, 1, 0))

        axis.transform.scale((50, 50, 0.001))
        axis.transform.translate((50., 50.))
        axis.update()


# Implement key presses
@canvas.events.key_press.connect
def on_key_press(event):
    global opaque_cmap, translucent_cmap
    if event.text == '1':
        cam_toggle = {cam1: cam2, cam2: cam3, cam3: cam1}
        view.camera = cam_toggle.get(view.camera, cam2)
        print(view.camera.name + ' camera')
        if view.camera is cam2:
            axis.visible = True
        else:
            axis.visible = False
    elif event.text == '2':
        methods = ['mip', 'translucent', 'iso', 'additive']
        method = methods[(methods.index(volume1.method) + 1) % 4]
        print("Volume render method: %s" % method)
        cmap = opaque_cmap if method in ['mip', 'iso'] else translucent_cmap
        volume1.method = method
        volume1.cmap = cmap

    elif event.text == '3':
        volume1.visible = not volume1.visible
        # volume2.visible = not volume1.visible
    elif event.text == '4':
        if volume1.method in ['mip', 'iso']:
            cmap = opaque_cmap = next(opaque_cmaps)
        else:
            cmap = translucent_cmap = next(translucent_cmaps)
        volume1.cmap = cmap
        # volume2.cmap = cmap
    elif event.text == '5':
        interp = next(interp_methods)
        volume1.interpolation = interp
        # volume2.interpolation = interp
        print(f"Interpolation method: {interp}")
    elif event.text == '0':
        cam1.set_range()
        cam3.set_range()
    elif event.text != '' and event.text in '[]':
        s = -0.025 if event.text == '[' else 0.025
        volume1.threshold += s
        # volume2.threshold += s
        th = volume1.threshold if volume1.visible else volume1.threshold
        print("Isosurface threshold: %0.3f" % th)

# for testing performance
# @canvas.connect
# def on_draw(ev):
# canvas.update()

if __name__ == '__main__':
    print(__doc__)
    app.run()
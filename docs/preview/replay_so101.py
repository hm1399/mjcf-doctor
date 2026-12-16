"""Recreate the SO-101 GIFs from the two README candidates with MuJoCo and FFmpeg."""

import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from mjcf_doctor.loader import load_model, safe_compile

SOURCE = Path("benchmarks/downloads/so_arm100/Simulation/SO101/so101_new_calib.urdf")
CONTACTS = Path("out/contacts/so101_new_calib_fixed.xml")
DYNAMICS = Path("out/dynamics/so101_new_calib_fixed.xml")
WIDTH = 864
LABEL_HEIGHT = 72


def display_model(spec, height, floor_z):
    """Keep the grid and lighting in a separate model used only for rendering."""
    scene = spec.copy()
    scene.visual.global_.offwidth = WIDTH
    scene.visual.global_.offheight = height
    scene.visual.global_.fovy = 30
    scene.visual.headlight.ambient = [0.34] * 3
    scene.visual.headlight.diffuse = [0.62] * 3
    scene.visual.headlight.specular = [0.0] * 3
    scene.worldbody.add_light(
        pos=[0.1, -0.2, 1.75],
        dir=[-0.1, 0.14, -1],
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.52] * 3,
        specular=[0.1] * 3,
        castshadow=False,
    )
    scene.add_texture(
        name="checker",
        type=mj.mjtTexture.mjTEXTURE_2D,
        builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mj.mjtMark.mjMARK_EDGE,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
        markrgb=[0.8] * 3,
        width=256,
        height=256,
    )
    mat = scene.add_material(name="grid", texuniform=True, texrepeat=[5, 5], specular=0)
    mat.textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = "checker"
    scene.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        pos=[0, 0, floor_z],
        group=2,
        contype=0,
        conaffinity=0,
        material="grid",
    )
    return safe_compile(scene)


def caption(view, text):
    """Render one heading in MuJoCo's own font, outside the camera image."""
    rect = mj.MjrRect(0, 0, WIDTH, LABEL_HEIGHT)
    with ExitStack() as stack:
        gl = mj.GLContext(WIDTH, LABEL_HEIGHT)
        stack.callback(gl.free)
        gl.make_current()
        context = mj.MjrContext(view, mj.mjtFontScale.mjFONTSCALE_300)
        stack.callback(context.free)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
        mj.mjr_rectangle(rect, 0.095, 0.165, 0.235, 1)
        width = sum(context.charWidth[ord(c)] for c in text)
        x = (WIDTH - width) / (2 * WIDTH)
        y = (LABEL_HEIGHT - context.charHeight) / (2 * LABEL_HEIGHT)
        mj.mjr_text(mj.mjtFont.mjFONT_NORMAL, text, context, x, y, 1, 1, 1)
        pixels = np.empty((LABEL_HEIGHT, WIDTH, 3), dtype=np.uint8)
        mj.mjr_readPixels(pixels, None, rect, context)
    return pixels[::-1].copy()


def render(path, output, *, jaw, height, first, side):
    spec = load_model(path).spec
    model = safe_compile(spec)
    data = mj.MjData(model)
    model.opt.timestep = 0.002
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)
    joint = model.joint("gripper").id
    frame = model.body("gripper_frame_link").id
    camera = mj.MjvCamera()
    if jaw:
        model.opt.gravity[:] = 0
        dof = model.jnt_dofadr[joint]
        data.qfrc_applied[dof] = 0.001
        label = f"Damping={model.dof_damping[dof]:g}   Armature={model.dof_armature[dof]:g}"
        camera.azimuth, camera.elevation, camera.distance = 111, -18, 0.269
        camera.lookat[:] = [0.327, 0, 0.231]
    else:
        excluded = any(
            {pair.bodyname1, pair.bodyname2} == {"base_link", "shoulder_link"}
            for pair in spec.excludes
        )
        label = "Base-shoulder contact " + ("OFF" if excluded else "ON")
        camera.azimuth, camera.elevation, camera.distance = 67, -28, 1.18
        camera.lookat[:] = [0.158, -0.082, 0.018]

    view = display_model(spec, height, -0.003 if jaw else -0.34)
    header = caption(view, f"{side}   |   {label}")
    state = mj.MjData(view)
    options = mj.MjvOption()
    options.geomgroup[:] = [0, 1, 1, 0, 0, 0]  # visual meshes and the reference grid
    positions = []
    with mj.Renderer(view, height=height, width=WIDTH) as renderer, output.open("wb") as stream:
        for step in range(51):
            if step:
                mj.mj_step(model, data)
            mj.mj_forward(model, data)
            if any(data.warning.number) or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"Invalid state at step {step} for {path}")
            positions.append(data.xpos[frame].copy())
            state.qpos[:] = data.qpos
            mj.mj_forward(view, state)
            renderer.update_scene(state, camera, scene_option=options)
            pixels = renderer.render()
            # Start the loop on a representative pose for viewers that show a static GIF.
            stream.seek(((step - first) % 51) * (header.nbytes + pixels.nbytes))
            header.tofile(stream)
            pixels.tofile(stream)
    q = model.jnt_qposadr[joint]
    return np.asarray(positions), np.degrees(data.qpos[q] - model.qpos0[q])


def replay(left, right, name, *, jaw):
    height = 528 if jaw else 744
    first = 50 if jaw else 36  # 100 ms jaw response or 72 ms peak arm separation
    with TemporaryDirectory() as tmp:
        command = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
        results = []
        for i, path in enumerate((left, right)):
            raw = Path(tmp) / f"{i}.rgb"
            side = "Before" if i == 0 else "After"
            results.append(render(path, raw, jaw=jaw, height=height, first=first, side=side))
            command.extend(
                [
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{WIDTH}x{height + LABEL_HEIGHT}",
                    "-framerate",
                    "15",
                    "-i",
                    str(raw),
                ]
            )
        # Both views pause on the cover frame and the initial pose.
        filters = (
            "[0:v]pad=iw+4:ih:color=0xeeeeee[l];"
            "[l][1:v]hstack=inputs=2,scale=1100:-2:flags=lanczos,"
            f"setpts='N+23*gt(N,0)+7*gt(N,{51 - first})',split[a][b];"
            "[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        subprocess.run(
            [
                *command,
                "-filter_complex",
                filters,
                "-fps_mode",
                "passthrough",
                "-loop",
                "0",
                "-final_delay",
                "7",
                f"out/{name}.gif",
            ],
            check=True,
        )
    if jaw:
        print("Gripper rotation (degrees)", *(round(angle, 3) for _, angle in results))
    else:
        distance = np.linalg.norm(results[0][0] - results[1][0], axis=1)
        print(
            f"Maximum gripper frame separation {distance.max() * 100:.2f} cm at {distance.argmax() * 2} ms"
        )


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        raise SystemExit("Install FFmpeg to encode the replays.")
    if not all(p.is_file() for p in (SOURCE, CONTACTS, DYNAMICS)):
        raise SystemExit("Run the SO-101 example in the README first.")
    replay(CONTACTS, DYNAMICS, "so101-gripper", jaw=True)
    replay(SOURCE, CONTACTS, "so101-contact", jaw=False)

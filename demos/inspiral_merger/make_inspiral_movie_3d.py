"""Render a 3D ParaView movie of the inspiral merger lapse from its NumPy snapshots.

The orbital plane (z = 0) of the lapse at every snapshot written by inspiral_merger.py is
drawn twice: flat, and warped by its value into a funnel floating above it, viewed at
three-quarters from above with a fixed [0, 1] plasma colour map. Each plane is cached as a
small legacy VTK file, rendered to PNG frames with ParaView and joined into an MP4 by ffmpeg.
make_inspiral_movies.py renders the 2D slice movies instead.
Lower SNAPSHOT_INTERVAL in inspiral_merger.py (e.g. 60) for a smooth movie.

Run from demos/inspiral_merger with ParaView's Python: pvpython make_inspiral_movie_3d.py
(on Perlmutter: module load paraview). Requires numpy and ffmpeg.

Writes output/movies/lapse_3d.mp4 (frames in output/movies/lapse_frames/).
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
from paraview.simple import (GetActiveViewOrCreate, GetColorTransferFunction, GetScalarBar, Hide, LegacyVTKReader,
                             Render, SaveScreenshot, Show, ColorBy, Transform, WarpByScalar)


INPUT_DIR = Path("output")            # snapshot directory written by inspiral_merger.py
MOVIE_DIR = INPUT_DIR / "movies"
FIELD = "lapse"                       # snapshot field to show (scalar: lapse, conformal_factor or trace_K)
HALF_WIDTH = 20.0                     # must match inspiral_merger.py
RESOLUTION = [1920, 1080]             # frame size in pixels ([3840, 2160] for 4K)
FPS = 15
WARP = 0.25                           # funnel depth as a fraction of the grid width
GAP = 0.35                            # gap between the two sheets as a fraction of the grid width


def write_planes(steps):
    """
    Cache the z = 0 plane of FIELD at every snapshot as a legacy VTK file.

    Args:
        steps: Sorted snapshot step numbers

    Returns:
        List of VTK file paths, one per snapshot
    """
    cache = MOVIE_DIR / f"{FIELD}_planes"
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, step in enumerate(steps, 1):
        path = cache / f"{FIELD}_{step:06d}.vtk"
        if not path.exists():
            field = np.load(INPUT_DIR / f"{FIELD}_step_{step:06d}.npy", mmap_mode="r")
            n = field.shape[0]
            dx = 2 * HALF_WIDTH / n
            plane = np.array(field[:, :, n // 2], dtype=">f4")  # big-endian for legacy VTK
            time = float(np.load(INPUT_DIR / f"time_step_{step:06d}.npy"))
            with open(path, "wb") as out:
                out.write((f"# vtk DataFile Version 3.0\nt={time}\nBINARY\nDATASET STRUCTURED_POINTS\n"
                           f"DIMENSIONS {n} {n} 1\nORIGIN {-HALF_WIDTH + dx / 2} {-HALF_WIDTH + dx / 2} 0\n"
                           f"SPACING {dx} {dx} 1\nPOINT_DATA {n * n}\nSCALARS {FIELD} float 1\n"
                           "LOOKUP_TABLE default\n").encode())
                out.write(plane.T.tobytes())  # VTK wants x fastest
        paths.append(str(path))
        print(f"\rcached plane {index}/{len(steps)}", end="", flush=True)
    print()
    return paths


def render_frames(paths):
    """
    Build the two-sheet ParaView scene and save one PNG per snapshot.

    Args:
        paths: VTK plane files from write_planes

    Returns:
        Directory holding the PNG frames
    """
    width = 2 * HALF_WIDTH
    reader = LegacyVTKReader(FileNames=paths)
    warp = WarpByScalar(Input=reader, Scalars=["POINTS", FIELD], Normal=[0, 0, 1], UseNormal=1, ScaleFactor=WARP * width)
    top = Transform(Input=warp)
    top.Transform.Translate = [0, 0, GAP * width]

    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = RESOLUTION
    view.OrientationAxesVisibility = 0
    view.UseColorPaletteForBackground = 0
    view.Background = [0.36, 0.35, 0.33]
    lut = GetColorTransferFunction(FIELD)
    for preset in ("Plasma (matplotlib)", "Plasma", "Inferno (matplotlib)", "Inferno"):  # name varies by version
        try:
            lut.ApplyPreset(preset, True)
            break
        except RuntimeError:
            pass
    for source in (reader, top):
        display = Show(source, view)
        ColorBy(display, ("POINTS", FIELD))
        display.LookupTable = lut
        display.Ambient = 0.15
    Hide(warp, view)
    lut.AutomaticRescaleRangeMode = "Never"  # fixed [0, 1] colours across frames (set after ColorBy)
    lut.RescaleTransferFunction(0.0, 1.0)
    bar = GetScalarBar(lut, view)
    bar.Title, bar.ComponentTitle, bar.Visibility = FIELD, "", 1

    middle = (WARP + GAP) * width / 2
    view.CameraFocalPoint = [0, 0, middle]
    view.CameraViewUp = [0, 0, 1]
    view.CameraPosition = [1.2 * width, -1.2 * width, middle + 1.6 * width]
    view.CameraViewAngle = 30

    frames = MOVIE_DIR / f"{FIELD}_frames"
    frames.mkdir(parents=True, exist_ok=True)
    times = list(reader.TimestepValues) or list(range(len(paths)))
    for index, time in enumerate(times):
        view.ViewTime = time
        Render(view)
        SaveScreenshot(str(frames / f"frame_{index:04d}.png"), view, ImageResolution=RESOLUTION)
        print(f"\rrendered frame {index + 1}/{len(times)}", end="", flush=True)
    print()
    return frames


if __name__ == "__main__":
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required to write the MP4; install it and put it on PATH")
    steps = sorted(int(path.stem.rsplit("_", 1)[-1]) for path in INPUT_DIR.glob("time_step_*.npy"))
    if not steps:
        raise SystemExit(f"No snapshots found in {INPUT_DIR}")
    print(f"Rendering {len(steps)} snapshots of {FIELD} from {INPUT_DIR}")
    frames = render_frames(write_planes(steps))
    movie = MOVIE_DIR / f"{FIELD}_3d.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", str(frames / "frame_%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(movie)], check=True)
    print(f"Saved {movie}")

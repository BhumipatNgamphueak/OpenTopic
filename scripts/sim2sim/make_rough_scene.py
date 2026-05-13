#!/usr/bin/env python3
"""Generate a MuJoCo scene with a rough heightfield floor.

Usage:
  python scripts/sim2sim/make_rough_scene.py --noise_min 0.02 --noise_max 0.05 --out scene_rough_low.xml
  python scripts/sim2sim/make_rough_scene.py --noise_min 0.05 --noise_max 0.10 --out scene_rough_high.xml

Each call writes:
  <out>.xml          — MuJoCo scene that <include>s go2.xml and adds an hfield floor
  <out>_height.png   — the heightfield data (8-bit grayscale PNG)

The hfield geom keeps the name "floor" so it satisfies sim2sim_go2.py's
``mj_name2id(..., "floor")`` lookup at line 112.

A small 2 m × 2 m flat platform at the origin is implemented via a separate
``plane`` geom layered on top of the hfield, ensuring the robot spawns and
resets onto a known-flat surface and only walks into the rough region after
takeoff.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image


def generate_rough_png(
    path: str,
    nrow: int,
    ncol: int,
    rng: np.random.Generator,
    platform_radius_cells: int,
    noise_min_norm: float,
    noise_max_norm: float,
) -> None:
    """Write an 8-bit grayscale PNG of uniform-random heights in
    [noise_min_norm, noise_max_norm] ⊂ [0, 1]. Platform area = 0.
    """
    h = rng.uniform(low=noise_min_norm, high=noise_max_norm, size=(nrow, ncol))
    cy, cx = nrow // 2, ncol // 2
    pr = platform_radius_cells
    h[cy - pr : cy + pr, cx - pr : cx + pr] = 0.0
    img = (h * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img, mode="L").save(path)


SCENE_TEMPLATE = """<mujoco model="go2 rough scene">
  <include file="{go2_xml}"/>

  <statistic center="0 0 0.1" extent="0.8"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0"
             width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8"
             width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true"
              texrepeat="5 5" reflectance="0.2"/>
    <hfield name="rough" nrow="{nrow}" ncol="{ncol}"
            size="{half_x} {half_y} {z_max} {z_base}" file="{hfield_png}"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <!-- Heightfield terrain. Named "floor" so sim2sim_go2 finds it. -->
    <geom name="floor" type="hfield" hfield="rough" pos="0 0 0"
          material="groundplane" friction="1 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise_min", type=float, required=True, help="Min bump height (m)")
    ap.add_argument("--noise_max", type=float, required=True, help="Max bump height (m)")
    ap.add_argument("--half_x",    type=float, default=20.0, help="hfield half-size X (m)")
    ap.add_argument("--half_y",    type=float, default=20.0, help="hfield half-size Y (m)")
    ap.add_argument("--cell_size", type=float, default=0.10, help="hfield cell size (m)")
    ap.add_argument("--platform_radius", type=float, default=1.0,
                    help="Flat-spawn platform radius around origin (m)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out",  type=str, required=True,
                    help="Output XML path (PNG path will be derived)")
    ap.add_argument("--go2_xml", type=str,
                    default="/home/drl-68/t_s_policy/cts_rma_project/mujoco_menagerie/unitree_go2/go2.xml",
                    help="Path to go2.xml to <include>")
    args = ap.parse_args()

    nrow = int(2 * args.half_y / args.cell_size)
    ncol = int(2 * args.half_x / args.cell_size)
    platform_cells = max(1, int(args.platform_radius / args.cell_size))

    rng = np.random.default_rng(args.seed)

    # Scene XML must live next to go2.xml so its relative meshdir="assets"
    # resolves correctly. The PNG goes into the same assets/ subfolder because
    # MuJoCo applies meshdir to ALL file refs, including hfield.
    go2_dir = os.path.dirname(args.go2_xml)
    out_xml = os.path.join(go2_dir, os.path.basename(os.path.abspath(args.out)))
    png_basename = os.path.splitext(os.path.basename(out_xml))[0] + "_height.png"
    out_png = os.path.join(go2_dir, "assets", png_basename)

    # MuJoCo hfield: PNG value 0..255 maps linearly to [0, z_max] (above z=z_base).
    # We use z_base=0, z_max=noise_max. The PNG should hold each bump height as
    # value/255 = bump_height / noise_max, i.e. value in [noise_min/noise_max, 1.0].
    noise_min_norm = args.noise_min / args.noise_max
    generate_rough_png(out_png, nrow, ncol, rng, platform_cells,
                       noise_min_norm, 1.0)

    xml = SCENE_TEMPLATE.format(
        go2_xml=os.path.basename(args.go2_xml),
        nrow=nrow,
        ncol=ncol,
        half_x=args.half_x,
        half_y=args.half_y,
        z_max=args.noise_max,
        z_base=0.10,
        hfield_png=os.path.basename(out_png),
    )
    with open(out_xml, "w") as f:
        f.write(xml)

    print(f"  scene XML : {out_xml}")
    print(f"  hfield PNG: {out_png}  ({nrow} × {ncol} cells, "
          f"{2*args.half_x:.0f} × {2*args.half_y:.0f} m)")
    print(f"  bumps     : [{args.noise_min*100:.0f}, {args.noise_max*100:.0f}] cm  "
          f"(flat {args.platform_radius:.1f} m platform at origin)")


if __name__ == "__main__":
    main()

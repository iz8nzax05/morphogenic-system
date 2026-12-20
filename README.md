# Morphogenic System

A real-time 3D voxel morphing engine, built in a few passes that kept expanding on each other.
It started as a flat 2D wireframe test and grew into a full GPU-rendered shape morpher.

The first version (`01_Voxel_Base/voxel_morphing_system.py`) drives a 32×32×32 voxel grid with
three sine waves combined at different phase offsets — voxels spawn and despawn based on where
that field crosses a threshold, with a bit of hysteresis so active voxels are more likely to
stick around instead of flickering. It's Numba-JIT'd so the full 32,768-voxel grid runs live,
and you can view it as a 3D wireframe or a 2D cross-section slice. `voxel_morphing_3d.py` is the
same system rendered as solid geometry instead — GPU instanced cubes, per-face culling against
the 6 neighboring voxels so only exposed faces draw, directional lighting, free-fly camera.

The constellation version (`02_Constellation/constellation_system.py`) is the bigger one: 6
primitive shapes (sphere, cube, pyramid, torus, cylinder, octahedron) arranged in a circle, and
the system morphs between them as targets using smoothstep easing so transitions feel organic
instead of linear. The wave field and the shape field blend together with weighted influence,
and grid resolution is adjustable (16–128) to trade quality for performance. There's a compute
shader path for this with a CPU fallback if your GPU doesn't support it.

```bash
pip install -r requirements.txt

cd 01_Voxel_Base && python voxel_morphing_system.py   # 2D wireframe
cd 01_Voxel_Base && python voxel_morphing_3d.py       # 3D solid
cd 02_Constellation && python constellation_system.py # multi-shape morphing
```

Needs Python 3.8+, ModernGL (OpenGL 3.3+), Numba, NumPy, and Pygame CE.

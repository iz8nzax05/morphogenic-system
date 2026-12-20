# Morphogenic System

A real-time 3D voxel morphing engine, built in a few passes that kept expanding on each other.
It started as a flat 2D wireframe test and grew into a full GPU-rendered shape morpher.

The first version drives a 32×32×32 voxel grid with three sine waves combined at different phase
offsets. Voxels spawn and despawn based on where that field crosses a threshold, with a bit of
hysteresis built in so active voxels are more likely to stick around instead of flickering. It's
Numba-JIT'd so the full 32,768-voxel grid runs live, and you can view it as either a 3D wireframe
or a flat 2D cross-section slice. The next version is the same system rendered as solid geometry:
GPU instanced cubes, culling against the 6 neighboring voxels so only exposed faces draw,
directional lighting, and a free-fly camera you steer with WASD and the arrow keys.

The constellation version is the bigger one. 6 primitive shapes, sphere through octahedron, sit
in a circle, and the system morphs between them as targets using smoothstep easing so the
transitions feel organic rather than linear. The wave field and the shape field blend together
with weighted influence, grid resolution is adjustable from 16 to 128 to trade quality against
performance, and there's a compute shader path for it with a CPU fallback for GPUs that don't
support one.

```bash
pip install -r requirements.txt

cd 01_Voxel_Base && python voxel_morphing_system.py   # 2D wireframe
cd 01_Voxel_Base && python voxel_morphing_3d.py       # 3D solid
cd 02_Constellation && python constellation_system.py # multi-shape morphing
```

Needs Python 3.8+, ModernGL (OpenGL 3.3+), Numba, NumPy, and Pygame CE.

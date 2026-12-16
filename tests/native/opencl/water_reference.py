"""Generate the independent ice lattice and initial force reference tensors."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "boundary"))
import water_md_reference as water  # noqa: E402


output = Path(sys.argv[1])
positions, _ = water.ice_ih_block()
positions.astype(np.float32).tofile(output / "ice-positions.f32")
neighbors = water.mutual_list(water.neighbor_list(positions))
force, energy = water.forces(positions, neighbors)
water.pack_force(force, energy).tofile(output / "ice-forces.f32")

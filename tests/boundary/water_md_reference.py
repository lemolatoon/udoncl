"""NumPy reference of the mW water molecular-dynamics example.

The Device kernels of examples/water-md/device.cl are checked against this
module. Units: angstrom, femtosecond, g/mol, kcal/mol, kelvin.

Model: mW water (V. Molinero and E. B. Moore, J. Phys. Chem. B 113, 4008
(2009)), a Stillinger-Weber potential with

    E = sum_{i<j} phi2(r_ij) + sum_i sum_{j<k} phi3(r_ij, r_ik, theta_jik)
    phi2(r) = A eps (B (sigma/r)^4 - 1) exp(sigma / (r - a sigma))
    phi3 = lambda eps (cos theta - cos theta0)^2
           exp(gamma sigma / (r_ij - a sigma)) exp(gamma sigma / (r_ik - a sigma))

restricted to the discrete neighbor sets of the mutual neighbor list: a pair
interacts when each particle is in the other's list. The reference forces are
the exact negative gradient of that energy (checked by finite differences).

Running this file checks the reference itself: the constants agree with
examples/water-md/water_md.h, the forces equal -grad E, and the ice Ih lattice
generator produces the expected density and coordination.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re

import numpy as np

# Particles, list, box and grid (water_md.h).
PARTICLES = 4096
NEIGHBORS = 16
NO_NEIGHBOR = 0xFFFFFFFF
BOX = np.array([108.0, 112.0, 72.0])
GRID = 8
CELLS = GRID**3
FLOOR_RANGE = 8.0
FLOOR_DEPTH = 4.0
FLOOR_DRY_TARGET = 2500
FLOOR_WET_TARGET = 3000

# mW parameters (Molinero and Moore 2009, Table 1).
EPSILON = 6.189
SIGMA = 2.3925
LAMBDA = 23.15
A = 1.8
COS0 = -1.0 / 3.0
SW_A = 7.049556277
SW_B = 0.6022245584
SW_GAMMA = 1.2
CUTOFF = A * SIGMA
# Pairs and legs interact below this r^2 (a sigma - 0.0199 A): beyond it the
# cutoff exponentials are below exp(-120), zero in float32.
INTERACTION_R2 = 18.375
MASS = 18.015

KCAL = 4.184e-4  # kcal/mol in g/mol A^2/fs^2
KB = 0.0019872041  # kcal/mol/K
AVOGADRO = 6.02214076e23

BAND_R2 = np.array([18.5625, 20.75, 22.875, 25.0], dtype=np.float32)
ORDER_R2 = np.float32(10.25)
LIQUID_ORDER = np.float32(0.8)

# Words per particle of the Device buffers.
STATE_WORDS = 8  # x, y, z, 0, vx, vy, vz, 0
FORCE_WORDS = 4  # fx, fy, fz, potential energy of the particle
COUNT_WORDS = 4  # candidates per distance band
ORDER_WORDS = 4  # q, order neighbors n, 0, 0
FRACTION_WORDS = 4  # per cell: liquid per mille, molecules, liquid molecules, 0

HEADER_VALUES = {
    "WATER_PARTICLES": PARTICLES,
    "WATER_NEIGHBORS": NEIGHBORS,
    "WATER_NO_NEIGHBOR": NO_NEIGHBOR,
    "WATER_BOX_X": BOX[0],
    "WATER_BOX_Y": BOX[1],
    "WATER_BOX_Z": BOX[2],
    "WATER_FLOOR_RANGE": FLOOR_RANGE,
    "WATER_FLOOR_DEPTH": FLOOR_DEPTH,
    "WATER_FLOOR_DRY_TARGET": FLOOR_DRY_TARGET,
    "WATER_FLOOR_WET_TARGET": FLOOR_WET_TARGET,
    "WATER_GRID": GRID,
    "WATER_CELLS": CELLS,
    "WATER_EPSILON": EPSILON,
    "WATER_SIGMA": SIGMA,
    "WATER_LAMBDA": LAMBDA,
    "WATER_A": A,
    "WATER_SW_A": SW_A,
    "WATER_SW_B": SW_B,
    "WATER_SW_GAMMA": SW_GAMMA,
    "WATER_MASS": MASS,
    "WATER_INTERACTION_R2": INTERACTION_R2,
    "WATER_KCAL": KCAL,
    "WATER_KB": KB,
    "WATER_BAND0_R2": BAND_R2[0],
    "WATER_BAND1_R2": BAND_R2[1],
    "WATER_BAND2_R2": BAND_R2[2],
    "WATER_BAND3_R2": BAND_R2[3],
    "WATER_ORDER_R2": ORDER_R2,
    "WATER_LIQUID_ORDER": LIQUID_ORDER,
}


def f32(value):
    return np.float32(value)


def cell_scale():
    """8 / box per axis, rounded as the Device constant expression is."""
    return np.array([f32(GRID) / f32(length) for length in BOX], dtype=np.float32)


# ---------------------------------------------------------------- lattice


def ice_ih_cell(nearest):
    """Eight molecules of the orthorhombic ice Ih cell (a, c, sqrt(3) a).

    The hexagonal c axis is the vertical y axis, so the basal planes lie on
    the floor. `nearest` is the O-O distance of the ideal lattice
    (c/a = sqrt(8/3)).
    """
    a = nearest * math.sqrt(8.0 / 3.0)
    c = a * math.sqrt(8.0 / 3.0)
    a1 = np.array([a, 0.0])
    a2 = np.array([-0.5 * a, 0.5 * math.sqrt(3.0) * a])
    basis = [(1 / 3, 2 / 3, 0.0), (2 / 3, 1 / 3, 0.5), (1 / 3, 2 / 3, 3 / 8), (2 / 3, 1 / 3, 7 / 8)]
    width, depth = a, math.sqrt(3.0) * a
    sites = []
    for u, v, w in basis:
        for m in range(-2, 3):
            for n in range(-2, 3):
                planar = (u + m) * a1 + (v + n) * a2
                if -1e-9 <= planar[0] < width - 1e-9 and -1e-9 <= planar[1] < depth - 1e-9:
                    sites.append((planar[0], w * c, planar[1]))
    sites = np.array(sites)
    assert len(sites) == 8, len(sites)
    return sites, np.array([width, c, depth])


def ice_density_nearest(density):
    """Ideal-lattice O-O distance of ice Ih at `density` g/cm^3."""
    volume = MASS / (density * AVOGADRO * 1e-24)  # A^3 per molecule
    # An ideal ice Ih cell holds 8 molecules in a * sqrt(3) a * c = sqrt(8) a^3.
    a = (8.0 * volume / math.sqrt(8.0)) ** (1.0 / 3.0)
    return a / math.sqrt(8.0 / 3.0)


def ice_ih_block(count=PARTICLES, columns=(11, 7), density=0.98, floor=1.0, box=BOX):
    """`count` molecules of an ice Ih block resting on the floor of `box`.

    The block is `columns` orthorhombic cells wide in x and z, centred in
    the box, and filled bilayer by bilayer from the floor; the top bilayer
    may be partial. Returns positions (count, 3) in float64 and the
    dimensions of the whole cells the block occupies.
    """
    nearest = ice_density_nearest(density)
    cell, extent = ice_ih_cell(nearest)
    nx, nz = columns
    layers = -(-count // (8 * nx * nz))
    sites = []
    for iy in range(layers):
        for iz in range(nz):
            for ix in range(nx):
                sites.append(cell + extent * np.array([ix, iy, iz]))
    sites = np.concatenate(sites)
    order = np.lexsort((sites[:, 0], sites[:, 2], np.round(sites[:, 1], 6)))
    sites = sites[order[:count]]
    lower = sites.min(axis=0)
    upper = sites.max(axis=0)
    offset = np.array(
        [0.5 * (box[0] - (upper[0] - lower[0])) - lower[0], floor - lower[1],
         0.5 * (box[2] - (upper[2] - lower[2])) - lower[2]]
    )
    positions = sites + offset
    assert np.all(positions > 0.0) and np.all(positions < box), "block exceeds the box"
    return positions, extent * np.array([nx, count / (8 * nx * nz), nz])


def maxwell_velocities(count, temperature, seed):
    """Maxwell-Boltzmann velocities (A/fs) with zero total momentum."""
    rng = np.random.default_rng(seed)
    velocities = rng.normal(size=(count, 3)) * math.sqrt(KB * temperature * KCAL / MASS)
    velocities -= velocities.mean(axis=0)
    return velocities


def pack_state(positions, velocities):
    state = np.zeros((len(positions), STATE_WORDS), dtype=np.float32)
    state[:, 0:3] = positions
    state[:, 4:7] = velocities
    return state


# ---------------------------------------------------------- neighbor list


def squared_distances(positions32):
    """Float32 r^2 for every pair, rounded as the Device computes it."""
    p = np.asarray(positions32, dtype=np.float32)
    dx = p[:, None, 0] - p[None, :, 0]
    dy = p[:, None, 1] - p[None, :, 1]
    dz = p[:, None, 2] - p[None, :, 2]
    return (dx * dx + dy * dy) + dz * dz


def distance_bands(positions32):
    """Band of every pair: 0..3 inside the list radius, 4 outside or self."""
    r2 = squared_distances(positions32)
    band = np.full(r2.shape, 4, dtype=np.int8)
    for index in reversed(range(4)):
        band[r2 < BAND_R2[index]] = index
    np.fill_diagonal(band, 4)
    return band


def neighbor_counts(positions32):
    """Candidates of each particle per distance band, uncapped: (n, 4) uint32."""
    band = distance_bands(positions32)
    return np.stack([(band == index).sum(axis=1) for index in range(4)], axis=1).astype(np.uint32)


def neighbor_overflow(counts):
    """Candidates beyond the list capacity, summed over particles."""
    total = counts.astype(np.int64).sum(axis=1)
    return int(np.maximum(total - NEIGHBORS, 0).sum())


def neighbor_list(positions32):
    """Up to 16 candidates per particle, nearer bands first, ascending index
    within a band; empty entries hold NO_NEIGHBOR."""
    band = distance_bands(positions32)
    count = len(band)
    result = np.full((count, NEIGHBORS), NO_NEIGHBOR, dtype=np.uint32)
    for i in range(count):
        chosen = []
        for index in range(4):
            chosen.extend(np.nonzero(band[i] == index)[0].tolist())
        chosen = chosen[:NEIGHBORS]
        result[i, : len(chosen)] = chosen
    return result


def mutual_list(neighbors):
    """Keep entry j of particle i only when i is also in j's list."""
    neighbors = np.asarray(neighbors, dtype=np.uint32)
    count = len(neighbors)
    result = np.full_like(neighbors, NO_NEIGHBOR)
    for i in range(count):
        for slot, j in enumerate(neighbors[i]):
            if j < count and i in neighbors[j]:
                result[i, slot] = j
    return result


# ------------------------------------------------------ energy and forces


def _cutoff_exp(r, scale):
    """exp(scale sigma / (r - a sigma)) for r^2 < INTERACTION_R2, else 0, and
    its r derivative."""
    inside = r * r < INTERACTION_R2
    gap = np.where(inside, r - CUTOFF, -1.0)
    value = np.where(inside, np.exp(scale * SIGMA / gap), 0.0)
    return value, value * (-scale * SIGMA / (gap * gap))


def pair_energy(r):
    """phi2 and d phi2 / dr (p = 4, q = 0)."""
    h, dh = _cutoff_exp(r, 1.0)
    s4 = (SIGMA / r) ** 4
    poly = SW_A * EPSILON * (SW_B * s4 - 1.0)
    dpoly = SW_A * EPSILON * SW_B * (-4.0) * s4 / r
    return poly * h, dpoly * h + poly * dh


def triplet_energy(u, w):
    """phi3 of a centre with legs u, w (vectors from the centre), and its
    gradient with respect to u and w."""
    ru = np.linalg.norm(u, axis=-1)
    rw = np.linalg.norm(w, axis=-1)
    hu, dhu = _cutoff_exp(ru, SW_GAMMA)
    hw, dhw = _cutoff_exp(rw, SW_GAMMA)
    inv = 1.0 / (ru * rw)
    cos = np.sum(u * w, axis=-1) * inv
    delta = cos - COS0
    energy = LAMBDA * EPSILON * delta * delta * hu * hw
    dcos_du = w * inv[..., None] - (cos / (ru * ru))[..., None] * u
    dcos_dw = u * inv[..., None] - (cos / (rw * rw))[..., None] * w
    angular = (LAMBDA * EPSILON * 2.0 * delta * hu * hw)[..., None]
    radial_u = (LAMBDA * EPSILON * delta * delta * dhu * hw / ru)[..., None]
    radial_w = (LAMBDA * EPSILON * delta * delta * hu * dhw / rw)[..., None]
    return energy, angular * dcos_du + radial_u * u, angular * dcos_dw + radial_w * w


def forces(positions, mutual):
    """Forces (n, 3) and per-particle energies (n,) in float64.

    The energy of particle i is half of its pair terms plus its centred
    triplets; the total is their sum.
    """
    p = np.asarray(positions, dtype=np.float64)
    mutual = np.asarray(mutual, dtype=np.int64)
    count = len(p)
    valid = mutual < count
    j = np.where(valid, mutual, 0)
    force = np.zeros((count, 3))
    energy = np.zeros(count)

    d = p[:, None, :] - p[j]  # r_i - r_j
    r = np.linalg.norm(d, axis=-1)
    r = np.where(valid, r, 2.0 * CUTOFF)
    phi, dphi = pair_energy(r)
    phi = np.where(valid, phi, 0.0)
    dphi = np.where(valid, dphi, 0.0)
    energy += 0.5 * phi.sum(axis=1)
    force -= np.sum((dphi / r)[..., None] * d, axis=1)

    legs = p[j] - p[:, None, :]  # r_j - r_i
    first, second = np.triu_indices(NEIGHBORS, 1)
    u = legs[:, first]
    w = legs[:, second]
    pair_valid = valid[:, first] & valid[:, second]
    u = np.where(pair_valid[..., None], u, 2.0 * CUTOFF)
    w = np.where(pair_valid[..., None], w, -2.0 * CUTOFF)
    phi3, grad_u, grad_w = triplet_energy(u, w)
    phi3 = np.where(pair_valid, phi3, 0.0)
    grad_u = np.where(pair_valid[..., None], grad_u, 0.0)
    grad_w = np.where(pair_valid[..., None], grad_w, 0.0)
    energy += phi3.sum(axis=1)
    force += np.sum(grad_u + grad_w, axis=1)
    np.add.at(force, j[:, first].ravel(), -grad_u.reshape(-1, 3))
    np.add.at(force, j[:, second].ravel(), -grad_w.reshape(-1, 3))
    return force, energy


def total_energy(positions, mutual):
    return forces(positions, mutual)[1].sum()


def pack_force(force, energy):
    packed = np.zeros((len(force), FORCE_WORDS), dtype=np.float32)
    packed[:, 0:3] = force
    packed[:, 3] = energy
    return packed


# ---------------------------------------------------- integrator and RNG


def pcg(value):
    """PCG-RXS-M-XS 32-bit output hash of uint32 values."""
    v = np.asarray(value, dtype=np.uint64) & 0xFFFFFFFF
    state = (v * 747796405 + 2891336453) & 0xFFFFFFFF
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & 0xFFFFFFFF
    return ((word >> 22) ^ word).astype(np.uint32)


def gaussians(count, step, seed):
    """The three standard normal numbers of each particle at `step`."""
    key = pcg(np.uint64(seed) ^ np.uint64(pcg(step)))
    index = np.arange(count, dtype=np.uint64) * 4
    bits = [pcg((np.uint64(key) + index + lane) & 0xFFFFFFFF) for lane in range(4)]
    uniform = [((b >> 8).astype(np.float64) + 1.0) * 2.0**-24 for b in bits]
    radius0 = np.sqrt(-2.0 * np.log(uniform[0]))
    radius1 = np.sqrt(-2.0 * np.log(uniform[2]))
    angle0 = 2.0 * math.pi * uniform[1]
    angle1 = 2.0 * math.pi * uniform[3]
    return np.stack([radius0 * np.cos(angle0), radius0 * np.sin(angle0), radius1 * np.cos(angle1)], axis=1)


def acceleration(positions, force, gravity, temperature_grid):
    a = np.asarray(force, dtype=np.float64)[:, 0:3] * (KCAL / MASS)
    target = temperature_grid[cells(positions)].astype(np.float64)
    wetting = np.clip((target - FLOOR_DRY_TARGET) / (FLOOR_WET_TARGET - FLOOR_DRY_TARGET), 0.0, 1.0)
    overlap = np.maximum(0.0, 1.0 - positions[:, 1] / FLOOR_RANGE)
    floor = -(2.0 * FLOOR_DEPTH / FLOOR_RANGE) * wetting * overlap
    a[:, 1] += floor * (KCAL / MASS) - gravity
    return a


def drift(state, force, temperature_grid, dt, gravity):
    """Half kick with the current forces, then a full drift with reflecting walls."""
    state = np.asarray(state, dtype=np.float64)
    v = state[:, 4:7] + 0.5 * dt * acceleration(state[:, 0:3], force, gravity, temperature_grid)
    x = state[:, 0:3] + dt * v
    low = x < 0.0
    high = x > BOX
    x = np.where(low, -x, np.where(high, 2.0 * BOX - x, x))
    v = np.where(low | high, -v, v)
    out = np.zeros_like(state)
    out[:, 0:3] = x
    out[:, 4:7] = v
    return out


def cells(positions32):
    """Grid cell of each particle, computed in float32 as the Device does."""
    p = np.asarray(positions32, dtype=np.float32)
    index = np.floor(p * cell_scale()).astype(np.int64)
    index = np.clip(index, 0, GRID - 1)
    return index[:, 0] + GRID * index[:, 1] + GRID * GRID * index[:, 2]


def kick(state, force, temperature_grid, dt, gravity, friction, step, seed):
    """Second half kick, then the Langevin step toward the cell temperature.

    temperature_grid holds 0.1 K units per cell.
    """
    state64 = np.asarray(state, dtype=np.float64)
    v = state64[:, 4:7] + 0.5 * dt * acceleration(state64[:, 0:3], force, gravity, temperature_grid)
    temperature = np.asarray(temperature_grid, dtype=np.float64)[cells(state[:, 0:3])] * 0.1
    c1 = math.exp(-friction * dt)
    sigma = np.sqrt((1.0 - c1 * c1) * KB * temperature * KCAL / MASS)
    v = c1 * v + sigma[:, None] * gaussians(len(state), step, seed)
    out = np.zeros_like(state64)
    out[:, 0:3] = state64[:, 0:3]
    out[:, 4:7] = v
    return out


def kinetic_energy(state):
    v = np.asarray(state, dtype=np.float64)[:, 4:7]
    return 0.5 * MASS * np.sum(v * v) / KCAL


def kinetic_temperature(state):
    return 2.0 * kinetic_energy(state) / (3.0 * len(state) * KB)


# ------------------------------------------------------------ order


def tetrahedral_order(positions32, mutual):
    """Per-particle tetrahedral order q from up to four nearest neighbors.

    Neighbors are the mutual-list entries closer than sqrt(ORDER_R2), ordered
    by float32 r^2 and then index. With n >= 2 of them,
    q = 1 - 9 / (4 P) sum_{pairs} (cos psi + 1/3)^2 over the P = n(n-1)/2
    pairs (the Errington-Debenedetti normalisation for n = 4); otherwise 0.
    Returns q and n.
    """
    p32 = np.asarray(positions32, dtype=np.float32)
    count = len(p32)
    result = np.zeros(count, dtype=np.float64)
    neighbors = np.zeros(count, dtype=np.int64)
    for i in range(count):
        entries = [int(j) for j in mutual[i] if j < count]
        candidates = []
        for j in entries:
            d = p32[j] - p32[i]
            r2 = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]
            if r2 < ORDER_R2:
                candidates.append((r2, j))
        candidates.sort()
        chosen = [j for _, j in candidates[:4]]
        neighbors[i] = len(chosen)
        if len(chosen) < 2:
            continue
        vectors = [np.asarray(p32[j], dtype=np.float64) - np.asarray(p32[i], dtype=np.float64) for j in chosen]
        total = 0.0
        pairs = 0
        for a in range(len(vectors)):
            for b in range(a + 1, len(vectors)):
                cos = vectors[a] @ vectors[b] / (np.linalg.norm(vectors[a]) * np.linalg.norm(vectors[b]))
                total += (cos + 1.0 / 3.0) ** 2
                pairs += 1
        result[i] = 1.0 - 9.0 / (4.0 * pairs) * total
    return result, neighbors


def liquid_fraction(positions32, order32):
    """Per cell: liquid molecules per thousand (rounded; 0 for an empty
    cell), molecules, and liquid molecules (q < LIQUID_ORDER)."""
    cell = cells(positions32)
    liquid = np.asarray(order32, dtype=np.float32) < LIQUID_ORDER
    population = np.bincount(cell, minlength=CELLS).astype(np.uint64)
    melted = np.bincount(cell, weights=liquid, minlength=CELLS).astype(np.uint64)
    fraction = np.where(population > 0, (melted * 1000 + population // 2) // np.maximum(population, 1), 0)
    return fraction.astype(np.uint32), population.astype(np.uint32), melted.astype(np.uint32)


# ---------------------------------------------------------- self-test


def read_header(path):
    """The numeric #define values of water_md.h (literal macros only)."""
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = re.match(r"#define (WATER_\w+) \(?(-?[0-9.]+(?:e-?[0-9]+)?|0x[0-9A-Fa-f]+)u?f?\)?$", line.strip())
        if match:
            text = match.group(2)
            values[match.group(1)] = int(text, 16) if text.startswith("0x") else float(text)
    return values


def check_header(path):
    values = read_header(path)
    for name, expected in HEADER_VALUES.items():
        assert name in values, f"{name} missing from {path}"
        assert np.float32(values[name]) == np.float32(expected), (name, values[name], expected)
    for name in ["WATER_BAND0_R2", "WATER_BAND1_R2", "WATER_BAND2_R2", "WATER_BAND3_R2", "WATER_ORDER_R2",
                 "WATER_INTERACTION_R2"]:
        value = values[name]
        assert float(np.float32(value)) == value, f"{name} must be an exact float"
    assert BAND_R2[0] >= np.float32(CUTOFF) ** 2, "band 0 must cover the interaction cutoff"
    # Beyond the interaction radius both cutoff exponentials underflow float32.
    gap = math.sqrt(INTERACTION_R2) - CUTOFF
    assert SIGMA / gap < -104.0 and SW_GAMMA * SIGMA / gap < -104.0, gap
    print(f"header_constants={len(HEADER_VALUES)}")


def check_lattice():
    positions, extent = ice_ih_block()
    assert positions.shape == (PARTICLES, 3)
    nearest = ice_density_nearest(0.98)
    # Density measured on the generated sites: a region of whole lattice
    # periods inside the block holds exactly its share of molecules.
    _, period = ice_ih_cell(nearest)
    start = positions.min(axis=0) + 0.25 * period
    size = period * np.array([8, 5, 5])
    inside = np.all((positions >= start) & (positions < start + size), axis=1)
    assert np.all(start + size < positions.max(axis=0))
    density = inside.sum() * MASS / (AVOGADRO * np.prod(size) * 1e-24)
    assert inside.sum() == 8 * 8 * 5 * 5, inside.sum()
    assert abs(density - 0.98) < 0.005, density
    lower = positions[:, 1].min()
    # Coordination: every pair closer than 3.2 A is a nearest-neighbor bond.
    r = np.sqrt(squared_distances(positions.astype(np.float32)).astype(np.float64))
    np.fill_diagonal(r, np.inf)
    bonds = r < 3.2
    assert np.allclose(r[bonds], nearest, atol=1e-4), (r[bonds].min(), r[bonds].max(), nearest)
    coordination = bonds.sum(axis=1)
    # Interior molecules: away from the block's free surfaces.
    margin = 1.5 * nearest
    lo = positions.min(axis=0) + margin
    hi = positions.max(axis=0) - margin
    interior = np.all((positions > lo) & (positions < hi), axis=1)
    assert interior.sum() > PARTICLES // 3, interior.sum()
    assert np.all(coordination[interior] == 4), np.bincount(coordination[interior])
    assert np.all(coordination <= 4)
    # The bond angles of the ideal lattice are tetrahedral.
    i = int(np.nonzero(interior)[0][0])
    vectors = positions[bonds[i]] - positions[i]
    unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    cosines = (unit @ unit.T)[np.triu_indices(4, 1)]
    assert np.allclose(cosines, -1.0 / 3.0, atol=1e-6), cosines
    # The second shell (12 at sqrt(8/3) d) lies just beyond the cutoff.
    second = np.sort(r[i])[4:16]
    assert np.allclose(second, nearest * math.sqrt(8.0 / 3.0), atol=1e-4), second
    assert abs(lower - 1.0) < 1e-9
    print(
        f"ice_density={density:.4f} nearest={nearest:.4f} interior={int(interior.sum())} "
        f"coordination=4 block={extent[0]:.1f}x{positions[:, 1].max() - lower:.1f}x{extent[2]:.1f}"
    )
    return positions


def check_gradient(positions):
    """Reference forces equal -dE/dx by central differences for fixed lists."""
    rng = np.random.default_rng(7)
    # A thermally disordered ice fragment exercises every term.
    sample = positions[np.linalg.norm(positions - positions.mean(axis=0), axis=1).argsort()[:200]]
    sample = sample + rng.normal(scale=0.12, size=sample.shape)
    lists = mutual_list(neighbor_list(sample.astype(np.float32)))
    assert (lists < len(sample)).sum(axis=1).max() >= 8
    force, energy = forces(sample, lists)
    triplets = 0
    for i in range(len(sample)):
        valid = lists[i][lists[i] < len(sample)]
        triplets += len(valid) * (len(valid) - 1) // 2
    assert triplets > 0
    h = 1e-5
    worst = 0.0
    scale = np.abs(force).max()
    for particle in rng.choice(len(sample), size=40, replace=False):
        for axis in range(3):
            plus = sample.copy()
            minus = sample.copy()
            plus[particle, axis] += h
            minus[particle, axis] -= h
            numeric = -(total_energy(plus, lists) - total_energy(minus, lists)) / (2.0 * h)
            worst = max(worst, abs(numeric - force[particle, axis]))
    assert worst < 1e-6 * scale, (worst, scale)
    # Newton's third law holds for the discrete sets.
    assert np.abs(force.sum(axis=0)).max() < 1e-9 * scale
    print(f"fd_gradient_max_error={worst:.2e} max_force={scale:.2f} kcal/mol/A coordinates=120")


def check_minimum():
    """The ideal ice lattice near 0.98 g/cm^3 is close to a force-free state."""
    positions, _ = ice_ih_block()
    lists = mutual_list(neighbor_list(positions.astype(np.float32)))
    force, energy = forces(positions, lists)
    margin = 1.5 * ice_density_nearest(0.98) + CUTOFF
    lo = positions.min(axis=0) + margin
    hi = positions.max(axis=0) - margin
    interior = np.all((positions > lo) & (positions < hi), axis=1)
    per_molecule = energy[interior].mean()
    # mW ice Ih has a lattice energy near -2 eps per molecule (four bonds).
    assert -13.5 < per_molecule < -11.5, per_molecule
    assert np.abs(force[interior]).max() < 1e-6, np.abs(force[interior]).max()
    print(f"ice_energy_per_molecule={per_molecule:.3f} kcal/mol")


def scalar_pcg(value):
    """An independent scalar transcription of the PCG hash."""
    state = (value * 747796405 + 2891336453) % 2**32
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) % 2**32
    return (word >> 22) ^ word


def check_rng():
    values = np.array([0, 1, 2, 12345, 2**32 - 1], dtype=np.uint64)
    assert pcg(values).tolist() == [scalar_pcg(int(v)) for v in values]
    normals = gaussians(PARTICLES, 3, 11)
    assert abs(normals.mean()) < 0.03 and abs(normals.var() - 1.0) < 0.05, (normals.mean(), normals.var())
    # Different steps and seeds give independent numbers.
    other = gaussians(PARTICLES, 4, 11)
    assert abs(np.corrcoef(normals.ravel(), other.ravel())[0, 1]) < 0.03
    print(f"gaussian_mean={normals.mean():.4f} gaussian_var={normals.var():.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True)
    args = parser.parse_args()
    check_header(args.header)
    positions = check_lattice()
    check_gradient(positions)
    check_minimum()
    check_rng()


if __name__ == "__main__":
    main()

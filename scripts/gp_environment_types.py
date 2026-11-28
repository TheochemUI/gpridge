#!/usr/bin/env python3
"""Assign fixed GP atom types from Cartesian endpoint environments.

Nearest-neighbor radial features and SOAP describe complementary aspects of
each environment. Their normalized feature blocks receive equal weight in
the combined representation. Types are fixed for an entire search; they
group the inverse-distance kernel's fitted pair length scales.
"""

import argparse
import json
from pathlib import Path

from ase.data import covalent_radii
from ase.neighborlist import neighbor_list
import numpy as np


def _without_empty_axes(frames):
    """Copy frames, dropping periodicity along cell vectors of zero length.

    A .con file stores a gas-phase molecule with a zero box, which the
    reader returns as periodic; a zero lattice vector repeats nothing, and
    treating it as periodic changes the neighbour lists and the types.
    """
    result = []
    for frame in frames:
        lengths = np.linalg.norm(np.asarray(frame.cell), axis=1)
        if np.any(frame.pbc & (lengths == 0)):
            frame = frame.copy()
            frame.pbc = frame.pbc & (lengths > 0)
        result.append(frame)
    return result


def _validate_frames(frames):
    if not frames or len(frames[0]) == 0:
        raise ValueError("at least one nonempty structure is required")
    numbers = frames[0].numbers
    for frame in frames:
        if not np.array_equal(frame.numbers, numbers):
            raise ValueError("all structures must preserve element and atom order")
        if not np.isfinite(frame.positions).all() or not np.isfinite(frame.cell).all():
            raise ValueError("positions and cells must be finite")


def _normalize(values):
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)


def _knn_features(frames, cutoff, neighbors):
    species = sorted(set(frames[0].numbers))
    channels = {int(z): channel for channel, z in enumerate(species)}
    result = np.zeros((len(frames), len(frames[0]), len(species) * neighbors))
    for system, frame in enumerate(frames):
        center, other, distance = neighbor_list("ijd", frame, cutoff)
        if np.any(distance <= 0):
            raise ValueError("overlapping atoms have undefined radial environments")
        buckets = {}
        for i, j, r in zip(center, other, distance):
            bucket = buckets.setdefault((int(i), channels[int(frame.numbers[j])]), [])
            # The cutoff envelope suppresses contributions at the boundary.
            weight = 0.5 * (1.0 + np.cos(np.pi * r / cutoff))
            radius = covalent_radii[frame.numbers[i]] + covalent_radii[frame.numbers[j]]
            bucket.append((float(r), float(radius * weight / r)))
        for (atom, channel), distances in buckets.items():
            for rank, (_, value) in enumerate(sorted(distances)[:neighbors]):
                result[system, atom, channel * neighbors + rank] = value
    return result


def _topology_features(frames):
    """Encode species-coloured rooted bond graphs with seams-core keys.

    Keys describe two bond hops, with repeated periodic images represented
    by one edge between indexed atoms. The vocabulary spans all endpoints;
    it stays fixed when the resulting atom types are used by a search.
    """
    from pydseams import yoda

    keys = []
    for frame in frames:
        center, other = neighbor_list("ij", frame, 1.25 * covalent_radii[frame.numbers])
        neighbors = [set() for _ in frame]
        for i, j in zip(center, other):
            if i != j:
                neighbors[int(i)].add(int(j))
                neighbors[int(j)].add(int(i))
        rows = [[i, *sorted(adjacent)] for i, adjacent in enumerate(neighbors)]
        colours = frame.numbers.tolist()
        keys.append(
            [
                (key.method, key.key)
                for key in (
                    yoda.localTopologyKey(rows, atom, 2, colours)
                    for atom in range(len(frame))
                )
            ]
        )
    vocabulary = {
        key: i for i, key in enumerate(sorted({k for row in keys for k in row}))
    }
    values = np.zeros((len(frames), len(frames[0]), len(vocabulary)))
    for frame, row in enumerate(keys):
        for atom, key in enumerate(row):
            values[frame, atom, vocabulary[key]] = 1.0
    return values


def _bond_graph_features(frames, hops):
    """Encode each atom by its element and bonded neighbourhood, hops bonds deep.

    Colour refinement on the covalent bond graph: an atom's colour starts as
    its atomic number and each round replaces it by the colour together with
    the multiset of its bonded neighbours' colours, so after hops rounds two
    atoms share a colour when their bonded neighbourhoods agree to that depth.
    Bonds use the covalent-radius rule of reactive_atoms, periodic images
    included. Colours are relabelled jointly over every endpoint, so a type
    means the same bonded neighbourhood in each. The rule reads no bond
    length or angle, so atoms a conformation alone distinguishes (the three
    hydrogens of one methyl) share a type.
    """
    graphs = []
    for frame in frames:
        center, other = neighbor_list("ij", frame, 1.25 * covalent_radii[frame.numbers])
        adjacent = [[] for _ in frame]
        for i, j in zip(center, other):
            adjacent[int(i)].append(int(j))
        graphs.append(adjacent)
    colours = [frame.numbers.tolist() for frame in frames]
    for _ in range(hops):
        signatures = [
            [
                (colour[i], tuple(sorted(colour[j] for j in adjacent[i])))
                for i in range(len(colour))
            ]
            for colour, adjacent in zip(colours, graphs)
        ]
        vocabulary = {
            key: i
            for i, key in enumerate(sorted({k for row in signatures for k in row}))
        }
        colours = [[vocabulary[key] for key in row] for row in signatures]
    vocabulary = {
        key: i for i, key in enumerate(sorted({k for row in colours for k in row}))
    }
    values = np.zeros((len(frames), len(frames[0]), len(vocabulary)))
    for frame, row in enumerate(colours):
        for atom, key in enumerate(row):
            values[frame, atom, vocabulary[key]] = 1.0
    return values


def _soap_system(frame):
    from featomic import SystemBase

    class PeriodicSystem(SystemBase):
        """Supply ASE's neighbor list with its per-axis periodic boundaries."""

        def __init__(self):
            super().__init__()
            self._pairs = []
            self._by_atom = [[] for _ in frame]

        def size(self):
            return len(frame)

        def types(self):
            return frame.numbers

        def positions(self):
            return frame.positions

        def cell(self):
            return np.asarray(frame.cell)

        def compute_neighbors(self, cutoff):
            self._pairs = []
            self._by_atom = [[] for _ in frame]
            for i, j, distance, vector, shift in zip(
                *neighbor_list("ijdDS", frame, cutoff)
            ):
                key = (int(i), int(j), *map(int, shift))
                reverse = (int(j), int(i), *map(int, -shift))
                if key >= reverse:
                    continue
                pair = (int(i), int(j), float(distance), vector, shift)
                self._pairs.append(pair)
                self._by_atom[int(i)].append(pair)
                self._by_atom[int(j)].append(pair)

        def pairs(self):
            return self._pairs

        def pairs_containing(self, atom):
            return self._by_atom[atom]

    return PeriodicSystem()


def _soap_features(frames, cutoff):
    from featomic import SoapPowerSpectrum

    calculator = SoapPowerSpectrum(
        cutoff={
            "radius": cutoff,
            "smoothing": {"type": "ShiftedCosine", "width": min(0.5, cutoff)},
        },
        density={"type": "Gaussian", "width": 0.3},
        basis={
            "type": "TensorProduct",
            "max_angular": 4,
            "radial": {"type": "Gto", "max_radial": 5},
        },
    )
    descriptor = calculator.compute(
        [_soap_system(frame) for frame in frames], use_native_system=False
    )
    descriptor = descriptor.keys_to_samples("center_type")
    descriptor = descriptor.keys_to_properties(["neighbor_1_type", "neighbor_2_type"])
    block = descriptor.block()
    result = np.zeros((len(frames), len(frames[0]), block.values.shape[1]))
    for row, (system, atom) in enumerate(
        zip(block.samples["system"], block.samples["atom"])
    ):
        result[int(system), int(atom)] = block.values[row]
    return result


DESCRIPTORS = ("knn", "soap", "knn+soap", "topology", "bonds")
# Descriptors whose features are exact keys: atoms share a type only on a match.
EXACT_DESCRIPTORS = ("topology", "bonds")


def describe_environments(
    frames, descriptor="knn+soap", cutoff=4.0, neighbors=4, hops=1
):
    """Return frame/atom/features arrays, respecting each frame's cell and PBC."""
    frames = _without_empty_axes(frames)
    _validate_frames(frames)
    if not np.isfinite(cutoff) or cutoff <= 0 or neighbors < 1 or hops < 1:
        raise ValueError("cutoff, neighbor count and hops must be positive")
    if descriptor not in DESCRIPTORS:
        raise ValueError("descriptor must be one of " + ", ".join(DESCRIPTORS))
    if descriptor == "topology":
        return _topology_features(frames)
    if descriptor == "bonds":
        return _bond_graph_features(frames, hops)
    blocks = []
    if descriptor in ("knn", "knn+soap"):
        radial = _knn_features(frames, cutoff, neighbors)
        # A constant component preserves absolute radial magnitude under
        # normalization, including environments containing a single neighbor.
        radial = np.concatenate((radial, np.ones((*radial.shape[:-1], 1))), axis=-1)
        blocks.append(_normalize(radial))
    if descriptor in ("soap", "knn+soap"):
        blocks.append(_normalize(_soap_features(frames, cutoff)))
    return np.concatenate(blocks, axis=-1) / np.sqrt(len(blocks))


def reactive_atoms(frames):
    """Compare bonded atom identities, including neighbors across cell boundaries."""
    frames = _without_empty_axes(frames)
    neighborhoods = []
    for frame in (frames[0], frames[-1]):
        radii = 1.25 * covalent_radii[frame.numbers]
        center, other = neighbor_list("ij", frame, radii)
        graph = [set() for _ in frame]
        for i, j in zip(center, other):
            graph[int(i)].add(int(j))
        neighborhoods.append(graph)
    return [i for i, (left, right) in enumerate(zip(*neighborhoods)) if left != right]


def complete_linkage_classes(distances, threshold):
    """Merge closest clusters while every within-cluster distance fits the radius."""
    distances = np.asarray(distances, dtype=float)
    if (
        distances.ndim != 2
        or distances.shape[0] != distances.shape[1]
        or not np.isfinite(distances).all()
        or np.any(distances < 0)
        or not np.allclose(distances, distances.T)
        or not np.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError(
            "a finite symmetric distance matrix and threshold are required"
        )
    clusters = [[i] for i in range(len(distances))]
    while len(clusters) > 1:
        candidates = (
            (float(distances[np.ix_(left, right)].max()), a, b)
            for a, left in enumerate(clusters)
            for b, right in enumerate(clusters)
            if b > a
        )
        distance, a, b = min(candidates)
        if distance > threshold:
            break
        clusters[a] = sorted(clusters[a] + clusters[b])
        del clusters[b]
    labels = np.empty(len(distances), dtype=np.int64)
    for label, members in enumerate(clusters):
        labels[members] = label
    return labels


# Descriptor blocks are unit-normalized, so distances are O(1); this bound
# sits far above the rounding error of a norm and far below any distance
# between chemically distinct environments.
DISTANCE_NOISE = 1e-9


def largest_gap_threshold(distances):
    """Complete-linkage radius from the largest gap in the sorted pairwise distances.

    Within one element and reaction role the atoms whose environments differ
    (a transferring hydrogen against the spectators) stand apart from the
    rest by a distance far larger than the spread among the rest, so the
    sorted pairwise distances fall into a lower population, the within-class
    distances, and an upper one, the between-class distances, separated by a
    gap wider than the lower population's own range. A gap narrower than
    that range is the ordinary spacing of one population and splits nothing.
    A gap below DISTANCE_NOISE is rounding error of the descriptor norm, not
    a separation, so equivalent environments whose distances differ by
    roundoff stay one class. The radius is the largest distance below the
    widest such gap; without one it is the largest distance, one class.
    """
    distances = np.asarray(distances, dtype=float)
    values = np.unique(distances[np.triu_indices(len(distances), k=1)])
    if len(values) < 2:
        return float(values.max()) if len(values) else 0.0
    gaps = np.diff(values)
    lower_range = values[:-1] - values[0]
    separating = gaps > np.maximum(lower_range, DISTANCE_NOISE)
    if not separating.any():
        return float(values[-1])
    cut = int(np.argmax(np.where(separating, gaps, -np.inf)))
    return float(values[cut])


def environment_types(
    frames, descriptor="knn+soap", cutoff=4.0, neighbors=4, threshold=None, hops=1
):
    """Group matching elements and reaction roles using endpoint descriptor distance.

    Without a threshold each element-and-role group splits at the largest gap
    of its pairwise descriptor distances (largest_gap_threshold), the rule
    the paper states; a threshold is a fixed maximum Euclidean distance in
    normalized descriptor space. A type count alone does not establish that
    its associated length scales are identifiable from the observations.
    """
    frames = _without_empty_axes(frames)
    values = describe_environments(frames, descriptor, cutoff, neighbors, hops)
    features = values.transpose(1, 0, 2).reshape(len(frames[0]), -1) / np.sqrt(
        len(frames)
    )
    changed = reactive_atoms(frames)
    changed_set = set(changed)
    numbers = frames[0].numbers
    roles = [(int(z), atom in changed_set) for atom, z in enumerate(numbers)]
    labels = np.empty(len(numbers), dtype=np.int64)
    classes = []
    for role in sorted(set(roles)):
        atoms = np.array([atom for atom, item in enumerate(roles) if item == role])
        x = features[atoms]
        distances = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
        if threshold is None:
            radius = (
                0.0
                if descriptor in EXACT_DESCRIPTORS
                else largest_gap_threshold(distances)
            )
        else:
            radius = threshold
        grouped = complete_linkage_classes(distances, radius)
        for group in sorted(set(grouped)):
            members = atoms[grouped == group]
            label = len(classes)
            labels[members] = label
            sub = distances[np.ix_(grouped == group, grouped == group)]
            classes.append(
                {
                    "type": label,
                    "atomic_number": role[0],
                    "reactive": role[1],
                    "atoms": members.tolist(),
                    "maximum_distance": float(sub.max()),
                }
            )
    pairs = sorted(
        {
            tuple(sorted((int(labels[a]), int(labels[b]))))
            for a in range(len(labels))
            for b in range(a + 1, len(labels))
        }
    )
    # The base type is the element-and-role class an environment type
    # refines, the split of the bond-graph rule alone; a GP ties each
    # environment length scale to its base until the evidence releases it.
    base_index = {role: index for index, role in enumerate(sorted(set(roles)))}
    report = {
        "descriptor": descriptor,
        "cutoff_angstrom": cutoff,
        "neighbors_per_species": neighbors,
        "bond_hops": hops if descriptor == "bonds" else None,
        "threshold": threshold,
        "atomic_numbers": numbers.tolist(),
        "types": labels.tolist(),
        "base_types": [base_index[role] for role in roles],
        "base_roles": [
            {"type": index, "atomic_number": role[0], "reactive": role[1]}
            for role, index in base_index.items()
        ],
        "reactive_atoms": changed,
        "environments": classes,
        "pair_types": [list(pair) for pair in pairs],
        "frames": [
            {"cell": frame.cell.tolist(), "pbc": frame.pbc.tolist()} for frame in frames
        ],
    }
    return labels, report


def write_types_file(path, report):
    """Write one atom per line: index, atomic number, environment type, base type."""
    rows = [
        f"{atom} {z} {label} {base}\n"
        for atom, (z, label, base) in enumerate(
            zip(report["atomic_numbers"], report["types"], report["base_types"])
        )
    ]
    Path(path).write_text(
        "# atom_index atomic_number environment_type base_type\n" + "".join(rows)
    )


def _con_io():
    import sys
    from pathlib import Path

    here = Path(__file__).resolve()
    folder = None
    for parent in here.parents:
        if (parent / "con_io.py").is_file():
            folder = parent
            break
        nested = parent / "scripts" / "con_io.py"
        if nested.is_file():
            folder = nested.parent
            break
    if folder is None:
        raise ImportError("scripts/con_io.py was not found")
    text = str(folder)
    if text not in sys.path:
        sys.path.insert(0, text)
    import con_io

    return con_io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "structures",
        nargs="+",
        type=Path,
        help="endpoint structures with matching atom order",
    )
    parser.add_argument(
        "--descriptor",
        choices=DESCRIPTORS,
        default="knn+soap",
        help="bonds types atoms by element and bonded neighbourhood only; "
        "it keeps the pair length-scale count small on large molecules",
    )
    parser.add_argument("--cutoff", type=float, default=4.0)
    parser.add_argument("--neighbors", type=int, default=4)
    parser.add_argument(
        "--hops",
        type=int,
        default=1,
        help="bond depth of the bonds descriptor (1: element and bonded "
        "neighbour elements)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="fixed complete-linkage radius; the default splits "
        "each element and role at the largest distance gap",
    )
    parser.add_argument(
        "--types-output",
        type=Path,
        help="write index, atomic number, and fixed type per atom",
    )
    args = parser.parse_args()
    frames = [_con_io().read_structure(path) for path in args.structures]
    labels, report = environment_types(
        frames, args.descriptor, args.cutoff, args.neighbors, args.threshold, args.hops
    )
    if args.types_output:
        write_types_file(args.types_output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

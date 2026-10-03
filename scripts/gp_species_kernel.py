"""Species-resolved SOAP energy covariance and Cartesian derivative blocks.

Atomic environments contribute only within the same central element. SOAP
also retains separate neighbor-species channels. Differentiating this single
energy kernel supplies the energy/gradient and gradient/gradient covariances.
"""

import numpy as np

from gp_environment_types import _soap_system, _validate_frames


def soap_with_jacobians(frames, cutoff=4.0):
    """Return normalized SOAP values and their Cartesian position Jacobians."""
    from featomic import SoapPowerSpectrum

    _validate_frames(frames)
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
        [_soap_system(frame) for frame in frames],
        gradients=["positions"],
        use_native_system=False,
    )
    descriptor = descriptor.keys_to_samples("center_type")
    descriptor = descriptor.keys_to_properties(["neighbor_1_type", "neighbor_2_type"])
    block = descriptor.block()
    n_atoms = len(frames[0])
    values = np.zeros((len(frames), n_atoms, block.values.shape[1]))
    jacobian = np.zeros((*values.shape[:-1], 3 * n_atoms, values.shape[-1]))
    for row, (system, atom) in enumerate(
        zip(block.samples["system"], block.samples["atom"])
    ):
        values[int(system), int(atom)] = block.values[row]
    gradient = block.gradient("positions")
    for row, (sample, atom) in enumerate(
        zip(gradient.samples["sample"], gradient.samples["atom"])
    ):
        system = int(block.samples["system"][int(sample)])
        center = int(block.samples["atom"][int(sample)])
        jacobian[system, center, 3 * int(atom) : 3 * int(atom) + 3] += gradient.values[
            row
        ]
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("SOAP environments must have finite nonzero norms")
    values /= norms
    projection = np.einsum("sacf,saf->sac", jacobian, values)
    jacobian -= projection[..., None] * values[:, :, None, :]
    jacobian /= norms[:, :, None, :]
    return values, jacobian


def species_kernel_block(
    values_a, jacobian_a, numbers_a, values_b, jacobian_b, numbers_b, length_scales=None
):
    """Covariance block ordered as energy followed by Cartesian gradients.

    Each element has an independent environment length scale. A dictionary
    maps atomic number to positive length scale; omitted entries use 1.
    """
    scales = {} if length_scales is None else length_scales
    dof_a, dof_b = jacobian_a.shape[1], jacobian_b.shape[1]
    result = np.zeros((1 + dof_a, 1 + dof_b))
    for a, number_a in enumerate(numbers_a):
        length = float(scales.get(int(number_a), 1.0))
        if not np.isfinite(length) or length <= 0:
            raise ValueError("environment length scales must be finite and positive")
        inverse_variance = 1.0 / length**2
        for b, number_b in enumerate(numbers_b):
            if number_a != number_b:
                continue
            difference = values_a[a] - values_b[b]
            kernel = np.exp(-0.5 * inverse_variance * difference.dot(difference))
            left = jacobian_a[a] @ difference
            right = jacobian_b[b] @ difference
            result[0, 0] += kernel
            result[1:, 0] -= kernel * inverse_variance * left
            result[0, 1:] += kernel * inverse_variance * right
            result[1:, 1:] += (
                kernel
                * inverse_variance
                * (
                    jacobian_a[a] @ jacobian_b[b].T
                    - inverse_variance * np.outer(left, right)
                )
            )
    return result


def inverse_distance_features(frames):
    """Pair inverse distances and Cartesian Jacobians with minimum images."""
    _validate_frames(frames)
    n_atoms = len(frames[0])
    pairs = [(a, b) for a in range(n_atoms) for b in range(a + 1, n_atoms)]
    values = np.empty((len(frames), len(pairs)))
    jacobian = np.zeros((len(frames), 3 * n_atoms, len(pairs)))
    for system, frame in enumerate(frames):
        vectors = frame.get_all_distances(mic=True, vector=True)
        for pair, (a, b) in enumerate(pairs):
            vector = vectors[a, b]
            distance = np.linalg.norm(vector)
            if distance <= 0:
                raise ValueError(
                    "inverse-distance features require distinct atomic positions"
                )
            values[system, pair] = 1.0 / distance
            jacobian[system, 3 * a : 3 * a + 3, pair] = vector / distance**3
            jacobian[system, 3 * b : 3 * b + 3, pair] = -vector / distance**3
    return values, jacobian, pairs


def pair_kernel_block(values_a, jacobian_a, values_b, jacobian_b, length_scales):
    """Inverse-distance SE covariance with a scale for each fixed pair feature."""
    scales = np.asarray(length_scales, dtype=float)
    if np.any(scales <= 0) or not np.isfinite(scales).all():
        raise ValueError("pair length scales must be finite and positive")
    difference = np.sqrt(2.0) * (values_a - values_b) / scales
    left_jacobian = np.sqrt(2.0) * jacobian_a / scales
    right_jacobian = np.sqrt(2.0) * jacobian_b / scales
    left = left_jacobian @ difference
    right = right_jacobian @ difference
    kernel = np.exp(-0.5 * difference.dot(difference))
    result = np.empty((1 + jacobian_a.shape[0], 1 + jacobian_b.shape[0]))
    result[0, 0] = kernel
    result[1:, 0] = -kernel * left
    result[0, 1:] = kernel * right
    result[1:, 1:] = kernel * (left_jacobian @ right_jacobian.T - np.outer(left, right))
    return result

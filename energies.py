"""Build the classical and ML systems and evaluate static energies."""
import numpy as np


def relative_energy(energy):
    """Reference a distance scan to its last (largest-distance) point.

    Works with both NumPy arrays and differentiable PyTorch tensors.
    """
    return energy - energy[-1]


def build_systems(model_name):
    import smee
    import smee.converters
    from openff.toolkit import Molecule, ForceField
    from openff.interchange import Interchange
    from openmmml import MLPotential

    water = Molecule.from_smiles("O")
    if [atom.atomic_number for atom in water.atoms] != [8, 1, 1]:
        raise ValueError("OpenFF water atom order must match O, H, H coordinates.")
    water.generate_conformers(n_conformers=1)

    interchange = Interchange.from_smirnoff(
        ForceField("tip3p.offxml"), water.to_topology()
    )
    tensor_ff, [tensor_topology] = smee.converters.convert_interchange(interchange)
    dimer = smee.TensorSystem([tensor_topology], n_copies=[2], is_periodic=True)

    topology = water.to_topology()
    topology.add_molecule(water)
    ml_potential = MLPotential(model_name)
    return tensor_ff, dimer, topology.to_openmm(), ml_potential


def make_box(box_length, conformers):
    import torch

    return box_length * torch.eye(
        3, dtype=conformers.dtype, device=conformers.device
    )


def calculate_tip3p_energies(force_field, dimer, conformers, box_vectors):
    """Return total, vdW and electrostatic energies (kcal/mol)."""
    import torch
    import smee

    with torch.no_grad():
        total = smee.compute_energy(
            dimer, force_field, conformers, box_vectors=box_vectors
        ).reshape(-1)
        components = {
            name: torch.stack([
                smee.compute_energy_potential(
                    dimer, force_field.potentials_by_type[name], coords,
                    box_vectors=box_vectors,
                ).reshape(())
                for coords in conformers
            ])
            for name in ("vdW", "Electrostatics")
        }
    return total, components["vdW"], components["Electrostatics"]


def calculate_mlip_energies(ml_potential, topology, conformers, box_vectors):
    """Evaluate absolute MLIP potential energies, then return a NumPy array.

    OpenMM uses compatible units through its Quantity interface. Retain
    float64 here so referencing is done before conversion to training dtype.
    """
    import openmm
    from openmm import unit

    vectors = unit.Quantity(
        [openmm.Vec3(*v) for v in box_vectors.detach().cpu().tolist()],
        unit.angstrom,
    )
    # Give the topology its periodic cell before constructing the ML system.
    topology.setPeriodicBoxVectors(vectors)
    system = ml_potential.createSystem(topology, periodic=True)
    system.setDefaultPeriodicBoxVectors(*vectors)
    integrator = openmm.VerletIntegrator(1.0 * unit.femtoseconds)
    context = openmm.Context(system, integrator)
    try:
        energies = []
        for coords in conformers:
            context.setPositions(coords.detach().cpu().numpy() * unit.angstrom)
            state = context.getState(getEnergy=True)
            energies.append(state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
        return np.asarray(energies, dtype=np.float64)
    finally:
        del context
        del integrator

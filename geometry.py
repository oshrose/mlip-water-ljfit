"""Water dimer geometries in angstroms."""
import numpy as np


def scan_water_dimer(water1, water2, n_configs=1000, r_min=2.4, r_max=6.0):
    """Translate water 2 along O1–O2 while preserving both orientations.

    Inputs are (3, 3) arrays in O, H, H atom order.
    Returns configurations (N, 6, 3) and O–O distances (N,).
    """
    water1, water2 = np.asarray(water1, float), np.asarray(water2, float)
    if any(w.shape != (3, 3) or not np.isfinite(w).all() for w in (water1, water2)):
        raise ValueError("Expected two finite (3, 3) coordinate arrays.")
    if n_configs < 2 or not 0 < r_min < r_max:
        raise ValueError("Require at least two configurations and 0 < r_min < r_max.")
    displacement = water2[0] - water1[0]
    original_distance = np.linalg.norm(displacement)
    if original_distance == 0:
        raise ValueError("The two oxygen atoms coincide.")
    direction = displacement / original_distance

    distances = np.linspace(r_min, r_max, n_configs)
    configs = np.stack([
        np.vstack((water1, water2 + (r - original_distance) * direction))
        for r in distances
    ])
    return configs, distances


def build_tip3p_conformers(sdf_path, n_configs=1000, r_min=2.4, r_max=6.0):
    """Read two separate explicit-hydrogen water records from the original SDF."""
    from rdkit import Chem

    mols = list(Chem.SDMolSupplier(str(sdf_path), removeHs=False))
    if len(mols) != 2 or any(mol is None for mol in mols):
        raise ValueError("Expected exactly two readable water molecules in the SDF.")
    waters = []
    for mol in mols:
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        if sorted(symbols) != ["H", "H", "O"] or mol.GetNumConformers() != 1:
            raise ValueError("Each SDF record must contain one O, two H and one geometry.")
        if mol.GetNumBonds() != 2 or any(
            {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} != {"O", "H"}
            for b in mol.GetBonds()
        ):
            raise ValueError("Each record must contain two O–H bonds.")
        order = [symbols.index("O")] + [i for i, symbol in enumerate(symbols) if symbol == "H"]
        waters.append(mol.GetConformer().GetPositions()[order])
    return scan_water_dimer(*waters, n_configs=n_configs, r_min=r_min, r_max=r_max)

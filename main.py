"""CLI and scientific workflow for MLIP-guided LJ fitting.

Run from the repository root: python main.py --help
Also supports package imports: python -m mlip_lj_fit.main --help
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

if __package__:
    from .geometry import build_tip3p_conformers
    from .energies import (
        build_systems, make_box, calculate_tip3p_energies,
        calculate_mlip_energies, relative_energy,
    )
    from .fit import fit_lj_parameters
else:
    from geometry import build_tip3p_conformers
    from energies import (
        build_systems, make_box, calculate_tip3p_energies,
        calculate_mlip_energies, relative_energy,
    )
    from fit import fit_lj_parameters

DEFAULT_MODEL = "mace-polar-1-large"

def save_plots(folder, distances, curves, history, box_length, ccsd=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, values in curves.items():
        ax.plot(distances, values, label=label)
    if ccsd is not None:
        ax.plot(*ccsd, "--", label="CCSD(T) (optional benchmark)")
    ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax.set(xlabel="O–O distance (Å)", ylabel="Relative energy (kcal/mol)",
           title=f"Water dimer — {box_length:g} Å periodic box")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "energy_curves.png", dpi=160)
    plt.close(fig)

    epochs, epsilon, sigma, loss = np.asarray(history).T
    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for ax, y, label in zip(axes, (epsilon, sigma, loss),
                            ("Epsilon (kcal/mol)", "Sigma (Å)", "Weighted MSE")):
        ax.plot(epochs, y)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Adam updates")
    fig.tight_layout()
    fig.savefig(folder / "convergence.png", dpi=160)
    plt.close(fig)


def load_ccsd(path, anchor):
    """Only use if data share the same O–O distance, geometry and kcal/mol units."""
    data = np.genfromtxt(path, delimiter=",", names=True, deletechars="")
    r = np.atleast_1d(data["distance"])
    e = np.atleast_1d(data["cbs_CCSD(T)_all"])
    order = np.argsort(r)
    r, e = r[order], e[order]
    if len(r) < 2 or not np.isfinite(r).all() or not np.isfinite(e).all() or np.any(np.diff(r) <= 0):
        raise ValueError("CCSD(T) data require finite, unique distances and finite energies.")
    if not r[0] <= anchor <= r[-1]:
        raise ValueError("CCSD(T) scan must span the common energy reference distance.")
    return r, e - np.interp(anchor, r, e)


def run(
    model=DEFAULT_MODEL,
    box_lengths=(20.0, 30.0, 40.0),
    n_configs=1000,
    epochs=20000,
    lr=0.0001,
    temperature=298.15,
    r_min=2.4,
    r_max=6.0,
    loss="boltzmann",
    sdf="data/output_2.sdf",
    ccsd_csv=None,
    output="results",
):
    """Run one MLIP, independently fitting each requested periodic box.

    Input paths are relative to the current working directory unless absolute.
    Set a different output directory to preserve repeated runs of the same model.
    The selected MLIP must be installed and support the chosen periodic system.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model):
        raise ValueError("Use a supported OpenMM-ML model alias (letters, numbers, _, ., -).")
    box_lengths = [float(box) for box in box_lengths]
    if not box_lengths or len(set(box_lengths)) != len(box_lengths):
        raise ValueError("Provide at least one unique box length.")
    if not np.isfinite([r_min, r_max, lr, *box_lengths]).all():
        raise ValueError("Distances, box lengths and learning rate must be finite.")
    if n_configs < 2 or not 0 < r_min < r_max:
        raise ValueError("Require at least 2 configurations and 0 < r_min < r_max.")
    if epochs < 1 or lr <= 0:
        raise ValueError("Epochs and learning rate must be positive.")
    if any(box <= 2 * r_max for box in box_lengths):
        raise ValueError("Box lengths must exceed twice the maximum O–O scan distance.")
    if loss not in ("mse", "boltzmann"):
        raise ValueError("Loss must be mse or boltzmann.")
    if loss == "boltzmann" and (temperature is None or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Boltzmann temperature must be positive and finite.")
    fit_temperature = temperature if loss == "boltzmann" else None
    sdf = Path(sdf)
    if not sdf.is_file():
        raise FileNotFoundError(f"Add your original two-water SDF at {sdf}")
    if ccsd_csv is not None and not Path(ccsd_csv).is_file():
        raise FileNotFoundError(f"CCSD(T) benchmark not found: {ccsd_csv}")

    # Separate outputs by model to avoid overwriting other MLIP calculations.
    results = Path(output) / model
    if results.exists():
        raise FileExistsError(
            f"Output already exists: {results}. Choose another --output directory "
            "to preserve your earlier results."
        )

    import torch

    coordinates, distances = build_tip3p_conformers(sdf, n_configs, r_min, r_max)
    conformers = torch.as_tensor(coordinates, dtype=torch.float32)
    force_field, dimer, topology, ml_potential = build_systems(model)
    ccsd = load_ccsd(ccsd_csv, distances[-1]) if ccsd_csv is not None else None
    results.mkdir(parents=True, exist_ok=False)
    metadata = dict(model=model, box_lengths_A=box_lengths, n_configs=n_configs,
                    distance_range_A=[r_min, r_max], epochs=epochs,
                    learning_rate=lr, temperature_K=fit_temperature, loss=loss,
                    reference="last distance for each curve and box",
                    sdf=str(sdf.resolve()), ccsd_csv=str(Path(ccsd_csv).resolve()) if ccsd_csv else None)
    (results / "settings.json").write_text(json.dumps(metadata, indent=2))
    summary = []
    for box_length in box_lengths:
        print(f"\nPeriodic box: {box_length:g} Å")
        box_vectors = make_box(box_length, conformers)
        total, lj, electrostatics = calculate_tip3p_energies(
            force_field, dimer, conformers, box_vectors
        )
        mlip_absolute = calculate_mlip_energies(
            ml_potential, topology, conformers, box_vectors
        )
        reference = relative_energy(mlip_absolute)
        fit = fit_lj_parameters(
            force_field, dimer, conformers, reference, box_vectors,
            epochs=epochs, lr=lr, temperature=fit_temperature,
        )
        curves = {
            "TIP3P": relative_energy(total).cpu().numpy(),
            "TIP3P LJ": relative_energy(lj).cpu().numpy(),
            "TIP3P electrostatics": relative_energy(electrostatics).cpu().numpy(),
            model: reference,
            "Fitted TIP3P": fit["energies"],
        }
        folder = results / f"box_{box_length:g}A"
        folder.mkdir(exist_ok=True)
        np.savetxt(folder / "energies.csv", np.column_stack((distances, *curves.values())),
                   delimiter=",", comments="", header="distance_A,tip3p,tip3p_lj,tip3p_electrostatics,mlip,fitted_tip3p")
        np.savetxt(folder / "history.csv", fit["history"], delimiter=",",
                   comments="", header="epoch,epsilon_kcal_mol,sigma_A,weighted_mse")
        save_plots(folder, distances, curves, fit["history"], box_length, ccsd)
        summary.append([box_length, fit["epsilon"], fit["sigma"], fit["loss"], fit["rmse"]])
        # Update after each successful box so long runs retain finished results.
        with (results / "fitted_parameters.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["box_A", "epsilon_kcal_mol", "sigma_A", "weighted_mse", "rmse_kcal_mol"])
            writer.writerows(summary)
    print(f"Results saved in {results}")
    return results


def main(argv=None):
    """Parse arguments and run one or more MLIP models."""
    parser = argparse.ArgumentParser(
        description="Fit TIP3P water LJ parameters against periodic MLIP energy scans.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", "--models", nargs="+", default=[DEFAULT_MODEL],
                        help="One or more installed OpenMM-ML model aliases")
    parser.add_argument("--box-lengths", "--box-length", nargs="+", type=float,
                        default=[20.0, 30.0, 40.0], help="Cubic box lengths in angstrom")
    parser.add_argument("--n-configs", type=int, default=1000, help="Distance scan points")
    parser.add_argument("--r-min", type=float, default=2.4, help="Minimum O–O distance (Å)")
    parser.add_argument("--r-max", type=float, default=6.0, help="Maximum O–O distance (Å)")
    parser.add_argument("--epochs", type=int, default=20000, help="Adam optimisation steps")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--loss", choices=["mse", "boltzmann"], default="boltzmann",
                        help="Energy loss function")
    parser.add_argument("--temperature", type=float, default=298.15,
                        help="Boltzmann weighting temperature (K); ignored for mse")
    parser.add_argument("--sdf", type=Path, default=Path("data/output_2.sdf"),
                        help="SDF with two explicit-hydrogen water records")
    parser.add_argument("--ccsd-csv", type=Path, default=None,
                        help="Optional comparable CCSD(T) benchmark CSV, for plotting only")
    parser.add_argument("--output", type=Path, default=Path("results"),
                        help="Root output directory (separate subdirectory per model)")
    args = vars(parser.parse_args(argv))
    models = args.pop("model")
    if len(set(models)) != len(models):
        parser.error("Model names must be unique.")
    for model in models:
        print(f"\nMLIP: {model}")
        try:
            run(model=model, **args)
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            parser.exit(2, f"Error for {model}: {exc}\n")


if __name__ == "__main__":
    main()

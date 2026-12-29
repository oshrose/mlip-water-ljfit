"""Plot water-dimer energy scans and optimisation histories.

Run on saved results:
    python analysis.py results
    python analysis.py results/mace-polar-1-large/box_30A
    python analysis.py results --ccsd-csv data/data_with_elec_energy.csv

The plotting functions can also be imported in a Jupyter notebook.
Only NumPy and Matplotlib are required; no simulations are performed.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def as_array(values):
    """Accept NumPy arrays, lists, pandas Series or PyTorch tensors."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=float).reshape(-1)


def relative_curve(distances, energies):
    """Reference an energy scan at its largest O–O distance."""
    r, e = as_array(distances), as_array(energies)
    if len(r) != len(e) or len(r) < 2:
        raise ValueError("Distances and energies must have matching lengths >= 2.")
    if not np.isfinite(r).all() or not np.isfinite(e).all():
        raise ValueError("Distances and energies must be finite.")
    order = np.argsort(r)
    r, e = r[order], e[order]
    if np.any(np.diff(r) <= 0):
        raise ValueError("Each scan must contain unique distances.")
    return r, e - e[-1]


def load_ccsd(path):
    """Load the benchmark columns used in the original notebook."""
    data = np.genfromtxt(path, delimiter=",", names=True, deletechars="")
    r = as_array(data["distance"])
    e = as_array(data["cbs_CCSD(T)_all"])
    order = np.argsort(r)
    r, e = r[order], e[order]
    if len(r) < 2 or not np.isfinite(r).all() or not np.isfinite(e).all():
        raise ValueError("Invalid CCSD(T) benchmark.")
    if np.any(np.diff(r) <= 0):
        raise ValueError("CCSD(T) distances must be unique.")
    return r, e


def finish_energy_plot(ax, title):
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set(xlabel="O–O distance (Å)", ylabel="Relative energy (kcal/mol)",
           title=title)
    ax.legend()
    ax.grid(alpha=0.2)
    ax.figure.tight_layout()
    return ax.figure


def plot_energy_components(distances, tip3p, lj, electrostatic, title="TIP3P energy components"):
    """Original TIP3P total curve and its LJ and electrostatic terms."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, energy in (
        ("TIP3P total", tip3p),
        ("TIP3P LJ", lj),
        ("TIP3P electrostatics", electrostatic),
    ):
        ax.plot(*relative_curve(distances, energy), label=label)
    return finish_energy_plot(ax, title)


def plot_energy_comparison(distances, tip3p, mlip, fitted=None, ccsd=None,
                           model_name="MLIP", title="Water dimer energy comparison"):
    """Compare energy curves using a common finite-distance zero.

    'fitted' must be the TOTAL fitted force-field energy, not the electrostatic
    or LJ contribution alone. 'ccsd' is an optional (distance, energy) tuple
    with compatible geometry, distance definitions and kcal/mol units.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, energy in (
        ("Original TIP3P", tip3p),
        (model_name, mlip),
        ("Fitted TIP3P", fitted),
    ):
        if energy is not None:
            ax.plot(*relative_curve(distances, energy), label=label)
    if ccsd is not None:
        r, e = map(as_array, ccsd)
        if len(r) < 2 or len(r) != len(e) or not np.isfinite(r).all() or not np.isfinite(e).all():
            raise ValueError("Invalid CCSD(T) benchmark.")
        order = np.argsort(r)
        r, e = r[order], e[order]
        anchor = float(as_array(distances).max())
        if np.any(np.diff(r) <= 0) or not r[0] <= anchor <= r[-1]:
            raise ValueError("CCSD(T) must span the common reference distance with unique points.")
        ax.plot(r, e - np.interp(anchor, r, e), "--", label="CCSD(T)")
    return finish_energy_plot(ax, title)


def plot_convergence(epochs, epsilon, sigma, loss, title="Optimisation history"):
    """Combine the notebook's three parameter/loss plots into one figure."""
    epochs, epsilon, sigma, loss = map(as_array, (epochs, epsilon, sigma, loss))
    if not len(epochs) or any(len(x) != len(epochs) for x in (epsilon, sigma, loss)):
        raise ValueError("History arrays must have matching nonzero lengths.")
    if not all(np.isfinite(x).all() for x in (epochs, epsilon, sigma, loss)):
        raise ValueError("History arrays must be finite.")
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for ax, data, color, label in zip(
        axes, (epsilon, sigma, loss), ("blue", "red", "green"),
        ("Epsilon (kcal/mol)", "Sigma (Å)", "Loss"),
    ):
        ax.plot(epochs, data, color=color)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    # A log axis is meaningful only for strictly positive loss.
    if np.all(loss > 0):
        axes[-1].set_yscale("log")
    axes[-1].set_xlabel("Epoch")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def analyse_box(folder, ccsd=None):
    """Plot outputs from main.py, without recomputing energies."""
    folder = Path(folder)
    curves = np.genfromtxt(folder / "energies.csv", delimiter=",", names=True)
    model = folder.parent.name
    metadata = folder.parent / "settings.json"
    if metadata.exists():
        model = json.loads(metadata.read_text()).get("model", model)
    title = f"{model} — {folder.name}"
    r = curves["distance_A"]
    figures = {
        "energy_components.png": plot_energy_components(
            r, curves["tip3p"], curves["tip3p_lj"], curves["tip3p_electrostatics"],
            title=f"TIP3P energy components — {folder.name}",
        ),
        "energy_comparison.png": plot_energy_comparison(
            r, curves["tip3p"], curves["mlip"], curves["fitted_tip3p"],
            ccsd=ccsd, model_name=model, title=title,
        ),
    }
    history_path = folder / "history.csv"
    if history_path.exists():
        history = np.genfromtxt(history_path, delimiter=",", names=True)
        figures["parameter_convergence.png"] = plot_convergence(
            history["epoch"], history["epsilon_kcal_mol"], history["sigma_A"],
            history["weighted_mse"], title=title,
        )
    # Separate analysis folder; the original data and plots are unchanged.
    output = folder / "analysis"
    output.mkdir(exist_ok=True)
    for filename, fig in figures.items():
        fig.savefig(output / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="?", type=Path, default=Path("results"),
                        help="Results root, model folder, or individual box folder.")
    parser.add_argument("--ccsd-csv", type=Path,
                        help="Optional compatible CCSD(T) reference CSV.")
    args = parser.parse_args(argv)
    if not args.results.is_dir():
        parser.error(f"Results directory not found: {args.results}")
    folders = ([args.results] if (args.results / "energies.csv").is_file()
               else sorted({p.parent for p in args.results.rglob("energies.csv")}))
    if not folders:
        parser.error(f"No energies.csv files found in {args.results}")
    benchmark = load_ccsd(args.ccsd_csv) if args.ccsd_csv else None
    plt.switch_backend("Agg")
    for folder in folders:
        print(f"Saved analysis plots: {analyse_box(folder, benchmark)}")


if __name__ == "__main__":
    main()

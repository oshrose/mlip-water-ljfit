# mlip-water-ljfit
A Python workflow for optimising Lennard-Jones (LJ) parameters of the TIP3P water model against machine learning interatomic potential (MLIP) reference energies generated for water dimer configurations.

## Project structure

| File | Description |
|---|---|
| `main.py` | Main workflow and command-line interface |
| `geometry.py` | Generation of water-dimer configurations |
| `energies.py` | TIP3P and MLIP energy calculations |
| `fit.py` | Optimisation of LJ parameters (ε and σ) |
| `analysis.py` | Energy comparison and convergence plots |
| `pixi.toml` | Environment and dependencies |

## 1. Installation
Clone the repository, navigate to the project directory and install the dependencies using Pixi:

```bash
pixi install
pixi shell
```

Place the water-dimer SDF file in `data/output_2.sdf`.

## 2. Running the optimisation
For a small test calculation:

```bash
python main.py --model mace-polar-1-large --box-lengths 20 30 40 --n-configs 25 --epochs 2000 --lr 0.001 --output results_test
```

### Command-line arguments

| Argument | Description |
|---|---|
| `--model` | MLIP model name |
| `--box-lengths` | Periodic box sizes (Å) |
| `--n-configs` | Number of dimer configurations |
| `--r-min` | Minimum O–O distance (Å) |
| `--r-max` | Maximum O–O distance (Å) |
| `--epochs` | Number of optimisation steps |
| `--lr` | Learning rate |
| `--loss` | `mse` or `boltzmann` |
| `--temperature` | Boltzmann weighting temperature (K) |
| `--output` | Output directory |

To display all available options:

```bash
python main.py --help
```

## 3. Analysis and visualisation
Generate plots from previously saved results without repeating the optimisation:

```bash
python analysis.py results_test
```

To include CCSD(T) benchmark energies:

```bash
python analysis.py results_test --ccsd-csv data/data_with_elec_energy.csv
```

## 4. Outputs
The workflow generates:
- Optimised LJ parameters (ε and σ) for each box size.
- MLIP, original TIP3P and fitted force field energy curves.
- Electrostatic and van der Waals energy contributions for TIP3P.
- Parameter and loss convergence histories.
- CSV files and figures for further analysis.

## Notes
Energy curves are referenced to the largest O–O separation. The workflow fits a fixed water-dimer orientation under periodic boundary conditions and does not perform molecular dynamics simulations.

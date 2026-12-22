import argparse

from .main import run


def main():
    parser = argparse.ArgumentParser(
        description="MLIP-guided Lennard-Jones fitting"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="mace-polar-1-large",
        help="Machine learning interatomic potential"
    )

    parser.add_argument(
        "--box-lengths",
        type=float,
        nargs="+",
        default=[20.0, 30.0, 40.0]
    )

    parser.add_argument("--n-configs", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--r-min", type=float, default=2.4)
    parser.add_argument("--r-max", type=float, default=6.0)

    parser.add_argument(
        "--loss",
        choices=["mse", "boltzmann"],
        default="boltzmann"
    )

    args = parser.parse_args()

    run(
        model=args.model,
        box_lengths=args.box_lengths,
        n_configs=args.n_configs,
        epochs=args.epochs,
        lr=args.lr,
        temperature=args.temperature,
        r_min=args.r_min,
        r_max=args.r_max,
        loss=args.loss
    )

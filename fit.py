"""Fit only water oxygen LJ epsilon and sigma using Descent and Adam."""
import copy
if __package__:
    from .energies import relative_energy
else:
    from energies import relative_energy

# Boltzmann constant in kcal mol^-1 K^-1 (molar energy convention).
KB = 0.00198720425864


def energy_weights(reference, temperature=None):
    """Uniform weights, or Boltzmann weights based on reference energies."""
    import torch

    if temperature is None:
        return torch.ones_like(reference)
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    return torch.exp(-(reference - reference.min()) / (KB * temperature))


def weighted_MSE_loss(reference, predicted, weights):
    """Weighted MSE in (kcal/mol)^2, per dimer (not per atom)."""
    return (weights * (reference - predicted).square()).sum() / weights.sum()


def oxygen_parameter_indices(force_field):
    """Locate active LJ row by epsilon, not by hardcoded parameter order.

    Standard TIP3P has one nonzero-epsilon site type (oxygen). Fail rather
    than silently fitting another model if the assumption is violated.
    """
    vdw = force_field.potentials_by_type["vdW"]
    eps_col = vdw.parameter_cols.index("epsilon")
    sig_col = vdw.parameter_cols.index("sigma")
    rows = (vdw.parameters[:, eps_col] > 0).nonzero().flatten().tolist()
    if len(rows) != 1:
        raise ValueError("Expected exactly one nonzero-epsilon TIP3P LJ site type.")
    return rows[0], eps_col, sig_col


def fit_lj_parameters(force_field, dimer, conformers, ref_energy, box_vectors,
                      epochs=20000, lr=0.0001, temperature=None):
    import torch
    import smee
    import descent.train

    if epochs < 1 or lr <= 0:
        raise ValueError("Epochs and learning rate must be positive.")
    force_field = copy.deepcopy(force_field)
    row, eps_col, sig_col = oxygen_parameter_indices(force_field)
    vdw = force_field.potentials_by_type["vdW"]
    excluded = [key for i, key in enumerate(vdw.parameter_keys) if i != row]
    trainable = descent.train.Trainable(
        force_field=force_field,
        parameters={"vdW": descent.train.ParameterConfig(
            cols=["epsilon", "sigma"], exclude=excluded
        )},
        attributes={},
    )
    values = trainable.to_values().detach().clone().requires_grad_(True)
    if values.numel() != 2:
        raise ValueError("Expected exactly two trainable LJ parameters.")
    reference = torch.as_tensor(
        ref_energy, dtype=conformers.dtype, device=conformers.device
    ).detach().reshape(-1)
    if reference.numel() != len(conformers) or not torch.isfinite(reference).all():
        raise ValueError("Reference energies must be finite and match configurations.")
    reference = relative_energy(reference)
    weights = energy_weights(reference, temperature)
    optimizer = torch.optim.Adam([values], lr=lr)

    def evaluate():
        updated_ff = trainable.to_force_field(values)
        energies = smee.compute_energy(
            dimer, updated_ff, conformers, box_vectors=box_vectors
        ).reshape(-1)
        energies = relative_energy(energies)
        params = updated_ff.potentials_by_type["vdW"].parameters
        return energies, params[row, eps_col], params[row, sig_col]

    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        predicted, epsilon, sigma = evaluate()
        if epsilon.item() <= 0 or sigma.item() <= 0:
            raise ValueError("Non-positive LJ parameter; reduce learning rate.")
        loss = weighted_MSE_loss(reference, predicted, weights)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss; check geometry and energy settings.")
        history.append((epoch, epsilon.item(), sigma.item(), loss.item()))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            values.copy_(trainable.clamp(values))
        if epoch % 100 == 0:
            print(f"Epoch {epoch:5d}: loss={loss.item():.6g}, "
                  f"epsilon={epsilon.item():.6f}, sigma={sigma.item():.6f}")

    with torch.no_grad():
        predicted, epsilon, sigma = evaluate()
        final_loss = weighted_MSE_loss(reference, predicted, weights).item()
        if not torch.isfinite(predicted).all() or not torch.isfinite(epsilon) or not torch.isfinite(sigma) or epsilon.item() <= 0 or sigma.item() <= 0:
            raise ValueError("Invalid final fit; check optimisation settings.")
        history.append((epochs, epsilon.item(), sigma.item(), final_loss))
        final_ff = trainable.to_force_field(values.detach().clone())

    return {
        "epsilon": epsilon.item(),
        "sigma": sigma.item(),
        "loss": final_loss,
        "rmse": (reference - predicted).square().mean().sqrt().item(),
        "energies": predicted.detach().cpu().numpy(),
        "history": history,
        "force_field": final_ff,
    }

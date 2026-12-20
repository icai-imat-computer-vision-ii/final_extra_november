"""Student template for the proposal-distribution attack."""

from collections.abc import Callable

import torch
from torch import Tensor

# ---------------------------
from src.adv.boundary_attack import (
    BoundaryAttackResult,
    Predictor,
    _distance,
    _is_adversarial,
    _predict_labels,
    _validate_initial_labels,
    _within_bounds,
)
# ---------------------------

ProposalDistribution = Callable[[Tensor, torch.Generator], Tensor]


class ProposalDistributionAttack:
    """Apply accept/reject search using a caller-supplied perturbation sampler.

    The sampler returns ``eta`` (a perturbation), not the proposed candidate.
    """

    def __init__(
        self,
        predictor: Predictor,
        proposal_distribution: ProposalDistribution,
        *,
        bounds: tuple[float, float] = (0.0, 255.0),
        device: torch.device | str | None = None,
        max_iterations: int = 1000,
        max_queries: int = 10000,
        distance_tolerance: float = 1e-3,
        require_improvement: bool = True,
        random_seed: int | None = None,
    ) -> None:
        """Configure the predictor, proposal sampler, and search limits."""
        self.predictor = predictor
        self.proposal_distribution = proposal_distribution
        self.lower_bound, self.upper_bound = bounds
        self.device = torch.device(device) if device is not None else None
        self.max_iterations = max_iterations
        self.max_queries = max_queries
        self.distance_tolerance = distance_tolerance
        self.require_improvement = require_improvement
        self.random_seed = random_seed

    def attack(
        self,
        original: Tensor,
        initial_adversarial: Tensor,
        target_label: int | None = None,
    ) -> BoundaryAttackResult:
        """Search using a proposal sampler from an adversarial starting input.

        TODO:
        1. Move the supplied inputs to the selected device and classify them.
           Import and use ``_validate_initial_labels`` from ``.boundary_attack``
           to check the initial adversarial criterion.
        2. Create and seed a ``torch.Generator`` on the attack device.
        3. For each iteration, get a perturbation from the callback, add it to
           the current candidate, and reject candidates outside ``bounds``.
        4. Query the classifier and accept candidates that satisfy the requested
           adversarial criterion. By default, also require a strict L2 decrease;
           when ``require_improvement`` is false, use adversarial-only acceptance.
        5. Stop at the iteration, query, or distance limit and return the shared
           result type with accurate query and iteration counts.

        Args:
            original: Unperturbed input.
            initial_adversarial: Starting input satisfying the selected criterion.
            target_label: Required adversarial class, or None for any class
                other than the original prediction.

        Returns:
            The final adversarial input, labels, query and iteration counts,
            and L2 distance as a ``BoundaryAttackResult``.
        """
        # ---------------------------
        device = self.device if self.device is not None else original.device
        source = original.detach().to(device).clone()
        current = initial_adversarial.detach().to(device).clone()

        if self.max_queries < 2:
            raise ValueError("At least two queries are required")
        if source.shape != current.shape:
            raise ValueError("Inputs must have the same shape")
        if not _within_bounds(source, self.lower_bound, self.upper_bound):
            raise ValueError("Original input is outside the bounds")
        if not _within_bounds(current, self.lower_bound, self.upper_bound):
            raise ValueError("Initial adversarial input is outside the bounds")

        labels = _predict_labels(self.predictor, torch.stack((source, current)))
        original_label = int(labels[0].item())
        current_label = int(labels[1].item())
        _validate_initial_labels(original_label, current_label, target_label)
        queries = 2

        generator = torch.Generator(device=device)
        if self.random_seed is None:
            generator.seed()
        else:
            generator.manual_seed(self.random_seed)

        distance = _distance(source, current)
        iterations = 0

        while (
            iterations < self.max_iterations
            and queries < self.max_queries
            and distance > self.distance_tolerance
        ):
            iterations += 1
            eta = self.proposal_distribution(current, generator)
            candidate = current + eta

            if not _within_bounds(candidate, self.lower_bound, self.upper_bound):
                continue

            label = int(_predict_labels(self.predictor, candidate.unsqueeze(0))[0].item())
            queries += 1
            if not _is_adversarial(label, original_label, target_label):
                continue

            candidate_distance = _distance(source, candidate)
            if self.require_improvement and candidate_distance >= distance:
                continue

            current = candidate
            current_label = label
            distance = candidate_distance

        return BoundaryAttackResult(
            adversarial=current,
            original_label=original_label,
            adversarial_label=current_label,
            queries=queries,
            iterations=iterations,
            l2_distance=distance,
        )
        # ---------------------------

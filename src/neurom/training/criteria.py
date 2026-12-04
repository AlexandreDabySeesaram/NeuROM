"""Stopping criteria for PGD training.

Two protocols, because the two decisions see different data: a phase criterion
watches the per-iteration losses of one phase, a stage criterion watches the
completed stages. They are injected into the trainer rather than overridden
as methods, so the stopping rule and the training strategy stay independent.

Each returns a short reason string to stop, or None to continue, so the history
can say *why* a stage or a run ended.
"""

from abc import ABC, abstractmethod

import torch


class PhaseCriterion(ABC):
    """Decides when one phase of a stage has finished."""

    def start(self, stage_index):
        """A phase using this criterion is about to run; no-op by default.

        The trainer calls it before every phase, so a criterion can depend on
        the stage (e.g. a looser tolerance for the first modes). The final
        phases get the number of stages run so far.

        Args:
            stage_index (int): Index of the stage the phase belongs to.
        """

    def observe(self, model, params):
        """An optimizer step has just run; no-op by default.

        The trainer calls it after every step, before :meth:`stop_reason`, so
        a criterion can watch more than the loss: the gradient, a monom, any
        quantity of the model. The ``.grad`` of ``params`` are those of the
        last closure call of the step: the gradient at the start of the step
        for Adam, at the last point of the line search for LBFGS.

        Args:
            model (torch.nn.Module): The model being trained.
            params (list[torch.Tensor]): The parameters of the optimizer. Read
                gradients here, not on ``model``: a parameter left out of the
                optimizer is never zeroed and accumulates its gradient.
        """

    @abstractmethod
    def stop_reason(self, losses):
        """Return a short reason to stop, or None to continue.

        Args:
            losses (list[float]): Every loss recorded so far in this phase.
        """


class StageCriterion(ABC):
    """Decides whether to start one more stage."""

    @abstractmethod
    def stop_reason(self, stages):
        """Return a short reason to stop, or None to continue.

        Args:
            stages (list[StageRecord]): Completed stages, in order.
        """


def _relative_decrease(previous, current):
    """``2 (L_{k-1} - L_k) / |L_{k-1} + L_k|``, the loss decrease of eq. (16) in
    Daby-Seesaram et al. (2026), Part II. Positive when the loss went down."""
    return (previous - current) / max(abs(0.5 * (previous + current)), 1e-30)


class Stagnation(PhaseCriterion):
    """Stop when the loss stagnates, the mode-addition rule of Algorithm 1 in
    Daby-Seesaram et al. (2026), Part II.

    With ``d_k`` the relative decrease ``2 (L_{k-1} - L_k) / |L_{k-1} + L_k|``,
    an iteration stagnates when ``|d_k| < tol``. Stops with:

    * ``"stagnated"`` after more than ``patience`` stagnating iterations in a
      row;
    * ``"no_improvement"`` after more than ``no_improvement`` iterations in a
      row without a new minimum of the loss (an extra trigger, not in the
      paper);
    * ``"max_iter"`` after ``max_iter`` iterations.

    With ``patience=0`` and ``no_improvement=None``, a phase stops at the first
    stagnating iteration: a plain relative-change test.

    The paper leaves ``tol`` and ``patience`` free, and reports the result
    insensitive to the patience between 5 and 100.

    ``tol`` may depend on the stage ``m`` (the mode the stage adds), e.g. to
    converge the first modes more coarsely::

        Stagnation(tol=lambda m: 1e-3 if m < 3 else 1e-4)

    The function is evaluated by :meth:`start`; before any call, the threshold
    is ``tol(0)``.

    Args:
        tol (float or Callable[[int], float]): Stagnation threshold ``eta_c``
            on ``|d_k|``, or a function of the stage index returning it.
        patience (int): Stagnating iterations tolerated in a row.
        no_improvement (int or None): Iterations without a new minimum
            tolerated in a row; None disables this trigger.
        max_iter (int): Hard cap, so a phase always terminates.
    """

    def __init__(self, tol=1e-4, patience=5, no_improvement=90, max_iter=1000):
        self.tol = tol
        self.stage_tol = tol(0) if callable(tol) else tol
        self.patience = patience
        self.no_improvement = no_improvement
        self.max_iter = max_iter

    def start(self, stage_index):
        """Evaluate the threshold of this stage when ``tol`` is a function.

        Args:
            stage_index (int): Index of the stage about to run.
        """
        self.stage_tol = self.tol(stage_index) if callable(self.tol) else self.tol

    def stop_reason(self, losses):
        if len(losses) >= self.max_iter:
            return "max_iter"
        # Count the trailing stagnating iterations, no further than needed.
        count = 0
        for k in range(len(losses) - 1, 0, -1):
            if abs(_relative_decrease(losses[k - 1], losses[k])) >= self.stage_tol:
                break
            count += 1
            if count > self.patience:
                return "stagnated"
        if self.no_improvement is not None:
            window = self.no_improvement + 1
            if len(losses) > window and min(losses[-window:]) >= min(losses[:-window]):
                return "no_improvement"
        return None


class GradientNorm(PhaseCriterion):
    """Stop when the gradient norm, relative to its value at the start of the
    phase, stays below ``tol``.

    With ``g_k`` the gradient of the loss with respect to the optimizer's
    parameters after step ``k`` (Euclidean norm over all of them, read from
    their ``.grad`` by :meth:`observe`), an iteration is converged when
    ``||g_k|| <= tol ||g_0||``, ``g_0`` the gradient of the first step of the
    phase. Stops with:

    * ``"grad_norm"`` after more than ``patience`` converged iterations in a
      row;
    * ``"max_iter"`` after ``max_iter`` iterations.

    A relative test (Nocedal & Wright, ch. 3) does not depend on the scale of
    the loss; ``g_0`` is the gradient where *this* phase starts, so for a final
    LBFGS after Adam, ``tol`` measures what the phase gained, not the distance
    to the initial guess of the run. With LBFGS, build the optimizer with
    ``max_iter=1`` so that one step is one LBFGS iteration, and set
    ``max_eval`` (e.g. 25): its default, ``max_iter * 5 // 4 = 1``, leaves a
    single evaluation to the line search, which then stalls.

    Args:
        tol (float): Threshold on ``||g_k|| / ||g_0||``.
        patience (int): Converged iterations tolerated in a row.
        max_iter (int): Hard cap, so a phase always terminates.
    """

    def __init__(self, tol=1e-4, patience=5, max_iter=1000):
        self.tol = tol
        self.patience = patience
        self.max_iter = max_iter
        self.norms = []

    def start(self, stage_index):
        """Forget the norms of the previous phase.

        Args:
            stage_index (int): Index of the stage about to run.
        """
        self.norms = []

    def observe(self, model, params):
        grads = [p.grad.reshape(-1) for p in params if p.grad is not None]
        self.norms.append(float(torch.cat(grads).norm()) if grads else 0.0)

    def stop_reason(self, losses):
        if len(losses) >= self.max_iter:
            return "max_iter"
        if not self.norms:
            return None
        threshold = self.tol * max(self.norms[0], 1e-30)
        count = 0
        for norm in reversed(self.norms):
            if norm > threshold:
                break
            count += 1
            if count > self.patience:
                return "grad_norm"
        return None


class Watch(PhaseCriterion):
    """Stop a phase on a quantity computed from the model, not from the loss.

    Use it when the stopping rule depends on the state of the decomposition,
    e.g. a monom norm or the gauge ratio ||Lambda_i|| / ||lambda_i||, which
    the loss does not show. After every step, ``quantity(model)`` is recorded;
    the phase stops with ``reason`` once ``stop_if(value)`` has held for more
    than ``patience`` steps in a row, or with ``"max_iter"`` after
    ``max_iter`` steps.

    Example, stop when the x monom of the last mode outgrows its mu monom::

        def ratio(model):
            x, mu = model.decomposition.monoms[-1][:2]
            return float(x.full_values().norm() / mu.full_values().norm())

        Watch(ratio, stop_if=lambda r: r > 1e3, reason="gauge")

    Args:
        quantity (Callable): ``model -> float``, evaluated after every step
            under ``torch.no_grad()``, so it cannot backpropagate.
        stop_if (Callable): ``float -> bool``, True when the phase should stop.
        patience (int): Steps where ``stop_if`` holds tolerated in a row.
        max_iter (int): Hard cap, so a phase always terminates.
        reason (str): Stop reason recorded in the history.

    Attributes:
        values (list[float]): The quantities of the current phase, reset by
            ``start``.

    Raises:
        ValueError: If ``reason`` is empty: the trainer reads an empty reason
            as "continue".
    """

    def __init__(self, quantity, stop_if, patience=0, max_iter=1000, reason="watch"):
        if not reason:
            raise ValueError("reason must be a non-empty string")
        self.quantity = quantity
        self.stop_if = stop_if
        self.patience = patience
        self.max_iter = max_iter
        self.reason = reason
        self.values = []

    def start(self, stage_index):
        """Forget the values of the previous phase.

        Args:
            stage_index (int): Index of the stage about to run.
        """
        self.values = []

    def observe(self, model, params):
        with torch.no_grad():
            self.values.append(float(self.quantity(model)))

    def stop_reason(self, losses):
        if len(losses) >= self.max_iter:
            return "max_iter"
        count = 0
        for value in reversed(self.values):
            if not self.stop_if(value):
                break
            count += 1
            if count > self.patience:
                return self.reason
        return None


class FixedIterations(PhaseCriterion):
    """Run exactly ``n_iter`` iterations per phase.

    Reproducible, blind to convergence: reproduces a hand-written loop of
    ``n_iter`` optimizer steps.

    Args:
        n_iter (int): Iterations to run.
    """

    def __init__(self, n_iter):
        self.n_iter = n_iter

    def stop_reason(self, losses):
        return "n_iter" if len(losses) >= self.n_iter else None


class MinIterations(PhaseCriterion):
    """Never stop a phase before ``n_min`` iterations, then defer to ``criterion``.

    Guards a convergence test such as :class:`Stagnation` against a transient
    plateau early in a phase: the phase stops only once it has run at least
    ``n_min`` iterations *and* ``criterion`` asks to stop, with the reason of
    ``criterion``. The hard cap stays the ``max_iter`` of ``criterion``, e.g.::

        MinIterations(Stagnation(tol=1e-4, patience=10, max_iter=5000), n_min=500)

    Args:
        criterion (PhaseCriterion): Criterion consulted from ``n_min``
            iterations on.
        n_min (int): Iterations run before ``criterion`` is consulted.
    """

    def __init__(self, criterion, n_min):
        self.criterion = criterion
        self.n_min = n_min

    @property
    def max_iter(self):
        """The ``max_iter`` of the wrapped criterion, None if it has none."""
        return getattr(self.criterion, "max_iter", None)

    def start(self, stage_index):
        """Forward the stage index to the wrapped criterion.

        Args:
            stage_index (int): Index of the stage about to run.
        """
        self.criterion.start(stage_index)

    def observe(self, model, params):
        """Forward the model and the parameters to the wrapped criterion."""
        self.criterion.observe(model, params)

    def stop_reason(self, losses):
        if len(losses) < self.n_min:
            return None
        return self.criterion.stop_reason(losses)


class RelativeGain(StageCriterion):
    """Stop enriching when a stage barely improved on the previous one.

    Stops with ``"converged"`` when
    ``(E_{k-1} - E_k) / max(|E_k|, |E_{k-1}|, floor) < tol``, with ``E_k`` the
    energy of stage ``k``. Never stops before two stages have run. It sets no
    stage budget: combine it with :class:`MaxStages` through :class:`AnyOf`.

    Args:
        tol (float): Relative-gain threshold below which enrichment stops.
        floor (float): Lower bound on the relative denominator, so energies
            close to zero do not blow up the relative gain.
    """

    def __init__(self, tol=1e-4, floor=1.0):
        self.tol = tol
        self.floor = floor

    def stop_reason(self, stages):
        if len(stages) < 2:
            return None
        previous = stages[-2].energy
        current = stages[-1].energy
        denom = max(abs(current), abs(previous), self.floor)
        if (previous - current) / denom < self.tol:
            return "converged"
        return None


class Usefulness(StageCriterion):
    """Stop enriching when the last mode did not help, the stopping rule of
    Algorithm 1 in Daby-Seesaram et al. (2026), Part II.

    A stage is *useful* when its loss went down for ``min_useful`` iterations
    in a row, each a relative decrease ``d_k >= tol`` (see
    :class:`Stagnation`). A stagnating iteration (``|d_k| < tol``) restarts the
    count; an increase neither counts nor restarts it. Stops with
    ``"useless_mode"`` when the last stage was not useful. The first stage is
    never judged, so at least two stages run.

    The paper writes the test as ``L > 0``, read here as a decrease of the
    loss.

    Args:
        tol (float): Stagnation threshold, the ``tol`` of :class:`Stagnation`.
        min_useful (int): Decreasing iterations in a row that make a stage
            useful.
    """

    def __init__(self, tol=1e-4, min_useful=15):
        self.tol = tol
        self.min_useful = min_useful

    def stop_reason(self, stages):
        if len(stages) < 2:
            return None
        run = 0
        losses = stages[-1].losses
        for previous, current in zip(losses, losses[1:]):
            decrease = _relative_decrease(previous, current)
            if abs(decrease) < self.tol:
                run = 0
            elif decrease > 0:
                run += 1
                if run >= self.min_useful:
                    return None
        return "useless_mode"


class MaxStages(StageCriterion):
    """Stop after ``n_stages`` stages.

    Args:
        n_stages (int): Stage budget.
    """

    def __init__(self, n_stages):
        self.n_stages = n_stages

    def stop_reason(self, stages):
        return "n_stages" if len(stages) >= self.n_stages else None


class AnyOf(StageCriterion):
    """Stop as soon as any of the given criteria asks to stop.

    The criteria are queried in order; the reason of the first one that stops
    is returned, so the history still says which rule ended the run.

    Args:
        *criteria (StageCriterion): Criteria to combine, e.g.
            ``AnyOf(RelativeGain(1e-4), MaxStages(10))``.
    """

    def __init__(self, *criteria):
        self.criteria = criteria

    def stop_reason(self, stages):
        for criterion in self.criteria:
            reason = criterion.stop_reason(stages)
            if reason:
                return reason
        return None

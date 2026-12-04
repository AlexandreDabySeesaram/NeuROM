import torch
import pytest

from neurom.training import (
    AnyOf,
    FixedIterations,
    GradientNorm,
    MaxStages,
    MinIterations,
    RelativeGain,
    StageRecord,
    Stagnation,
    TrainingHistory,
    Usefulness,
    Watch,
)


# --- Stagnation ---------------------------------------------------------


def test_stagnation_without_patience_stops_at_the_first_flat_iteration():
    criterion = Stagnation(tol=1e-3, patience=0, no_improvement=None)
    assert criterion.stop_reason([1.0]) is None
    assert criterion.stop_reason([1.0, 1.01]) is None
    assert criterion.stop_reason([1.0, 1.0005]) == "stagnated"


def test_stagnation_zero_loss_does_not_divide_by_zero():
    assert Stagnation(tol=1e-6, patience=0).stop_reason([0.0, 0.0]) == "stagnated"


def test_stagnation_needs_more_than_patience_flat_iterations():
    criterion = Stagnation(tol=1e-4, patience=2, no_improvement=None)
    assert criterion.stop_reason([5.0, 4.0, 4.0, 4.0]) is None  # 2 flat in a row
    assert criterion.stop_reason([5.0, 4.0, 4.0, 4.0, 4.0]) == "stagnated"  # 3


def test_stagnation_count_restarts_after_a_move():
    criterion = Stagnation(tol=1e-4, patience=2, no_improvement=None)
    assert criterion.stop_reason([4.0, 4.0, 4.0, 3.0, 3.0]) is None


def test_stagnation_uses_the_relative_decrease_of_the_paper():
    # d = 2 (L_{k-1} - L_k) / |L_{k-1} + L_k| = 2 * 0.5 / 1.5 = 2/3 from 1 to 0.5.
    # Other formulas fall on the other side of tol = 0.6: 0.5 / |L_{k-1}| = 0.5,
    # without the factor 2: 1/3.
    losses = [1.0, 0.5]
    assert (
        Stagnation(tol=0.7, patience=0, no_improvement=None).stop_reason(losses)
        == "stagnated"
    )
    assert (
        Stagnation(tol=0.6, patience=0, no_improvement=None).stop_reason(losses) is None
    )


def test_stagnation_without_a_new_minimum():
    criterion = Stagnation(
        tol=0.0, patience=0, no_improvement=3
    )  # stagnation never fires
    assert criterion.stop_reason([1.0, 3.0, 2.0, 3.0]) is None  # too short to tell
    assert criterion.stop_reason([1.0, 3.0, 2.0, 3.0, 2.0]) == "no_improvement"
    assert criterion.stop_reason([1.0, 3.0, 2.0, 3.0, 0.5]) is None
    # Equal to the old minimum is not a new minimum.
    assert criterion.stop_reason([1.0, 3.0, 2.0, 3.0, 1.0]) == "no_improvement"


def test_stagnation_max_iter_wins():
    # Flat losses: stagnation would fire too, max_iter is checked first.
    criterion = Stagnation(tol=1e-4, patience=0, no_improvement=None, max_iter=3)
    assert criterion.stop_reason([1.0, 1.0, 1.0]) == "max_iter"


def test_stagnation_tol_per_stage():
    criterion = Stagnation(
        tol=lambda m: 1e-2 if m == 0 else 1e-4, patience=0, no_improvement=None
    )
    losses = [1.0, 0.999]  # |d| ~ 1e-3
    criterion.start(0)
    assert criterion.stop_reason(losses) == "stagnated"
    criterion.start(1)
    assert criterion.stop_reason(losses) is None


def test_stagnation_tol_function_before_start_is_tol_of_stage_zero():
    criterion = Stagnation(
        tol=lambda m: 1e-2 * 10.0**-m, patience=0, no_improvement=None
    )
    assert criterion.stage_tol == pytest.approx(1e-2, rel=1e-12)
    assert criterion.stop_reason([1.0, 0.999]) == "stagnated"


def test_stagnation_constant_tol_ignores_the_stage():
    criterion = Stagnation(tol=1e-3, patience=0, no_improvement=None)
    criterion.start(7)
    assert criterion.stage_tol == pytest.approx(1e-3, rel=1e-12)


# --- FixedIterations ----------------------------------------------------


def test_fixed_iterations():
    criterion = FixedIterations(3)
    assert criterion.stop_reason([1.0, 1.0]) is None
    assert criterion.stop_reason([1.0, 1.0, 1.0]) == "n_iter"


def test_min_iterations_ignores_stagnation_before_n_min():
    criterion = MinIterations(
        Stagnation(tol=1e-4, patience=0, no_improvement=None), n_min=4
    )
    assert criterion.stop_reason([1.0, 1.0, 1.0]) is None
    assert criterion.stop_reason([1.0, 1.0, 1.0, 1.0]) == "stagnated"


def test_min_iterations_needs_the_wrapped_criterion_to_stop():
    criterion = MinIterations(
        Stagnation(tol=1e-4, patience=0, no_improvement=None), n_min=2
    )
    assert criterion.stop_reason([4.0, 3.0, 2.0]) is None


def test_min_iterations_keeps_the_cap_and_the_stage_of_the_wrapped_criterion():
    inner = Stagnation(
        tol=lambda m: 1e-1 if m == 0 else 1e-6,
        patience=0,
        no_improvement=None,
        max_iter=7,
    )
    criterion = MinIterations(inner, n_min=2)
    assert criterion.max_iter == 7
    criterion.start(1)
    assert inner.stage_tol == pytest.approx(1e-6, rel=1e-12)
    assert criterion.stop_reason([1.0] * 7) == "max_iter"


def _observed(criterion, norms):
    """Feed `norms` to `criterion` as gradients of a one-parameter model; return
    the losses."""
    criterion.start(0)
    model = torch.nn.Linear(1, 1, bias=False)
    for n in norms:
        model.weight.grad = torch.tensor([[float(n)]])
        criterion.observe(model, [model.weight])
    return [0.0] * len(norms)


def test_gradient_norm_is_relative_to_the_first_step():
    criterion = GradientNorm(tol=1e-2, patience=0)
    assert criterion.stop_reason(_observed(criterion, [100.0, 2.0])) is None
    assert criterion.stop_reason(_observed(criterion, [100.0, 0.5])) == "grad_norm"
    # Relative to g_0, not to the largest norm: 50 > 0.6 * 1 (but < 0.6 * 100).
    criterion = GradientNorm(tol=0.6, patience=0)
    assert criterion.stop_reason(_observed(criterion, [1.0, 100.0, 50.0])) is None
    assert criterion.stop_reason(_observed(criterion, [1.0, 100.0, 0.5])) == "grad_norm"


def test_gradient_norm_needs_more_than_patience_converged_steps():
    criterion = GradientNorm(tol=1e-2, patience=1)
    assert criterion.stop_reason(_observed(criterion, [100.0, 0.5])) is None
    assert criterion.stop_reason(_observed(criterion, [100.0, 0.5, 0.5])) == "grad_norm"
    assert criterion.stop_reason(_observed(criterion, [100.0, 0.5, 5.0, 0.5])) is None


def test_gradient_norm_restarts_at_every_phase_and_caps():
    criterion = GradientNorm(tol=1e-2, patience=0, max_iter=3)
    _observed(criterion, [100.0, 0.5])
    assert criterion.stop_reason(_observed(criterion, [1.0])) is None  # new g_0
    assert criterion.stop_reason(_observed(criterion, [1.0, 1.0, 1.0])) == "max_iter"


def test_gradient_norm_through_min_iterations():
    inner = GradientNorm(tol=1e-2, patience=0)
    criterion = MinIterations(inner, n_min=3)
    losses = _observed(criterion, [100.0, 0.5])
    assert inner.norms == [100.0, 0.5]
    assert criterion.stop_reason(losses) is None


class _Value:
    """A stand-in model: Watch only passes it to `quantity`."""

    def __init__(self, value):
        self.value = value


def _watched(criterion, values):
    """Feed `values` to `criterion` as quantities of the model; return the losses."""
    criterion.start(0)
    for v in values:
        criterion.observe(_Value(v), [])
    return [0.0] * len(values)


def _watch(**kwargs):
    return Watch(lambda m: m.value, stop_if=lambda v: v > 10.0, **kwargs)


def test_watch_stops_with_its_reason_after_patience():
    criterion = _watch(patience=1, reason="gauge")
    assert criterion.stop_reason(_watched(criterion, [1.0, 20.0])) is None
    assert criterion.stop_reason(_watched(criterion, [1.0, 20.0, 30.0])) == "gauge"
    assert criterion.values == [1.0, 20.0, 30.0]


def test_watch_count_restarts_when_the_condition_fails():
    criterion = _watch(patience=1)
    assert criterion.stop_reason(_watched(criterion, [20.0, 1.0, 20.0])) is None


def test_watch_restarts_at_every_phase_and_caps():
    criterion = _watch(max_iter=3)
    _watched(criterion, [20.0])
    assert criterion.stop_reason(_watched(criterion, [1.0])) is None
    assert criterion.values == [1.0]
    assert criterion.stop_reason(_watched(criterion, [1.0, 1.0, 1.0])) == "max_iter"


def test_watch_evaluates_the_quantity_without_gradient_tracking():
    def quantity(model):
        assert not torch.is_grad_enabled()
        return model.value

    criterion = Watch(quantity, stop_if=lambda v: v > 10.0)
    assert criterion.stop_reason(_watched(criterion, [20.0])) == "watch"


def test_watch_rejects_an_empty_reason():
    with pytest.raises(ValueError, match="non-empty"):
        _watch(reason="")


def test_watch_through_min_iterations():
    criterion = MinIterations(_watch(reason="gauge"), n_min=3)
    assert criterion.stop_reason(_watched(criterion, [20.0, 20.0])) is None
    assert criterion.stop_reason(_watched(criterion, [20.0, 20.0, 20.0])) == "gauge"


# --- Usefulness ---------------------------------------------------------


def _records(*losses):
    return [
        StageRecord(stage=k, losses=list(values)) for k, values in enumerate(losses)
    ]


def test_usefulness_never_judges_the_first_stage():
    assert Usefulness(tol=1e-4, min_useful=3).stop_reason(_records([1.0, 1.0])) is None


def test_usefulness_keeps_a_mode_that_lowered_the_loss_long_enough():
    stages = _records([1.0], [1.0, 0.9, 0.81, 0.729])  # 3 decreases in a row
    assert Usefulness(tol=1e-4, min_useful=3).stop_reason(stages) is None


def test_usefulness_count_restarts_on_stagnation():
    stages = _records([1.0], [1.0, 0.9, 0.81, 0.81, 0.7])  # 2, flat, 1
    assert Usefulness(tol=1e-4, min_useful=3).stop_reason(stages) == "useless_mode"


def test_usefulness_ignores_an_increase():
    # Does not restart the count: +, up, +, + is 3 decreases in a row.
    stages = _records([1.0], [1.0, 0.9, 1.0, 0.9, 0.8])
    assert Usefulness(tol=1e-4, min_useful=3).stop_reason(stages) is None
    # Does not count: +, up, + is only 2 decreases.
    stages = _records([1.0], [1.0, 0.9, 1.0, 0.9])
    assert Usefulness(tol=1e-4, min_useful=3).stop_reason(stages) == "useless_mode"


# --- MaxStages ----------------------------------------------------------


def test_max_stages():
    criterion = MaxStages(2)
    assert criterion.stop_reason([StageRecord(0)]) is None
    assert criterion.stop_reason([StageRecord(0), StageRecord(1)]) == "n_stages"


# --- RelativeGain -------------------------------------------------------


def _stages(*energies):
    return [StageRecord(k, final_energy=e) for k, e in enumerate(energies)]


def test_relative_gain_needs_two_stages():
    assert RelativeGain(tol=1.0).stop_reason(_stages(-1.0)) is None


def test_relative_gain_converged_below_tol():
    # gain 0.01 / max(|E|) = 0.01 / 100.01, just below 1e-4
    assert RelativeGain(tol=1e-4).stop_reason(_stages(-100.0, -100.01)) == "converged"


def test_relative_gain_continues_above_tol():
    assert RelativeGain(tol=1e-4).stop_reason(_stages(-100.0, -101.0)) is None


def test_relative_gain_stops_when_energy_rises():
    assert RelativeGain(tol=1e-4).stop_reason(_stages(-100.0, -99.0)) == "converged"


def test_relative_gain_floor_bounds_the_denominator():
    # energies near zero: the gain 1e-3 is measured against floor = 1
    assert (
        RelativeGain(tol=1e-2, floor=1.0).stop_reason(_stages(0.0, -1e-3))
        == "converged"
    )
    assert RelativeGain(tol=1e-4, floor=1.0).stop_reason(_stages(0.0, -1e-3)) is None


# --- AnyOf --------------------------------------------------------------


def test_any_of_continues_when_none_stops():
    criterion = AnyOf(RelativeGain(tol=1e-4), MaxStages(5))
    assert criterion.stop_reason(_stages(-1.0, -2.0)) is None


def test_any_of_returns_the_first_stop_reason():
    criterion = AnyOf(RelativeGain(tol=1e-4), MaxStages(2))
    assert criterion.stop_reason(_stages(-1.0, -2.0)) == "n_stages"
    assert criterion.stop_reason(_stages(-1.0, -1.0)) == "converged"


def test_any_of_usefulness_and_max_stages_in_both_orders():
    def usefulness():
        return Usefulness(tol=1e-4, min_useful=3)

    useful = _records([1.0], [1.0, 0.9, 0.81, 0.729])  # 3 decreases in a row
    useless = _records([1.0], [1.0, 1.0])
    # Only one stops: its reason, whatever the order.
    for order in [(usefulness(), MaxStages(2)), (MaxStages(2), usefulness())]:
        assert AnyOf(*order).stop_reason(useful) == "n_stages"
    for order in [(usefulness(), MaxStages(5)), (MaxStages(5), usefulness())]:
        assert AnyOf(*order).stop_reason(useless) == "useless_mode"
        assert AnyOf(*order).stop_reason(useful) is None
    # Both stop: the first one in the order gives the reason.
    assert AnyOf(usefulness(), MaxStages(2)).stop_reason(useless) == "useless_mode"
    assert AnyOf(MaxStages(2), usefulness()).stop_reason(useless) == "n_stages"


def test_any_of_nested():
    criterion = AnyOf(AnyOf(RelativeGain(tol=1e-4), MaxStages(5)), MaxStages(2))
    assert criterion.stop_reason(_stages(-1.0, -1.0)) == "converged"
    assert criterion.stop_reason(_stages(-1.0, -2.0)) == "n_stages"
    assert criterion.stop_reason(_stages(-1.0)) is None


def test_any_of_nothing_never_stops():
    assert AnyOf().stop_reason(_stages(-1.0, -1.0)) is None


# --- history ------------------------------------------------------------


def test_stage_record_energy_prefers_final_energy():
    assert StageRecord(0, losses=[3.0, 2.0], final_energy=1.0).energy == pytest.approx(
        1.0, rel=1e-12
    )
    assert StageRecord(0, losses=[3.0, 2.0]).energy == pytest.approx(2.0, rel=1e-12)
    assert StageRecord(0).n_iter == 0


def test_training_history_concatenates_losses():
    history = TrainingHistory()
    history.append(StageRecord(0, losses=[3.0, 2.0]))
    history.append(StageRecord(1, losses=[1.0]))
    assert history.losses == [3.0, 2.0, 1.0]

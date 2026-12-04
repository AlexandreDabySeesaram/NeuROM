import math

import pytest
import torch

from neurom.training import (
    AnyOf,
    FixedIterations,
    GradientNorm,
    GreedyTrainer,
    MaxStages,
    MinIterations,
    Phase,
    PhaseCriterion,
    Stagnation,
    Usefulness,
    Watch,
)

torch.set_default_dtype(torch.float32)

# The toy model `make_model` (rank-2 L2 projection) is in conftest.py.


def _adam(criterion, lr=0.1):
    return Phase(lambda p: torch.optim.Adam(p, lr=lr), criterion, "adam")


def _lbfgs(criterion):
    return Phase(
        lambda p: torch.optim.LBFGS(p, line_search_fn="strong_wolfe"),
        criterion,
        "lbfgs",
    )


def _values(cppgd, m):
    return [f.values_reduced.detach().clone() for f in cppgd.monoms[m]]


# --- greedy enrichment --------------------------------------------------


def test_one_mode_per_stage(make_model):
    model = make_model()
    trainer = GreedyTrainer(
        model,
        phases=[_adam(FixedIterations(5))],
        stage_criterion=MaxStages(3),
    )
    history = trainer.run()
    assert model.decomposition.n_modes == 3
    assert [s.stage for s in history.stages] == [0, 1, 2]
    assert [s.n_iter for s in history.stages] == [5, 5, 5]
    assert history.stop_reason == "n_stages"
    assert len(history.losses) == 15


def test_earlier_modes_do_not_move(make_model):
    model = make_model()
    trainer = GreedyTrainer(
        model,
        phases=[_adam(FixedIterations(20))],
        stage_criterion=MaxStages(1),
    )
    trainer.run()
    mode0 = _values(model.decomposition, 0)

    trainer.stage_criterion = MaxStages(2)
    trainer.run()  # resumes with stage 1
    assert len(trainer.history.stages) == 2
    for before, after in zip(mode0, _values(model.decomposition, 0)):
        assert torch.equal(before, after)


def test_energy_decreases_and_reaches_rank_two_minimum(make_model):
    model = make_model()
    trainer = GreedyTrainer(
        model,
        phases=[
            _lbfgs(Stagnation(tol=1e-7, patience=0, no_improvement=None, max_iter=50))
        ],
        stage_criterion=MaxStages(2),
    )
    history = trainer.run()
    e0, e1 = (s.energy for s in history.stages)
    assert e1 < e0
    # Discrete L2 projection of a P1-representable target: exact up to round-off.
    assert e1 == pytest.approx(-4.0 / 3.0, rel=1e-5)


def test_matches_hand_written_greedy_loop(make_model):
    """The trainer reproduces the loop of examples/1d_bar_deflection_pgd."""
    n_iter, lr = 10, 0.1

    # Hand-written loop
    model = make_model()
    cppgd = model.decomposition
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def closure():
        optimizer.zero_grad()
        loss = model.loss(model())
        loss.backward()
        return loss

    expected = []
    for m in range(3):
        if m > 0:
            cppgd.freeze_mode(m - 1)
            cppgd.add_mode()
            cppgd.register_into(model.field_layout)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(n_iter):
            expected.append(optimizer.step(closure).item())

    # Trainer
    trainer = GreedyTrainer(
        make_model(),
        phases=[_adam(FixedIterations(n_iter), lr=lr)],
        stage_criterion=MaxStages(3),
    )
    assert trainer.run().losses == pytest.approx(expected, rel=1e-6)


def _sgd_diverging(criterion):
    return Phase(lambda p: torch.optim.SGD(p, lr=1e30), criterion, "sgd")


def test_diverged_stage_stops_the_run(make_model):
    model = make_model()
    trainer = GreedyTrainer(
        model,
        phases=[_sgd_diverging(FixedIterations(50))],
        stage_criterion=MaxStages(3),
        final_phases=[_adam(FixedIterations(5))],
    )
    history = trainer.run()
    assert history.stop_reason == "diverged"
    assert history.stages[-1].stop_reason == "diverged"
    assert len(history.stages) == 1
    # The stage ends at the first non-finite loss, not after the 50 iterations.
    assert history.stages[-1].n_iter < 50
    assert not math.isfinite(history.stages[-1].losses[-1])
    # The final phases are skipped.
    assert history.final is None


def test_diverged_phase_skips_the_next_phases(make_model):
    history = GreedyTrainer(
        make_model(),
        phases=[_sgd_diverging(FixedIterations(50)), _adam(FixedIterations(5))],
    ).run()
    assert set(history.stages[0].phases) == {"sgd"}


def test_diverged_final_phases_mark_the_run_diverged(make_model):
    history = GreedyTrainer(
        make_model(),
        phases=[_adam(FixedIterations(5))],
        stage_criterion=MaxStages(2),
        final_phases=[_sgd_diverging(FixedIterations(50))],
    ).run()
    assert [s.stop_reason for s in history.stages] == ["n_iter", "n_iter"]
    assert history.final.stop_reason == "diverged"
    assert history.stop_reason == "diverged"


def test_nothing_trainable_raises(make_model):
    model = make_model()
    trainer = GreedyTrainer(model)
    model.decomposition.freeze_all()
    with pytest.raises(RuntimeError, match="No trainable parameters"):
        trainer.make_optimizer(lambda p: torch.optim.Adam(p))


# --- phases -------------------------------------------------------------


def test_phases_run_in_order_with_their_own_criterion(make_model):
    trainer = GreedyTrainer(
        make_model(),
        phases=[
            _adam(FixedIterations(7)),
            # tol = 0: never stagnates, stops on its cap.
            _lbfgs(Stagnation(tol=0.0, patience=0, no_improvement=None, max_iter=3)),
        ],
        stage_criterion=MaxStages(2),
    )
    history = trainer.run()
    for record in history.stages:
        assert record.phases == ["adam"] * 7 + ["lbfgs"] * 3
        assert record.n_iter == 10
        assert record.stop_reason == "max_iter"  # the reason of the last phase


def test_phase_already_met_is_skipped(make_model):
    trainer = GreedyTrainer(
        make_model(),
        phases=[_adam(FixedIterations(0)), _lbfgs(FixedIterations(2))],
    )
    assert trainer.run().stages[0].phases == ["lbfgs", "lbfgs"]


def test_lbfgs_after_adam_lowers_the_energy(make_model):
    adam_only = GreedyTrainer(make_model(), phases=[_adam(FixedIterations(20))])
    adam_then_lbfgs = GreedyTrainer(
        make_model(),
        phases=[_adam(FixedIterations(20)), _lbfgs(FixedIterations(5))],
    )
    e_adam = adam_only.run().stages[0].energy
    record = adam_then_lbfgs.run().stages[0]
    # Same Adam phase on the same seed: identical losses up to the switch.
    assert record.losses[:20] == pytest.approx(
        adam_only.history.stages[0].losses, rel=1e-6
    )
    assert record.energy < e_adam


class _StageRecorder(PhaseCriterion):
    """Runs one iteration per phase and keeps every stage index it is told."""

    def __init__(self):
        self.stages = []

    def start(self, stage_index):
        self.stages.append(stage_index)

    def stop_reason(self, losses):
        return "n_iter" if losses else None


def test_criterion_is_told_the_stage_of_every_phase(make_model):
    phase_criterion, final_criterion = _StageRecorder(), _StageRecorder()
    GreedyTrainer(
        make_model(),
        phases=[_adam(phase_criterion), _adam(phase_criterion)],
        stage_criterion=MaxStages(3),
        final_phases=[_adam(final_criterion)],
    ).run()
    assert phase_criterion.stages == [0, 0, 1, 1, 2, 2]
    assert final_criterion.stages == [3]  # final phases: number of stages run


# --- final phases -------------------------------------------------------


def test_final_phases_run_once_after_the_enrichment(make_model):
    model = make_model()
    history = GreedyTrainer(
        model,
        phases=[_adam(FixedIterations(5))],
        stage_criterion=MaxStages(2),
        final_phases=[_lbfgs(FixedIterations(3))],
    ).run()
    assert len(history.stages) == 2
    assert model.decomposition.n_modes == 2
    assert history.final.phases == ["lbfgs"] * 3
    assert (
        history.losses
        == history.stages[0].losses + history.stages[1].losses + history.final.losses
    )


def test_no_final_phases_by_default(make_model):
    history = GreedyTrainer(make_model(), phases=[_adam(FixedIterations(2))]).run()
    assert history.final is None


def test_final_phases_train_what_the_last_stage_left_trainable(make_model):
    model = make_model()
    trainer = GreedyTrainer(
        model, phases=[_adam(FixedIterations(5))], stage_criterion=MaxStages(2)
    )
    trainer.run()
    before = [_values(model.decomposition, m) for m in range(2)]
    trainer.final_phases = [_adam(FixedIterations(5))]
    record = trainer.finish()
    assert record.n_iter == 5
    after = [_values(model.decomposition, m) for m in range(2)]
    # Greedy: mode 0 stays frozen during the final phases, mode 1 is trained.
    assert all(torch.equal(b, a) for b, a in zip(before[0], after[0]))
    assert not all(torch.equal(b, a) for b, a in zip(before[1], after[1]))


# --- criteria combined in a run -----------------------------------------


def _lbfgs_one_iteration(criterion):
    """One LBFGS iteration per step. max_eval: its default, max_iter * 5 // 4 = 1,
    leaves a single evaluation to the line search, which then stalls."""
    return Phase(
        lambda p: torch.optim.LBFGS(
            p, max_iter=1, max_eval=25, line_search_fn="strong_wolfe"
        ),
        criterion,
        "lbfgs",
    )


def test_min_iterations_delays_the_stagnation_of_every_stage(make_model):
    def run(criterion):
        return GreedyTrainer(
            make_model(), phases=[_adam(criterion)], stage_criterion=MaxStages(2)
        ).run()

    def stagnation():
        return Stagnation(tol=1e-1, patience=0, no_improvement=None, max_iter=500)

    alone = run(stagnation())
    assert all(s.n_iter < 30 for s in alone.stages)  # stagnates early on its own
    delayed = run(MinIterations(stagnation(), n_min=30))
    assert [s.n_iter for s in delayed.stages] == [30, 30]
    assert [s.stop_reason for s in delayed.stages] == ["stagnated", "stagnated"]


def test_stagnation_tol_per_stage_in_a_run(make_model):
    def run(tol):
        criterion = Stagnation(tol=tol, patience=0, no_improvement=None, max_iter=500)
        return GreedyTrainer(
            make_model(), phases=[_adam(criterion)], stage_criterion=MaxStages(2)
        ).run()

    constant = run(1e-1)
    per_stage = run(lambda m: 1e-1 if m == 0 else 1e-3)
    # Same stage 0, a finer tolerance and so a longer stage 1.
    assert per_stage.stages[0].losses == pytest.approx(
        constant.stages[0].losses, rel=1e-6
    )
    assert per_stage.stages[1].n_iter > constant.stages[1].n_iter
    assert per_stage.stages[1].stop_reason == "stagnated"


def test_gradient_norm_stops_a_run(make_model):
    """The trainer feeds the gradients to the criterion (`observe`): without
    them, GradientNorm would run every stage up to max_iter."""
    model = make_model()
    history = GreedyTrainer(
        model,
        phases=[_lbfgs_one_iteration(GradientNorm(tol=1e-3, patience=0, max_iter=200))],
        stage_criterion=MaxStages(2),
    ).run()
    # One criterion for every stage: `start` gives each stage its own g_0, so
    # stage 1 is not stopped at once by the small gradients of stage 0.
    assert [s.stop_reason for s in history.stages] == ["grad_norm", "grad_norm"]
    assert all(1 < s.n_iter < 200 for s in history.stages)
    assert history.stages[-1].energy == pytest.approx(-4.0 / 3.0, rel=1e-4)


def test_gradient_norm_reads_only_the_optimized_parameters(make_model):
    """A factory may keep only some of the trainable parameters: the others
    are never zeroed and accumulate their gradient, which GradientNorm must
    not read. With lr = 0, the gradient it reads cannot change."""
    criterion = GradientNorm(tol=1e-9, patience=0, max_iter=5)
    GreedyTrainer(
        make_model(),
        phases=[Phase(lambda p: torch.optim.Adam(p[:1], lr=0.0), criterion, "adam")],
        stage_criterion=MaxStages(1),
    ).run()
    assert len(criterion.norms) == 5
    assert criterion.norms == pytest.approx([criterion.norms[0]] * 5, rel=1e-6)


def test_gradient_norm_through_min_iterations_in_a_run(make_model):
    history = GreedyTrainer(
        make_model(),
        phases=[
            _lbfgs_one_iteration(
                MinIterations(
                    GradientNorm(tol=1e-3, patience=0, max_iter=200), n_min=30
                )
            )
        ],
        stage_criterion=MaxStages(2),
    ).run()
    assert [s.n_iter for s in history.stages] == [30, 30]
    assert [s.stop_reason for s in history.stages] == ["grad_norm", "grad_norm"]


def _stages_and_reason(history):
    return len(history.stages), history.stop_reason


def test_usefulness_with_max_stages_in_a_greedy_run(make_model):
    def run(lr):
        return GreedyTrainer(
            make_model(),
            phases=[_adam(Stagnation(tol=1e-4), lr=lr)],
            stage_criterion=AnyOf(Usefulness(tol=1e-4), MaxStages(4)),
        ).run()

    # lr = 0.1: Adam oscillates, the second mode never lowers the loss 15
    # times in a row and is judged useless.
    useless = run(0.1)
    assert _stages_and_reason(useless) == (2, "useless_mode")
    # lr = 0.02: every mode is useful, MaxStages ends the run.
    capped = run(0.02)
    assert _stages_and_reason(capped) == (4, "n_stages")


def test_watch_stops_a_run_on_a_quantity_of_the_model(make_model):
    def energy(model):
        return model.loss(model())

    criterion = Watch(energy, stop_if=lambda e: e < -1.3, max_iter=500, reason="low")
    history = GreedyTrainer(
        make_model(), phases=[_adam(criterion)], stage_criterion=MaxStages(1)
    ).run()
    record = history.stages[0]
    assert record.stop_reason == "low"
    assert record.n_iter < 500
    assert criterion.values[-1] < -1.3
    assert all(v >= -1.3 for v in criterion.values[:-1])
    # One value per step, read after the update: the loss of the next step,
    # and the final energy for the last one.
    assert len(criterion.values) == record.n_iter
    assert criterion.values[:-1] == pytest.approx(record.losses[1:], rel=1e-6)
    assert criterion.values[-1] == pytest.approx(record.final_energy, rel=1e-6)


def test_watch_patience_in_a_run(make_model):
    def energy(model):
        return model.loss(model())

    def below(e):
        return e < -1.3

    criterion = Watch(energy, stop_if=below, patience=3, max_iter=500, reason="low")
    record = (
        GreedyTrainer(
            make_model(), phases=[_adam(criterion)], stage_criterion=MaxStages(1)
        )
        .run()
        .stages[0]
    )
    values = criterion.values
    assert record.stop_reason == "low"
    # Stops at the first step that ends 4 values in a row below the threshold.
    runs = [all(below(v) for v in values[k - 3 : k + 1]) for k in range(3, len(values))]
    assert runs[-1] and not any(runs[:-1])

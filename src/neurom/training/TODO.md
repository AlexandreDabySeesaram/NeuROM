# Training: to implement

From the group meeting of 2026-11-04.

- **Selective training.** Let a phase train only some monoms (e.g. the x
  monoms, then the mu ones) instead of everything `prepare_stage` left
  trainable. Today the freeze state is set once per stage.
- **Repeated phases.** Let a stage loop over its list of phases, a fixed
  number of times or until a criterion stops it. Today each phase runs once,
  in order.

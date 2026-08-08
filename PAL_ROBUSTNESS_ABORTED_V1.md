# Aborted PAL robustness protocol v1

The first PAL-only robustness protocol was frozen and then stopped during the
training/validation-only development stage on 2026-08-08. Its ignored outputs
were preserved without overwrite at:

`/Users/yitengzhang/Documents/GitHub/co2-rashomon-revision/results/robustness_revision_pal_aborted_v1_2026-08-08`

- Repository commit: `6a9b0da7fe7b88e92f25ac49a85d9589a8e2003c`
- Protocol SHA-256: `3e8b671536023ed270f3dbad94b31437edbe50004e5dc2c90cb01e629e8b6a71`
- Protocol sidecar file SHA-256: `48ac0cab1588fa85743ebdcf602c607b2a934d3c0d001764dbfa728068d47c5a`
- Model-selection SHA-256: `659df81cb54dbaa147f4ad751f6175d7d996561e4898af66a53209aedd79aaee`
- Model-selection sidecar file SHA-256: `ec2750769f1a6f26edac00a61e08edcdca589362ff99b12759697dc097a7e797`
- Membership freeze: not created
- Test prediction cache: not created
- Evaluation manifest: not created
- PAL test predictions accessed: no
- PAL test labels accessed: no

The stop was caused by a serialization-only guard mismatch. The historical CSV
and the live PRAXIS value differed by one floating-point ULP for 3,344 of
10,000 normalized objectives (maximum absolute difference
`5.551115123125783e-17`). Objectives and validation prediction hashes had
already verified. The Stage-A sklearn model-selection document was persisted.
The 10,000-tree PRAXIS validation prediction arrays, per-tree metrics, signature
groups, and competence subsets were computed in memory but were not persisted,
and no membership freeze was created.

Protocol v2 retains every v1 scientific rule and reuses the exact v1 Stage-A
model selection without refitting. The only implementation correction stores
the already-verified historical normalized-objective representation so its
source-record digest round-trips exactly.

# TRL assessment — UAVGuard

**Level reached: TRL 5** (validation on public experimental UAV propeller vibration recordings under domain-shift protocols).

Evidence:
- Zenodo LDV dataset 10.5281/zenodo.21203159: 121 windows, 11 recordings (ground-test / offboard LDV).
- Detection balanced accuracy: random-window 0.932 → unseen recording 0.758 → leave-one-severity 0.667.
- Fault-type and severity tasks likewise degrade under recording holdout (see `outputs/results.json`).
- pytest covers dataset presence and feature-table smoke.

Limits / honesty:
- Only two healthy recordings in this public set, so healthy-only conformal FAR under recording split is under-powered / often undefined — not claimed as a calibrated monitor.
- Ground-test LDV, not fleet in-flight deployment.

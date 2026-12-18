# Training records of the BPI2012 reference policies

Costs are case-hours in the system per office day; lower is better. Network
files named here are not tracked, except the two selected ones in `data/`.

| File | Contents |
|---|---|
| `ppo_runs.json` | The five PPO runs: learning curve (`mean_returns`), validation costs, training time |
| `dcl_round1_runs.json`, `dcl_round2_runs.json` | The nine networks of each DCL round: loss and validation costs |
| `dcl_round1.log`, `dcl_round2.log` | Progress and timing of the DCL rounds |
| `compare_new_days.csv` | Policy comparison on days 22000-22199 (`dcl1`, `dcl2`: DCL rounds 1 and 2) |
| `compare_test_days.log` | Policy comparison on the test days, 30000-30199 |
| `dpdgen_ppo.log`, `dpdgen_dcl.log` | Summary of the discovery runs in `../results_*.json` |

The DCL times are wall-clock times on a laptop, and each round includes about 50
minutes in which it slept. Round 1 ran before a slowdown in the simulation
snapshots was fixed (see `Env` in `bpi2012_dcl.py`).

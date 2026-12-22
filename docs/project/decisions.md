# Decisions

Choices that shape the project, and the places where it differs from the master plan.

| # | Decision | Reason |
|---|---|---|
| 1 | TITAN's files were copied into STRATOS without its Git history. | The STRATOS history and contributor list stay as they were. |
| 2 | One engine with two named presets, `classic_v1` and `default_v1`. | The projects used different memory coefficients. The preset is recorded with every run, so the difficulty never changes silently. |
| 3 | The package stays in `stratos/`, not `src/stratos/`. | Moving every file would change much and fix nothing. A clean-install check covers what `src/` protects against. |
| 4 | Controllers use `act(obs, info)` and `self.read(obs)`, not `act(obs, history)`. | The observation stays the plain array that Gymnasium uses. |
| 5 | Presets are registered in Python or set in a manifest, not in separate YAML files. | One mechanism fewer. |
| 6 | Faults are drawn before the episode from a fixed reference state. | A controller cannot change which faults it meets, so comparisons are paired. |
| 7 | Recovery is measured from the state, never from the action taken. | The old counters gave credit for sending a matching action. |
| 8 | The reward is not shown to controllers. | It is computed from hidden state and would leak it. |
| 9 | The Medium track is the original thermal mission. Hard has 300 steps and 100 seeds. | The plan fixed neither number. |
| 10 | Every benchmark run includes `no_action` as well as `heuristic`. | Some faults fade without help. |
| 11 | `faults.parquet` is an extra file next to the audit log. | One row per fault is easier to check than flags per step. |
| 12 | The Lab has no login and listens on this computer only. | It is a tool for one user. Hosting it needs a different design. |
| 13 | Each Lab run is a separate process that runs `stratos run`. | It can be stopped, and it cannot take the server down. |
| 14 | No recurrent PPO. | It needs another dependency, and the plain PPO recipe has to work first. |

## Changes made before STRATOS-Bench 1.0 was published

A first complete run showed two flaws in the benchmark and one in a baseline. That run was discarded and is not reported.

- **Diagnosis.** A report only named a fault while its flag was up, usually for one step. A correct report then said
  `none` while the damage remained, and controllers did *better* with more noise. `damage_v2` names the faults whose
  damage is still there. Older runs and `radiation-grid-v1` keep `flags_v1`.
- **Mission grade.** A random controller scored 0.98 on the easy mission while losing the spacecraft in most
  episodes. `mission_score` is 0 for a lost spacecraft and now ranks those tracks. The old grade is still shown.
- **`diagnose_first`.** The rule only did half of the repair for an upset. It now resets and then scrubs. It was
  corrected after looking at trial runs on benchmark seeds, so read its score as a reference, not as a held-out result.

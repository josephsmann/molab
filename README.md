# molab

Marimo notebooks developed locally (or in a cloud session), versioned here, and
run in [molab](https://docs.marimo.io/guides/molab/).

GitHub is the source of truth: push here, and synced molab notebooks pick the
change up automatically.

## Notebooks

| Notebook | Run |
|---|---|
| [`hello.py`](notebooks/hello.py) — round-trip smoke test | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/hello.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/hello.py/wasm) |
| [`plate_model.py`](notebooks/plate_model.py) — write a plate model as text, get the diagram (and TikZ/daft/DOT/Mermaid) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/plate_model.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/plate_model.py/wasm) |
| [`intransitivity.py`](notebooks/intransitivity.py) — what a scalar rating (Elo/Bradley–Terry) can't express: style circles, the Hodge split into ratings plus circulation, how many skills a circle needs, and a runnable diagnostics checklist for real match data | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/intransitivity.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/intransitivity.py/wasm) |
| [`euler.py`](notebooks/euler.py) — Euler's rotation theorem as a statement about kernels: every 3×3 skew matrix is a cross product, its null space is the axis, and why 4D rotations have no axis at all | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/euler.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/euler.py/wasm) |
| [`skew_graphs.py`](notebooks/skew_graphs.py) — a directed graph as a skew-symmetric matrix (S = A − Aᵀ), the symmetric/skew split, imaginary eigenvalues, and exp/Cayley maps from S to rotations | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/skew_graphs.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/skew_graphs.py/wasm) |
| [`do_operator.py`](notebooks/do_operator.py) — Pearl's do-operator: seeing vs. doing, graph surgery, a Simpson's-paradox SCM with sliders, the back-door adjustment formula (with and without do-calculus), and which variables to adjust for (confounders, mediators, colliders) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/do_operator.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/do_operator.py/wasm) |
| [`stat_mech_of_money.py`](notebooks/stat_mech_of_money.py) — the statistical mechanics of money (Drăgulescu & Yakovenko): conserved random exchange gives a Boltzmann-Gibbs distribution, saving propensity gives a gamma, a debt floor shifts the temperature, and multiplicative growth gives the power-law tail of high earners | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/stat_mech_of_money.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/stat_mech_of_money.py/wasm) |
| [`capm_apt_explorer.py`](notebooks/capm_apt_explorer.py) — CAPM and APT with sliders: the Security Market Line and alpha as the gap from it, then APT's factor exposures and prices of risk split into a fair return and an arbitrage gap (companion to the WorldQuant knowledge-graph series guide) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/capm_apt_explorer.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/capm_apt_explorer.py/wasm) |
| [`power_dynamics.py`](notebooks/power_dynamics.py) — power as causal influence over time: a dynamic Bayesian network of actors with returns to power, accountability, and capture; a do-intervention that shows whether a nudge compounds (runaway) or decays (self-damping); and a phase map of where power concentrates | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/power_dynamics.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/power_dynamics.py/wasm) |
| [`innovation_dynamics.py`](notebooks/innovation_dynamics.py) — companion to power_dynamics: returns to power α as an incentive to innovate. Total wealth can now grow; effort rises with α but falls for discouraged laggards and a complacent leader; an α sweep shows whether total, median and poorest wealth peak at some α | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/innovation_dynamics.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/innovation_dynamics.py/wasm) |
| [`factor_snapped.py`](notebooks/factor_snapped.py) — factor analysis as three diagrams of live widgets: one factor, one to three factors, and an editable loading for every variable. In each, factor and noise add up to the correlation matrix, and its top eigenvalues are compared with the squared loadings. Twelve questions, basic to subtle, open one at a time | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/factor_snapped.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/factor_snapped.py/wasm) |
| [`two_segment_arm.py`](notebooks/two_segment_arm.py) — recovering the swing of a two-segment arm from noisy elbow and hand dots: draw any motion to make the recording, pose one frame by hand, fit the whole recording at once, compare a Kalman filter and smoother, then lose or fool the tracker. Predict before each result | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/two_segment_arm.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/two_segment_arm.py/wasm) |
| [`two_segment_arm_3d.py`](notebooks/two_segment_arm_3d.py) — the same arm in 3D, filmed by one camera that flattens the dots: draw a 3D motion, recreate it, walk around the answers that fit equally well, then add a second camera | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/two_segment_arm_3d.py) [(wasm preview)](https://molab.marimo.io/github/josephsmann/molab/blob/main/notebooks/two_segment_arm_3d.py/wasm) |

## Pairing with agents

Agents (Claude Code, Codex, OpenCode) can drive a *running* notebook — inspect
live variables, test code in the kernel scratchpad, add and run cells — via
[`marimo pair`](https://docs.marimo.io/guides/generate_with_ai/marimo_pair/).

```sh
npx skills add marimo-team/marimo-pair   # installs the skill (tracked in skills-lock.json)
```

Then either pair on a local notebook:

```sh
uvx marimo@latest edit --sandbox notebooks/hello.py --no-token
```

...or on a molab sandbox: start the notebook, choose **Pair with an agent**
from the actions panel, and hand the agent the kernel URL and token it shows.

While a session is live the **kernel is the source of truth** — edit cells
through the agent, not by writing to the `.py` file, or the kernel will
overwrite your changes on save.

## Conventions

- Every notebook declares its dependencies **inline** (PEP 723 `# /// script`
  header), so it reproduces its own environment with no `requirements.txt`.
- Run one locally with `uvx marimo@latest edit --sandbox notebooks/hello.py`.
- `marimo check --fix <file>` before committing.

## Scope

This repo is **public** — molab pulls from GitHub unauthenticated, so anything
synced has to be. Nothing private, personal, or client-related belongs here.

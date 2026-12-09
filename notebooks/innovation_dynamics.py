# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "polars",
#     "altair",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    import altair as alt

    alt.data_transformers.disable_max_rows()
    return alt, mo, np, pl


@app.cell
def _(mo):
    mo.md(r"""
    # Returns to power as an incentive to innovate

    A companion to `power_dynamics.py`. There, returns to power $\alpha$ could
    only reshuffle a fixed pie: total wealth was held constant, so higher
    $\alpha$ meant concentration and nothing else.

    Here we test the capitalist counter-argument: **if winners keep more,
    more people try to win, and trying to win means innovating.** Innovation
    is the only thing that grows total wealth, so $\alpha$ now has a benefit
    as well as a cost.

    The question is whether there is a range of $\alpha$ that raises total
    wealth *and* the wealth of the median and the poorest actor, and what
    happens to that range when accountability is weak or incumbents can
    block challengers.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## The model

    Each of $N$ actors holds resources $r_i(t)$, with total $R(t) = \sum_j r_j$.
    Unlike the power notebook, **$R$ is not held fixed.** Each step:

    **1. Rent by influence (zero-sum).** Influence share
    $s_i = r_i^{\alpha} / \sum_j r_j^{\alpha}$, as before. A fraction $\rho$ of
    everyone's resources is collected and handed out by influence:
    $$
    r_i \leftarrow (1 - \rho)\, r_i + \rho\, R\, s_i
    $$
    At $\alpha = 1$ this changes nothing; above 1 it moves wealth to the big.

    **2. Checks and redistribution (zero-sum)**, exactly as in the power notebook:
    $P_i = \kappa \max(s_i - \tfrac1N, 0)(1 - s_i)^{\gamma} r_i$ and $X_i = \tau r_i$,
    pooled and shared equally.

    **3. Innovation effort.** Each actor innovates this step with probability
    $e_i$, set by the **effort rule** (below). With the fixed rule:
    $$
    e_i = \eta\, \alpha^{\mu}\, e^{-d\,\text{gap}_i},
    \qquad \text{gap}_i = \ln \frac{r_{\max}}{r_i}
    $$
    - $\alpha^{\mu}$ is the **incentive**: the more winners keep, the harder
      everyone tries. $\mu$ is how strongly effort responds; $\mu = 0$
      switches the incentive off.
    - $e^{-d\,\text{gap}_i}$ is **discouragement**: actors far behind the
      leader expect the leader to capture their gains, so they try less.
    - The leader instead faces **complacency**: its effort is
      $\eta\,\alpha^{\mu} e^{-c\,\text{lead}}$, where
      $\text{lead} = \ln(r_{(1)}/r_{(2)})$ is its margin over the runner-up.
      A comfortable monopolist has little reason to innovate.

    **4. Blocking.** A challenger's success is blocked with probability
    $b\, s_{\text{leader}}$: a dominant incumbent can buy out, sue or regulate
    away new entrants.

    **5. New wealth.** A successful innovation creates value
    $V = J\, R / N$ (a fixed fraction $J$ of the *average* actor's wealth,
    so a small actor's breakthrough can leapfrog a large one). The innovator
    keeps $(1 - \phi)V$; the rest spills over equally to everyone, because
    ideas leak:
    $$
    r_i \leftarrow r_i + (1-\phi)\,V_i + \frac{\phi}{N}\sum_j V_j
    $$

    **6. Shocks**, mean-preserving: $r_i \leftarrow r_i\, e^{\varepsilon_i - \sigma^2/2}$,
    $\varepsilon_i \sim \mathcal N(0, \sigma^2)$. (Here, with no rescaling,
    the $-\sigma^2/2$ term matters: it stops noise from growing the economy.)

    Steps 1, 2 only move wealth around. **Only innovation (step 5) creates it.**
    """)


@app.cell
def _(mo):
    # power side
    n_actors = mo.ui.slider(5, 50, value=20, label="Actors N")
    alpha = mo.ui.slider(0.5, 2.0, step=0.05, value=1.2, label="Returns to power α")
    rent = mo.ui.slider(0.0, 0.2, step=0.01, value=0.05, label="Rent rate ρ")
    kappa = mo.ui.slider(0.0, 1.5, step=0.05, value=0.3, label="Accountability κ")
    gamma = mo.ui.slider(0.0, 12.0, step=0.5, value=2.0, label="Capture γ")
    tau = mo.ui.slider(0.0, 0.1, step=0.005, value=0.0, label="Redistribution τ")
    # innovation side
    eta = mo.ui.slider(0.0, 0.2, step=0.005, value=0.05, label="Base innovation rate η")
    mu = mo.ui.slider(0.0, 4.0, step=0.1, value=1.0, label="Incentive strength μ")
    disc = mo.ui.slider(0.0, 4.0, step=0.1, value=1.0, label="Discouragement d")
    compl = mo.ui.slider(0.0, 4.0, step=0.1, value=1.0, label="Leader complacency c")
    jump = mo.ui.slider(0.0, 2.0, step=0.05, value=0.5, label="Innovation size J")
    spill = mo.ui.slider(0.0, 1.0, step=0.05, value=0.3, label="Spillover φ")
    block = mo.ui.slider(0.0, 1.0, step=0.05, value=0.0, label="Incumbent blocking b")
    # run
    sigma = mo.ui.slider(0.0, 0.3, step=0.01, value=0.05, label="Noise σ")
    steps = mo.ui.slider(50, 600, step=50, value=300, label="Time steps T")
    seed = mo.ui.number(0, 9999, value=0, label="Seed")
    effort_rule = mo.ui.dropdown(
        options={"Fixed rule: effort rises with α": "fixed"},
        value="Fixed rule: effort rises with α",
        label="Effort rule",
    )
    mo.vstack(
        [
            mo.md("## Parameters\n**Power**"),
            mo.hstack([alpha, rent, n_actors], justify="start"),
            mo.hstack([kappa, gamma, tau], justify="start"),
            mo.md("**Innovation**"),
            mo.hstack([effort_rule], justify="start"),
            mo.hstack([eta, mu, jump], justify="start"),
            mo.hstack([disc, compl, spill], justify="start"),
            mo.hstack([block], justify="start"),
            mo.md("**Run**"),
            mo.hstack([sigma, steps, seed], justify="start"),
        ]
    )
    return (
        alpha,
        block,
        compl,
        disc,
        effort_rule,
        eta,
        gamma,
        jump,
        kappa,
        mu,
        n_actors,
        rent,
        seed,
        sigma,
        spill,
        steps,
        tau,
    )


@app.cell
def _(mo):
    _items = {
        "Returns to power α": r"""
    Bends influence away from proportional:
    $$s_i = \frac{r_i^{\alpha}}{\sum_j r_j^{\alpha}}$$
    It also sets the incentive in the effort rule, through the factor $\alpha^{\mu}$.
    **Raising it:** big actors capture more rent, *and* everyone tries harder.
    At $\alpha = 1$, $s_i$ equals the plain resource share $r_i / R$.
    """,
        "Rent rate ρ": r"""
    A fraction $\rho$ of everyone's resources is pooled and handed back by influence share:
    $$r_i \leftarrow (1 - \rho)\, r_i + \rho\, R\, s_i$$
    Zero-sum: it moves wealth, never creates it. Net gain for actor $i$ is
    $\rho R\,(s_i - r_i/R)$, positive only for actors whose influence exceeds their resources.
    **Raising it:** returns to power act faster.
    """,
        "Accountability κ": r"""
    Pushback on any actor whose influence share is above equal:
    $$P_i = \kappa\, \max\!\left(s_i - \tfrac{1}{N},\, 0\right) (1 - s_i)^{\gamma}\, r_i$$
    The pushback is pooled and shared equally:
    $$r_i \leftarrow r_i - P_i + \frac{1}{N}\sum_j P_j$$
    **Raising it:** dominant actors are pulled back toward the pack, which keeps
    the race open and stops discouragement from setting in.
    """,
        "Capture γ": r"""
    Lets a dominant actor escape pushback, through the factor $(1 - s_i)^{\gamma}$ in $P_i$
    above. The *effective* accountability facing an actor with influence share $s$ is
    $$\kappa_{\text{eff}}(s) = \kappa\,(1 - s)^{\gamma}$$
    $\gamma = 0$: checks apply equally to everyone. Large $\gamma$: checks fade as an actor
    grows, so the biggest are the least accountable.
    **Raising it:** creates a tipping point; past it, the leader locks in.
    """,
        "Redistribution τ": r"""
    A flat tax, pooled and shared equally:
    $$X_i = \tau\, r_i, \qquad r_i \leftarrow r_i - X_i + \frac{1}{N}\sum_j X_j$$
    **Raising it:** flattens wealth whatever the influence shares are.
    """,
        "Effort: base rate η, incentive μ, discouragement d, complacency c": r"""
    Each step, actor $i$ innovates with probability $e_i$ (capped at 1). For every actor
    except the leader:
    $$e_i = \eta\, \alpha^{\mu}\, e^{-d\,\text{gap}_i}, \qquad \text{gap}_i = \ln\frac{r_{\max}}{r_i}$$
    For the leader:
    $$e_{\text{leader}} = \eta\, \alpha^{\mu}\, e^{-c\,\text{lead}}, \qquad \text{lead} = \ln\frac{r_{(1)}}{r_{(2)}}$$
    where $r_{(1)}, r_{(2)}$ are the largest and second-largest resources.

    - $\eta$: innovation rate when $\alpha = 1$ and no one is behind.
    - $\mu$: how strongly effort responds to $\alpha$; $\mu = 0$ switches the incentive off.
    - $d$: how fast laggards give up as they fall behind.
    - $c$: how fast a comfortable leader stops trying.
    """,
        "Incumbent blocking b": r"""
    Each successful innovation by a non-leader is blocked with probability
    $$\Pr(\text{blocked}) = b\, s_{\text{leader}}$$
    so the more dominant the leader, the more challengers it suppresses.
    The leader's own innovations are never blocked.
    """,
        "Innovation size J and spillover φ": r"""
    A successful (unblocked) innovation creates new wealth
    $$V_i = J\, \frac{R}{N}$$
    a fixed fraction of the *average* actor's wealth, so a small actor's breakthrough
    is a big jump for it. The innovator keeps $(1 - \phi)$; the rest is shared equally:
    $$r_i \leftarrow r_i + (1 - \phi)\, V_i + \frac{\phi}{N} \sum_j V_j$$
    This is the only step that changes total wealth $R$.
    """,
        "Noise σ": r"""
    Mean-preserving multiplicative shocks:
    $$r_i \leftarrow r_i\, e^{\varepsilon_i - \sigma^2/2}, \qquad \varepsilon_i \sim \mathcal N(0, \sigma^2)$$
    The $-\sigma^2/2$ makes $E[e^{\varepsilon_i - \sigma^2/2}] = 1$, so luck adds
    variation without growing the economy on average.
    """,
        "Actors N, time steps T, seed": r"""
    $N$ actors start with resources drawn from a lognormal distribution
    ($\ln r_i \sim \mathcal N(0, 0.3^2)$), rescaled so the average is 1.
    $T$ is the number of steps. The seed fixes all random draws, so the same
    settings always give the same run.
    """,
        "Measures shown in the charts": r"""
    - **Growth per step** of a quantity $x$ over the run: $\;g = \frac{1}{T} \ln \frac{x(T)}{x(0)}$,
      for total wealth $R$, the median actor's wealth and the poorest actor's wealth.
    - **Effective number of actors**: $\;N_{\text{eff}} = 1 \big/ \sum_i p_i^2$, with resource
      shares $p_i = r_i / R$. Equals $N$ when equal, 1 under monopoly.
    - **Innovation rate**: the fraction of actors whose innovation succeeds in a step,
      averaged over a 20-step window.
    - **Wealth relative to $t = 0$**: each series divided by its own starting value.
      The "richest" and "poorest" lines follow whoever holds that rank at each step,
      not one fixed actor.
    """,
    }
    mo.vstack(
        [
            mo.md("### Formulas for every term"),
            mo.accordion({_k: mo.md(_v) for _k, _v in _items.items()}, multiple=True),
        ]
    )


@app.cell
def _(np):
    def effort_fixed(r, s, alpha, p):
        """Fixed rule: e_i = eta * alpha^mu * exp(-d * gap_i); leader uses complacency instead.

        r: resources, s: influence shares, p: parameter dict.
        Returns innovation probabilities in [0, 1].
        """
        _lead_idx = int(np.argmax(r))
        _srt = np.sort(r)
        _base = p["eta"] * alpha ** p["mu"]
        _gap = np.log(r.max() / r)
        _e = _base * np.exp(-p["disc"] * _gap)
        _lead = np.log(_srt[-1] / _srt[-2]) if len(r) > 1 else 0.0
        _e[_lead_idx] = _base * np.exp(-p["compl"] * _lead)
        return np.clip(_e, 0.0, 1.0)

    # Planned: a best-response rule, where each actor compares the expected
    # reward of innovating (which depends on alpha, spillover, blocking and its
    # position) with a cost, and innovates when reward exceeds cost. It will
    # plug in here with the same signature and be added to the dropdown.
    EFFORT_RULES = {"fixed": effort_fixed}
    return (EFFORT_RULES,)


@app.cell
def _(np):
    def simulate(p, effort_fn, alpha=None, seed=None):
        """Run the model. Returns dict of arrays: R (T+1, N), E (T, N), S (T, N)."""
        _alpha = p["alpha"] if alpha is None else alpha
        _seed = p["seed"] if seed is None else seed
        N, T = p["N"], p["T"]
        _rng = np.random.default_rng(_seed)
        _r = _rng.lognormal(0.0, 0.3, N)
        _r = _r / _r.mean()
        _eps = _rng.normal(0.0, p["sigma"], (T, N))
        _u = _rng.random((T, N))
        _ub = _rng.random((T, N))
        _R = np.empty((T + 1, N))
        _R[0] = _r
        _E = np.empty((T, N))
        _S = np.zeros((T, N), dtype=bool)
        _idx = np.arange(N)
        for _t in range(T):
            _tot = _r.sum()
            _w = _r**_alpha
            _s = _w / _w.sum()
            # 1. rent by influence (zero-sum)
            _r = _r - p["rent"] * _r + p["rent"] * _tot * _s
            # 2. checks and redistribution (zero-sum)
            _ex = np.clip(_s - 1.0 / N, 0.0, None)
            _push = p["kappa"] * _ex * (1.0 - _s) ** p["gamma"] * _r
            _tx = p["tau"] * _r
            _r = _r - _push - _tx + (_push.sum() + _tx.sum()) / N
            # 3. effort
            _e = effort_fn(_r, _s, _alpha, p)
            _succ = _u[_t] < _e
            # 4. blocking of challengers
            _leader = int(np.argmax(_r))
            _blocked = (_ub[_t] < p["block"] * _s[_leader]) & (_idx != _leader)
            _succ &= ~_blocked
            # 5. new wealth
            _V = p["jump"] * _tot / N * _succ
            _r = _r + (1.0 - p["spill"]) * _V + p["spill"] * _V.sum() / N
            # 6. shocks
            _r = _r * np.exp(_eps[_t] - p["sigma"] ** 2 / 2)
            _R[_t + 1] = _r
            _E[_t] = _e
            _S[_t] = _succ
        return {"R": _R, "E": _E, "S": _S}

    def growth_rates(R):
        """Per-step log growth of total, median and poorest wealth over the run."""
        _T = R.shape[0] - 1
        return {
            "total": np.log(R[-1].sum() / R[0].sum()) / _T,
            "median": np.log(np.median(R[-1]) / np.median(R[0])) / _T,
            "poorest": np.log(R[-1].min() / R[0].min()) / _T,
        }

    def eff_actors(R):
        _s = R / R.sum(axis=-1, keepdims=True)
        return 1.0 / (_s**2).sum(axis=-1)

    return eff_actors, growth_rates, simulate


@app.cell
def _(
    EFFORT_RULES,
    alpha,
    block,
    compl,
    disc,
    effort_rule,
    eta,
    gamma,
    jump,
    kappa,
    mu,
    n_actors,
    rent,
    seed,
    sigma,
    spill,
    steps,
    tau,
):
    params = dict(
        N=n_actors.value,
        T=steps.value,
        alpha=alpha.value,
        rent=rent.value,
        kappa=kappa.value,
        gamma=gamma.value,
        tau=tau.value,
        eta=eta.value,
        mu=mu.value,
        disc=disc.value,
        compl=compl.value,
        jump=jump.value,
        spill=spill.value,
        block=block.value,
        sigma=sigma.value,
        seed=int(seed.value),
    )
    effort_fn = EFFORT_RULES[effort_rule.value]
    return effort_fn, params


@app.cell
def _(eff_actors, effort_fn, growth_rates, np, params, pl, simulate):
    run = simulate(params, effort_fn)
    _R = run["R"]
    _t = np.arange(_R.shape[0])
    wealth_df = pl.concat(
        [
            pl.DataFrame({"t": _t, "wealth": _R.sum(axis=1) / _R[0].sum(), "series": "total"}),
            pl.DataFrame({"t": _t, "wealth": np.median(_R, axis=1) / np.median(_R[0]), "series": "median actor"}),
            pl.DataFrame({"t": _t, "wealth": _R.min(axis=1) / _R[0].min(), "series": "poorest actor"}),
            pl.DataFrame({"t": _t, "wealth": _R.max(axis=1) / _R[0].max(), "series": "richest actor"}),
        ]
    )
    _innov = run["S"].mean(axis=1)
    _window = 20
    _smooth = np.convolve(_innov, np.ones(_window) / _window, mode="same")
    activity_df = pl.DataFrame(
        {
            "t": np.arange(1, _R.shape[0]),
            "innovation rate": _smooth,
            "effective actors / N": eff_actors(_R[1:]) / params["N"],
        }
    )
    run_growth = growth_rates(_R)
    return activity_df, run, run_growth, wealth_df


@app.cell
def _(activity_df, alt, mo, params, run, run_growth, wealth_df):
    _order = ["total", "richest actor", "median actor", "poorest actor"]
    _wealth = (
        alt.Chart(wealth_df)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("wealth:Q", title="wealth relative to t = 0", scale=alt.Scale(type="log")),
            color=alt.Color(
                "series:N", title=None, sort=_order, legend=alt.Legend(orient="top", columns=2, labelLimit=200)
            ),
            tooltip=["series", "t", alt.Tooltip("wealth:Q", format=".2f")],
        )
        .properties(width=420, height=260, title="Absolute wealth (log scale)")
    )
    _act_long = activity_df.unpivot(index="t", variable_name="measure", value_name="value")
    _activity = (
        alt.Chart(_act_long)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("value:Q", title="fraction", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("measure:N", title=None, legend=alt.Legend(orient="top", labelLimit=200)),
            tooltip=["measure", "t", alt.Tooltip("value:Q", format=".3f")],
        )
        .properties(width=420, height=260, title="Innovation (20-step average) and spread of power")
    )
    _n_innov = int(run["S"].sum())
    mo.vstack(
        [
            mo.md("## 1. One run"),
            mo.hstack([_wealth, _activity]),
            mo.md(
                f"Per-step growth: total **{100 * run_growth['total']:.2f}%**, "
                f"median **{100 * run_growth['median']:.2f}%**, "
                f"poorest **{100 * run_growth['poorest']:.2f}%**. "
                f"{_n_innov} successful innovations over {params['T']} steps."
            ),
        ]
    )


@app.cell
def _(mo):
    run_sweep = mo.ui.run_button(label="Run α sweep")
    sweep_seeds = mo.ui.slider(1, 10, value=4, label="Seeds to average")
    sweep_points = mo.ui.slider(8, 40, value=24, label="α grid points")
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Is there a best α?

    Sweep $\alpha$ from 0.5 to 2, holding every other parameter at its slider
    value, and average over several random seeds. Three lines show long-run
    growth of **total**, **median** and **poorest** wealth. A fourth, dashed,
    reruns total growth with the incentive switched off ($\mu = 0$), so you
    can see how much of the benefit of $\alpha$ comes from motivation alone.

    The right-hand chart shows how concentrated power ends up.
    """),
            mo.hstack([sweep_points, sweep_seeds, run_sweep], justify="start"),
        ]
    )
    return run_sweep, sweep_points, sweep_seeds


@app.cell
def _(
    alt,
    eff_actors,
    effort_fn,
    growth_rates,
    mo,
    np,
    params,
    pl,
    run_sweep,
    simulate,
    sweep_points,
    sweep_seeds,
):
    mo.stop(not run_sweep.value, mo.md("_Press **Run α sweep** to compute (a few seconds; slower in the browser)._"))
    _alphas = np.linspace(0.5, 2.0, sweep_points.value)
    _p_off = {**params, "mu": 0.0}
    _rows = []
    for _a in _alphas:
        _g = {"total": [], "median": [], "poorest": [], "off": [], "spread": []}
        for _sd in range(sweep_seeds.value):
            _R = simulate(params, effort_fn, alpha=float(_a), seed=params["seed"] + _sd)["R"]
            _gr = growth_rates(_R)
            for _k in ("total", "median", "poorest"):
                _g[_k].append(_gr[_k])
            _g["spread"].append(eff_actors(_R[-1]) / params["N"])
            _R_off = simulate(_p_off, effort_fn, alpha=float(_a), seed=params["seed"] + _sd)["R"]
            _g["off"].append(growth_rates(_R_off)["total"])
        _rows.append({"alpha": float(_a), **{_k: float(np.mean(_v)) for _k, _v in _g.items()}})
    _df = pl.DataFrame(_rows)
    _names = {
        "total": "total",
        "median": "median actor",
        "poorest": "poorest actor",
        "off": "total, incentive off (μ = 0)",
    }
    _long = (
        _df.select(["alpha", *_names])
        .unpivot(index="alpha", variable_name="key", value_name="growth")
        .with_columns(series=pl.col("key").replace(_names), growth_pct=pl.col("growth") * 100)
    )
    _growth_chart = (
        alt.Chart(_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("alpha:Q", title="returns to power α"),
            y=alt.Y("growth_pct:Q", title="growth per step (%)"),
            color=alt.Color(
                "series:N", title=None, sort=list(_names.values()), legend=alt.Legend(orient="top", columns=2, labelLimit=220)
            ),
            strokeDash=alt.condition(alt.datum.key == "off", alt.value([5, 3]), alt.value([1, 0])),
            tooltip=["series", alt.Tooltip("alpha:Q", format=".2f"), alt.Tooltip("growth_pct:Q", format=".3f")],
        )
        .properties(width=420, height=280, title="Long-run growth vs α")
    )
    _zero = alt.Chart().mark_rule(color="gray").encode(y=alt.datum(0))
    _now = alt.Chart().mark_rule(strokeDash=[4, 4], color="gray").encode(x=alt.datum(params["alpha"]))
    _spread_chart = (
        alt.Chart(_df)
        .mark_line(point=True, color="#4c78a8")
        .encode(
            x=alt.X("alpha:Q", title="returns to power α"),
            y=alt.Y("spread:Q", title="effective actors / N at end", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("alpha:Q", format=".2f"), alt.Tooltip("spread:Q", format=".2f")],
        )
        .properties(width=420, height=280, title="How spread out power ends up")
    )
    _best_total = _df.sort("total", descending=True).row(0, named=True)
    _best_poor = _df.sort("poorest", descending=True).row(0, named=True)
    mo.vstack(
        [
            mo.hstack([_growth_chart + _zero + _now, _spread_chart + _now]),
            mo.md(
                f"Total growth peaks at **α ≈ {_best_total['alpha']:.2f}** "
                f"({100 * _best_total['total']:.2f}% per step). "
                f"The poorest actor does best at **α ≈ {_best_poor['alpha']:.2f}** "
                f"({100 * _best_poor['poorest']:.2f}% per step). "
                "Where the two differ, growth and fairness pull apart."
            ),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Things to try

    - **The inverted U.** With the defaults, run the sweep. Total growth rises
      with $\alpha$ as effort rises, then collapses once one actor takes over:
      discouraged challengers stop trying and the complacent leader coasts.
      Median and poorest wealth can turn *negative* past the tipping point,
      even while the leader is getting richer.
    - **How much is motivation?** Compare the solid total line with the dashed
      "incentive off" line. With $\mu = 0$, higher $\alpha$ only concentrates,
      so growth falls steadily. The gap between the two lines is the case for
      returns to power.
    - **Accountability moves the optimum.** Set $\kappa = 0$ and rerun: the
      collapse comes much earlier, and the best $\alpha$ falls to around 1 or below. Raise
      $\kappa$ and the economy can tolerate stronger incentives before tipping.
      In this model, checks on power are what make high returns to power safe.
    - **Incumbent blocking.** Raise $b$. Blocking flattens the peak: the
      leader suppresses the challengers whose innovations would have grown
      the pie.
    - **Spillover.** With high $\phi$, innovators keep little, so in reality
      effort would fall. The fixed rule ignores that, which is one reason
      to build the best-response rule next.

    ## Next: the best-response rule

    The fixed rule says effort rises with $\alpha$ by assumption. A
    best-response rule would derive it: each actor estimates the expected
    reward of innovating, which depends on $\alpha$ (how much of the new
    wealth turns into influence), $\phi$ (how much leaks to others), $b$
    (the chance of being blocked) and its own position, then innovates when
    that exceeds a cost. It slots into the `EFFORT_RULES` cell with the same
    signature and will appear in the dropdown.
    """)


if __name__ == "__main__":
    app.run()

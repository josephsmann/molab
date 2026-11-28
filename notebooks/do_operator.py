# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "polars",
#     "altair",
#     "pyarrow",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    import altair as alt

    return alt, mo, np, pl


@app.cell
def _(mo):
    mo.md(r"""
    # Pearl's do-operator: how and why

    **Goal:** by the end of this notebook you should be able to say, in your own words,
    *why* $P(Y \mid X=x)$ and $P(Y \mid do(X=x))$ are different things, *how* to compute
    the second from observational data, and *when* you can't.

    The plan:

    1. **Why** — seeing vs. doing (the first two rungs of Pearl's ladder)
    2. **A structural causal model** you can play with, and the do-operator as *graph surgery*
    3. **Simulate** both quantities and watch them disagree (even flip sign)
    4. **The adjustment formula** — computing $do(\cdot)$ from observational tables
    5. **Which variables to adjust for?** confounders, mediators, colliders
    6. **The rules of do-calculus** (a short reference) and exercises
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Why: seeing is not doing

    Pearl's *ladder of causation* has three rungs:

    | Rung | Question | Notation | Example |
    |---|---|---|---|
    | 1. Seeing | What does observing $X$ tell me about $Y$? | $P(y \mid x)$ | Do people who take the drug recover more? |
    | 2. Doing | What happens if I *set* $X$? | $P(y \mid do(x))$ | If we *give* everyone the drug, will they recover more? |
    | 3. Imagining | What would have happened had $X$ been different? | $P(y_x \mid x', y')$ | Would *this* patient have recovered without it? |

    The do-operator is the notation that lets rung 2 be written down precisely.

    **Conditioning** $P(Y \mid X=x)$ *filters* the population to people who happened to have $X=x$.
    Those people may differ from everyone else in ways that also affect $Y$.

    **Intervening** $P(Y \mid do(X=x))$ *overrides* the mechanism that normally decides $X$ and sets it to $x$ for
    **everyone**, leaving the rest of the world's mechanisms untouched.

    When something else (a **confounder**) drives both $X$ and $Y$, these two answers come apart.
    """)


@app.cell
def _(mo):
    def draw_dag(nodes, edges, cut=(), do_node=None, tag="g", r=26):
        parts = [
            '<svg viewBox="0 0 400 %d" xmlns="http://www.w3.org/2000/svg" '
            'style="width:100%%;max-width:380px;height:auto;color:inherit;font-family:sans-serif">'
            % (max(n[1] for n in nodes.values()) + 50),
            "<defs>"
            f'<marker id="{tag}-ok" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker>'
            f'<marker id="{tag}-cut" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#d62728"/></marker>'
            "</defs>",
        ]
        for src, dst in edges:
            x1, y1 = nodes[src][:2]
            x2, y2 = nodes[dst][:2]
            d = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            ux, uy = (x2 - x1) / d, (y2 - y1) / d
            sx, sy = x1 + ux * r, y1 + uy * r
            ex, ey = x2 - ux * (r + 3), y2 - uy * (r + 3)
            if (src, dst) in cut:
                parts.append(
                    f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#d62728" '
                    f'stroke-width="2" stroke-dasharray="6 5" marker-end="url(#{tag}-cut)"/>'
                )
                parts.append(
                    f'<text x="{(sx + ex) / 2:.1f}" y="{(sy + ey) / 2 + 6:.1f}" text-anchor="middle" '
                    'font-size="20" fill="#d62728" font-weight="bold">✕</text>'
                )
            else:
                parts.append(
                    f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                    f'stroke="currentColor" stroke-width="2" marker-end="url(#{tag}-ok)"/>'
                )
        for name, (x, y, label) in nodes.items():
            is_do = name == do_node
            fill = "#fde68a" if is_do else "none"
            txt = "#000" if is_do else "currentColor"
            size = 13 if len(label) > 2 else 18
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="currentColor" stroke-width="2"/>'
                f'<text x="{x}" y="{y + 6}" text-anchor="middle" font-size="{size}" fill="{txt}">{label}</text>'
            )
        parts.append("</svg>")
        return mo.Html("".join(parts))

    return (draw_dag,)


@app.cell
def _(draw_dag, mo):
    _nodes = {"Z": (200, 40, "Z"), "X": (60, 170, "X"), "Y": (340, 170, "Y")}
    _edges = [("Z", "X"), ("Z", "Y"), ("X", "Y")]
    _surgery = {**_nodes, "X": (60, 170, "do(X)")}
    mo.vstack(
        [
            mo.md(
                "**Running example.** `Z` = illness severity, `X` = treatment dose, `Y` = recovery score. "
                "Sicker patients get more treatment (Z→X) *and* recover worse regardless (Z→Y)."
            ),
            mo.hstack(
                [
                    mo.vstack([mo.md("**Seeing** — the world as it is: $P(Y \\mid X)$"), draw_dag(_nodes, _edges, tag="see")]),
                    mo.vstack(
                        [
                            mo.md("**Doing** — after *graph surgery*: $P(Y \\mid do(X))$"),
                            draw_dag(_surgery, _edges, cut=[("Z", "X")], do_node="X", tag="do"),
                        ]
                    ),
                ],
                justify="center",
            ),
            mo.md(
                r"""
                **Key idea:** $do(X=x)$ means *delete every arrow into $X$* and fix $X=x$. Nothing else changes.
                Severity no longer influences who gets treated, so the back-door path $X \leftarrow Z \rightarrow Y$ is gone,
                and whatever association remains between $X$ and $Y$ is purely causal.
                """
            ),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. A structural causal model (SCM) you can poke

    An SCM is a set of assignments, one per variable, each with its own independent noise term $U$:

    $$
    \begin{aligned}
    Z &:= U_Z \\
    X &:= a \cdot Z + U_X \\
    Y &:= b \cdot X + c \cdot Z + U_Y
    \end{aligned}
    \qquad U \sim \mathcal N(0,1)
    $$

    - $b$ is the **true causal effect** of $X$ on $Y$ (what a perfect experiment would measure).
    - $a$ and $c$ control how strongly $Z$ **confounds**. Signs matter: $Z$ is *severity*, so $a>0$ means sicker patients get more treatment,
      and $c<0$ means sicker patients recover worse. (A positive $c$ would mean severity *helps* recovery.)

    The do-operator is then just *replacing one line*: $do(X=x_0)$ swaps `X := a·Z + U_X` for `X := x_0`.

    Play with the sliders below. Defaults: treatment truly helps ($b=0.5$), but sicker people get more of it ($a=1.5$) and
    recover worse ($c=-1.5$).
    """)


@app.cell
def _(mo):
    a_s = mo.ui.slider(-3, 3, step=0.1, value=1.5, label="a — Z → X (sicker ⇒ more treatment)", show_value=True)
    b_s = mo.ui.slider(-2, 2, step=0.1, value=0.5, label="b — X → Y (TRUE causal effect)", show_value=True)
    c_s = mo.ui.slider(-3, 3, step=0.1, value=-1.5, label="c — Z → Y (sicker ⇒ worse recovery)", show_value=True)
    mo.vstack([a_s, b_s, c_s])
    return a_s, b_s, c_s


@app.cell
def _(np):
    def exo(n=5000, seed=7):
        """Exogenous noise (U_Z, U_X, U_Y). Reused so seeing/doing share the same 'people'."""
        return np.random.default_rng(seed).normal(size=(3, n))

    def observe(a, b, c, u):
        """The world as it is."""
        uz, ux, uy = u
        z = uz
        x = a * z + ux
        y = b * x + c * z + uy
        return z, x, y

    def intervene(b, c, x0, u):
        """do(X = x0): the X-equation is replaced by a constant. Everything else is untouched."""
        uz, _, uy = u
        z = uz
        x = np.full_like(z, x0)
        y = b * x + c * z + uy
        return z, x, y

    return exo, intervene, observe


@app.cell
def _(a_s, b_s, c_s, exo, intervene, np, observe):
    coef_a, coef_b, coef_c = a_s.value, b_s.value, c_s.value
    u = exo()
    obs_z, obs_x, obs_y = observe(coef_a, coef_b, coef_c, u)

    # Rung 1: slope of the regression of Y on X in observational data
    naive_slope = np.polyfit(obs_x, obs_y, 1)[0]

    # Rung 2: E[Y | do(X=1)] - E[Y | do(X=0)], using the mutilated model
    ate = intervene(coef_b, coef_c, 1.0, u)[2].mean() - intervene(coef_b, coef_c, 0.0, u)[2].mean()
    return ate, coef_a, coef_b, coef_c, naive_slope, obs_x, obs_y, obs_z, u


@app.cell
def _(alt, coef_b, coef_c, intervene, np, obs_x, obs_y, obs_z, pl, u):
    _pts = pl.DataFrame({"X": obs_x[:400], "Y": obs_y[:400], "Z": obs_z[:400]})
    _xs = np.linspace(-4, 4, 33)
    _slope, _icpt = np.polyfit(obs_x, obs_y, 1)
    _see = "Seeing: E[Y | X=x]"
    _do = "Doing: E[Y | do(X=x)]"
    _lines = pl.DataFrame(
        {
            "X": np.concatenate([_xs, _xs]),
            "Y": np.concatenate(
                [_icpt + _slope * _xs, [intervene(coef_b, coef_c, _x0, u)[2].mean() for _x0 in _xs]]
            ),
            "Quantity": [_see] * len(_xs) + [_do] * len(_xs),
        }
    )
    _dots = (
        alt.Chart(_pts)
        .mark_circle(size=28, opacity=0.55)
        .encode(
            x=alt.X("X:Q", title="Treatment dose X"),
            y=alt.Y("Y:Q", title="Recovery Y"),
            color=alt.Color("Z:Q", scale=alt.Scale(scheme="blueorange", domain=[-3, 3]), title="Severity Z"),
            tooltip=["X:Q", "Y:Q", "Z:Q"],
        )
    )
    _fit = (
        alt.Chart(_lines)
        .mark_line(strokeWidth=4)
        .encode(
            x="X:Q",
            y="Y:Q",
            color=alt.Color(
                "Quantity:N",
                scale=alt.Scale(domain=[_see, _do], range=["#e45756", "#2ca02c"]),
                title=None,
            ),
            tooltip=["Quantity:N", "X:Q", "Y:Q"],
        )
    )
    (_dots + _fit).resolve_scale(color="independent").properties(
        width=600, height=380, title="What the data say vs. what an intervention would do"
    )


@app.cell
def _(ate, coef_a, coef_b, coef_c, mo, naive_slope):
    _analytic = coef_b + coef_c * coef_a / (coef_a**2 + 1)
    if naive_slope * ate < -1e-6 and abs(naive_slope) > 0.05 and abs(ate) > 0.05:
        _note = (
            "⚠️ **Opposite signs.** The observational data say the treatment *hurts* (or helps) while the intervention does the "
            "reverse. This is Simpson's paradox in continuous form."
        )
    elif abs(naive_slope - ate) < 0.05:
        _note = "✅ With no confounding path (a = 0 or c = 0), seeing and doing agree — you can read causal effects off the data."
    else:
        _note = "The two numbers differ, so the confounding bias is the gap between them."
    mo.md(
        f"""
        | Quantity | Value |
        |---|---|
        | **Seeing** — regression slope of Y on X | **{naive_slope:+.2f}** |
        | **Doing** — E[Y∣do(X=1)] − E[Y∣do(X=0)] | **{ate:+.2f}** |
        | True causal effect *b* | {coef_b:+.2f} |
        | Closed form for the naive slope: *b + c·a / (a² + 1)* | {_analytic:+.2f} |

        {_note}

        Look at the dots: colour shows severity Z. *Within* a colour band the trend goes up with slope *b*
        (the green line), but because high-Z people (who recover worse) sit at high X, the pooled cloud tilts the
        other way (red line). Conditioning on X alone can't tell those apart. Intervening can.
        """
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Computing $do(\cdot)$ from observational data: the adjustment formula

    In practice you rarely get to run the intervention, you only have the "seeing" data.
    Graph surgery tells us how to *translate* one into the other.

    **Truncated factorization.** A causal DAG factorizes the joint distribution as
    $P(z,x,y) = P(z)\,P(x \mid z)\,P(y \mid x,z)$. Intervening on $X$ deletes the factor that
    explains $X$:

    $$
    P(z, y \mid do(x)) = P(z)\,P(y \mid x, z)
    $$

    Summing out $Z$ gives the **back-door adjustment formula**:

    $$
    \boxed{P(y \mid do(x)) = \sum_z P(y \mid x, z)\,P(z)}
    \qquad\text{vs.}\qquad
    P(y \mid x) = \sum_z P(y \mid x, z)\,P(z \mid x)
    $$

    The two formulas share every term except the weights: **$P(z)$ (everyone) vs. $P(z \mid x)$ (people who
    happened to choose $x$).** That single swap *is* the difference between doing and seeing.

    Try it with a binary version of the story. Treatment truly helps in *both* severity groups
    (+5 points of recovery probability in mild cases, +10 in severe), but whether it looks good depends on who gets it.
    """)


@app.cell
def _(mo):
    p_sev = mo.ui.slider(0.05, 0.95, step=0.05, value=0.5, label="P(severe)", show_value=True)
    p_sev_t = mo.ui.slider(0.05, 0.95, step=0.05, value=0.8, label="P(treated | severe)", show_value=True)
    p_mild_t = mo.ui.slider(0.05, 0.95, step=0.05, value=0.2, label="P(treated | mild)", show_value=True)
    mo.vstack(
        [
            mo.md(
                "Recovery probabilities are fixed: **mild** 90% untreated → 95% treated; "
                "**severe** 40% untreated → 50% treated."
            ),
            p_sev,
            p_sev_t,
            p_mild_t,
        ]
    )
    return p_mild_t, p_sev, p_sev_t


@app.cell
def _(mo, p_mild_t, p_sev, p_sev_t):
    _ps, _pts, _ptm = p_sev.value, p_sev_t.value, p_mild_t.value
    _rec = {("sev", 0): 0.40, ("sev", 1): 0.50, ("mild", 0): 0.90, ("mild", 1): 0.95}

    _px1 = _pts * _ps + _ptm * (1 - _ps)
    _w_x = {1: _pts * _ps / _px1, 0: (1 - _pts) * _ps / (1 - _px1)}  # P(severe | X=x)

    def _row(label, w_sev):
        _p = _rec[("sev", _x_cur)] * w_sev + _rec[("mild", _x_cur)] * (1 - w_sev)
        return f"| {label} | {w_sev:.0%} | {1 - w_sev:.0%} | **{_p:.1%}** |"

    _rows = []
    for _x_cur in (1, 0):
        _rows.append(_row(f"Seeing: P(Y=1 ∣ X={_x_cur})  — weights P(z ∣ x)", _w_x[_x_cur]))
    for _x_cur in (1, 0):
        _rows.append(_row(f"Doing: P(Y=1 ∣ do(X={_x_cur}))  — weights P(z)", _ps))

    _see1 = _rec[("sev", 1)] * _w_x[1] + _rec[("mild", 1)] * (1 - _w_x[1])
    _see0 = _rec[("sev", 0)] * _w_x[0] + _rec[("mild", 0)] * (1 - _w_x[0])
    _do1 = _rec[("sev", 1)] * _ps + _rec[("mild", 1)] * (1 - _ps)
    _do0 = _rec[("sev", 0)] * _ps + _rec[("mild", 0)] * (1 - _ps)

    _table = mo.md(
        "| Quantity | weight on severe | weight on mild | P(recover) |\n|---|---|---|---|\n"
        + "\n".join(_rows)
    )
    _text = mo.md(
        f"""

        - **Observational difference** (treated − untreated): **{_see1 - _see0:+.1%}**
        - **Causal effect** (do(1) − do(0)): **{_do1 - _do0:+.1%}**

        With the defaults, treated patients recover *less* often (59% vs 80%) even though the drug helps everybody,
        because 80% of the treated were severe cases. **Set P(treated | severe) = P(treated | mild)** and the two rows
        for "seeing" collapse onto the "doing" rows: no confounding, no gap.
        """
    )
    mo.vstack([_table, _text])


@app.cell
def _(mo):
    _without = mo.md(r"""
    **The traditional statistics and epidemiology recipe.**

    1. **Pick the confounders** $Z$, the variables that affect both treatment and outcome, using subject knowledge.
    2. **Stratify.** Within each value of $Z$, compare treated and untreated:
       $$\text{effect}(z) = P(y \mid X{=}1, z) - P(y \mid X{=}0, z)$$
    3. **Standardize.** Average the strata using the population's mix of $Z$:
       $$\text{effect} = \sum_z \big[P(y \mid X{=}1, z) - P(y \mid X{=}0, z)\big]\,P(z)$$
       In a linear model this is the coefficient on $X$ in a regression of $Y$ on $X$ and $Z$.

    The justification is informal: *within groups that are alike on $Z$, the comparison is fair.* The weak spots: it doesn't say
    **which** variables count as confounders, and it gives no warning that adjusting for mediators or colliders adds bias.
    "Control for everything" is a common result.
    """)

    _with = mo.md(r"""
    **The same formula, derived and checked against the graph.**

    1. **State the question as an intervention.** The target is $P(y \mid do(x))$: the outcome when $X$ is *set*
       (arrows into $X$ cut), not the observed $P(y \mid x)$.
    2. **Draw the causal DAG** and pick $Z$ using the **back-door criterion**:
        - no member of $Z$ is a descendant of $X$ (rules out mediators and colliders downstream of $X$);
        - $Z$ blocks every back-door path from $X$ to $Y$ (paths starting with an arrow *into* $X$).
    3. **Derive the formula** in three steps:
        - Law of total probability: $P(y \mid do(x)) = \sum_z P(y \mid do(x), z)\,P(z \mid do(x))$
        - $Z$ isn't a descendant of $X$, so setting $X$ doesn't move it: $P(z \mid do(x)) = P(z)$
        - $Z$ blocks the back-door paths, so within a stratum seeing and doing agree: $P(y \mid do(x), z) = P(y \mid x, z)$ (rule 2)

       Result:
       $$P(y \mid do(x)) = \sum_z P(y \mid x, z)\,P(z)$$
    4. **If no valid $Z$ is observed**, the do-calculus offers other routes (front-door formula, general identification),
       or proves the effect *can't* be identified from observational data.
    """)

    _compare = mo.md(r"""
    | | Without do-calculus | With do-calculus |
    |---|---|---|
    | Formula | $\sum_z P(y \mid x,z)\,P(z)$ | $\sum_z P(y \mid x,z)\,P(z)$ (identical) |
    | Choosing $Z$ | Intuition: "confounders" | Back-door criterion on a DAG |
    | Why it works | "Fair comparison within strata" | Derived from graph surgery and d-separation |
    | Guards against bad adjustment | No | Yes: excludes mediators and colliders |
    | When no valid $Z$ exists | Stuck | Front-door, other identification, or proof it's impossible |

    **In one line:** the computation is the same in both views (average stratum results with $P(z)$, not $P(z \mid x)$).
    The do-calculus adds a clear target, a rule for choosing $Z$, and a proof that the recipe answers the causal question.
    """)

    mo.vstack(
        [
            mo.md("### Summary: back-door adjustment with and without do-calculus"),
            mo.accordion(
                {
                    "Without do-calculus: stratify, then standardize": _without,
                    "With do-calculus: derive it from the graph": _with,
                    "Side-by-side comparison": _compare,
                }
            ),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Which variables should I adjust for?

    It's tempting to "control for everything". Don't. The adjustment formula only works for a set $Z$ that satisfies the
    **back-door criterion** relative to $(X, Y)$:

    1. No variable in $Z$ is a **descendant of $X$**, and
    2. $Z$ **blocks every back-door path** (every path from $X$ to $Y$ that starts with an arrow *into* $X$).

    Here's a richer model with all three classic roles:

    $$
    \begin{aligned}
    Z &:= U_Z, \quad X := Z + U_X, \quad M := X + U_M \\
    Y &:= 0.5\,X + 0.8\,M + 1.5\,Z + U_Y \\
    C &:= X + Y + U_C
    \end{aligned}
    $$

    - **Z — confounder** (cause of both X and Y): *must* be adjusted for.
    - **M — mediator** (X → M → Y): part of the effect we want. Adjusting removes it.
    - **C — collider** (X → C ← Y): conditioning on it *creates* a spurious X–Y association.

    The true **total** effect of $X$ on $Y$ is $0.5 + 0.8\times 1 = 1.3$ by construction (we verify this below by
    simulating $do(X)$).
    """)


@app.cell
def _(draw_dag, mo):
    _nodes = {
        "Z": (200, 40, "Z"),
        "M": (200, 105, "M"),
        "X": (60, 160, "X"),
        "Y": (340, 160, "Y"),
        "C": (200, 245, "C"),
    }
    _edges = [("Z", "X"), ("Z", "Y"), ("X", "M"), ("M", "Y"), ("X", "Y"), ("X", "C"), ("Y", "C")]
    mo.hstack([draw_dag(_nodes, _edges, tag="explore")], justify="center")


@app.cell
def _(np):
    def simulate_world(n=20000, seed=11, do_x=None):
        rng = np.random.default_rng(seed)
        uz, ux, um, uy, uc = rng.normal(size=(5, n))
        z = uz
        x = z + ux if do_x is None else np.full(n, float(do_x))
        m = 1.0 * x + um
        y = 0.5 * x + 0.8 * m + 1.5 * z + uy
        c = x + y + uc
        return {"Z": z, "X": x, "M": m, "Y": y, "C": c}

    # Ground truth via actual intervention (same noise, X-equation replaced)
    true_total = simulate_world(do_x=1)["Y"].mean() - simulate_world(do_x=0)["Y"].mean()
    return simulate_world, true_total


@app.cell
def _(np, pl, simulate_world):
    from itertools import combinations as _combinations

    def set_label(members):
        return "{" + ", ".join(members) + "}" if members else "{ } (no adjustment)"

    _w = simulate_world()
    _rows = []
    for _k in range(4):
        for _s in _combinations(["Z", "M", "C"], _k):
            _design = np.column_stack([np.ones_like(_w["X"]), _w["X"]] + [_w[_v] for _v in _s])
            _beta = np.linalg.lstsq(_design, _w["Y"], rcond=None)[0]
            _rows.append(
                {
                    "set": set_label(_s),
                    "estimate": float(_beta[1]),
                    "valid": ("Z" in _s) and ("M" not in _s) and ("C" not in _s),
                }
            )
    adj_table = pl.DataFrame(_rows)
    return adj_table, set_label


@app.cell
def _(mo):
    adj_pick = mo.ui.multiselect(
        options=["Z", "M", "C"],
        value=[],
        label="Adjust (regress Y on X and …)",
    )
    adj_pick
    return (adj_pick,)


@app.cell
def _(adj_pick, adj_table, alt, mo, pl, set_label, true_total):
    _chosen = [v for v in ["Z", "M", "C"] if v in adj_pick.value]
    _lab = set_label(_chosen)
    _df = adj_table.with_columns(
        pl.when(pl.col("valid")).then(pl.lit("Valid back-door set")).otherwise(pl.lit("Not valid")).alias("status"),
        pl.when(pl.col("set") == _lab).then(pl.lit("selected")).otherwise(pl.lit("other")).alias("pick"),
    )
    _est = _df.filter(pl.col("set") == _lab)["estimate"][0]

    _bars = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            x=alt.X("set:N", title="Adjustment set", sort=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("estimate:Q", title="Estimated effect of X on Y"),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["Valid back-door set", "Not valid"], range=["#2ca02c", "#9a9a9a"]),
                title=None,
            ),
            opacity=alt.Opacity("pick:N", scale=alt.Scale(domain=["selected", "other"], range=[1.0, 0.45]), legend=None),
            tooltip=["set:N", alt.Tooltip("estimate:Q", format=".3f"), "status:N"],
        )
    )
    _truth = (
        alt.Chart(pl.DataFrame({"y": [true_total]}))
        .mark_rule(strokeDash=[6, 4], strokeWidth=2, color="#e45756")
        .encode(y="y:Q")
    )
    mo.vstack(
        [
            mo.md(
                f"**Selected {_lab}** → estimate **{_est:.2f}** vs. true total effect **{true_total:.2f}** "
                f"(dashed red line). Bias: **{_est - true_total:+.2f}**."
            ),
            (_bars + _truth).properties(width=560, height=320),
            mo.md(
                """
                What you should see:

                - `{ }` — biased: the back-door path X ← Z → Y is open.
                - `{Z}` — **the only valid set**; recovers 1.3.
                - Anything with **M** — the mediated part of the effect is blocked, so you recover only the *direct* effect (≈0.5, or biased if Z is omitted).
                - Anything with **C** — conditioning on a collider (a descendant of X) opens a new, spurious path and biases the estimate.
                """
            ),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Beyond back-door: the do-calculus (reference)

    What if $Z$ is **unobserved**? Then the back-door formula is unavailable, but $P(y \mid do(x))$ can sometimes still be
    identified. Pearl's **do-calculus** is a complete set of three rules for rewriting expressions with $do(\cdot)$ into
    ones without it, using $d$-separation in mutilated graphs. Write $G_{\overline{X}}$ for $G$ with arrows *into* $X$ removed
    and $G_{\underline{X}}$ for $G$ with arrows *out of* $X$ removed.

    | Rule | Licenses | Condition |
    |---|---|---|
    | **1. Ignore observations** | $P(y \mid do(x), z, w) = P(y \mid do(x), w)$ | $(Y \perp Z \mid X, W)$ in $G_{\overline{X}}$ |
    | **2. Action ⇄ observation** | $P(y \mid do(x), do(z), w) = P(y \mid do(x), z, w)$ | $(Y \perp Z \mid X, W)$ in $G_{\overline{X}\underline{Z}}$ |
    | **3. Ignore actions** | $P(y \mid do(x), do(z), w) = P(y \mid do(x), w)$ | $(Y \perp Z \mid X, W)$ in $G_{\overline{X},\overline{Z(W)}}$ |

    Two famous consequences:

    **Back-door adjustment** (observed confounders $Z$):
    $$P(y \mid do(x)) = \sum_z P(y \mid x, z)\,P(z)$$

    **Front-door adjustment** (confounder unobserved, but a mediator $M$ fully carries $X$'s effect and is unconfounded):
    $$P(y \mid do(x)) = \sum_m P(m \mid x) \sum_{x'} P(y \mid x', m)\,P(x')$$

    If neither applies, the do-calculus is **complete**: if no sequence of the three rules removes the $do$,
    the effect is *not identifiable* from observational data alone, and you need an experiment or more assumptions.
    """)


@app.cell
def _(mo):
    mo.md("""
    ## 6. Check your understanding
    """)


@app.cell
def _(mo):
    mo.accordion(
        {
            "Q1. In a randomized controlled trial, which arrow of the DAG is removed, and what does that buy you?": mo.md(
                "Randomization assigns $X$ by coin flip, so **every arrow into $X$ is deleted by design**. "
                "That is exactly the graph surgery of $do(X)$. Hence $P(y \\mid x) = P(y \\mid do(x))$ in the trial, and "
                "no adjustment is needed."
            ),
            "Q2. Why isn't 'control for every variable you have' a safe default?": mo.md(
                "Adjusting for a **mediator** deletes part of the effect you want; adjusting for a **collider** (or its descendant) "
                "*opens* a non-causal path. Only a set satisfying the back-door criterion is safe, and you need the DAG to know which "
                "set that is. Try `{C}` and `{M}` in section 4."
            ),
            "Q3. In section 2, set a = 0. Why do seeing and doing now agree?": mo.md(
                "With $a=0$, $Z$ no longer influences $X$, so there is no back-door path $X \\leftarrow Z \\rightarrow Y$. The surgery "
                "cuts an arrow that carried no weight anyway. (Same for $c=0$: $Z$ would be irrelevant to $Y$.)"
            ),
            "Q4. Does P(y | do(x)) equal P(y | x) when conditioning on a *good* set Z?": mo.md(
                "No — the *within-stratum* quantity $P(y \\mid x, z)$ is causal, but you still have to **re-weight** by $P(z)$ "
                "(the whole population), not $P(z \\mid x)$. In section 3, the stratum probabilities were identical for seeing and "
                "doing; only the weights differed."
            ),
            "Q5. When is a causal effect not identifiable?": mo.md(
                "When there's an unobserved confounder and neither back-door nor front-door (nor any other do-calculus derivation) "
                "applies — e.g. the bare graph $X \\leftarrow U \\rightarrow Y$ plus $X \\rightarrow Y$ with $U$ hidden. Then no "
                "amount of observational data pins down $P(y \\mid do(x))$."
            ),
        }
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Takeaways

    - $P(y \mid x)$ **filters**; $P(y \mid do(x))$ **overwrites the mechanism** for $X$ (graph surgery).
    - They differ exactly when there are open **back-door paths**.
    - With observed confounders $Z$: $P(y \mid do(x)) = \sum_z P(y \mid x,z)P(z)$, same strata, different weights.
    - Pick adjustment sets from the **graph**, not from the data: adjust for confounders, **not** mediators or colliders.
    - The do-calculus tells you when an effect *can* be computed from observational data, and when it can't.

    **Further reading:** Pearl, *Causal Inference in Statistics: A Primer* (Pearl, Glymour & Jewell, 2016) for a gentle
    start; Pearl & Mackenzie, *The Book of Why* (2018) for the story; Pearl, *Causality* (2nd ed., 2009) for the full theory.
    For code, look at the **DoWhy** library (identification via back-door/front-door/do-calculus, then estimation).
    """)


if __name__ == "__main__":
    app.run()

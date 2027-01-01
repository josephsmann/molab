# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=6.0",
#     "marimo>=0.26.0",
#     "numpy>=2.0",
#     "wigglystuff>=0.6.2",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Factor analysis in three diagrams

    ## 1. One factor, and the noise it can't explain

    One hidden factor drives every variable with the same strength, the **loading**.
    The **gap** is the top eigenvalue minus the squared loadings added up.
    Guess first: what will it do when you drag the loading to 0.9?
    """)


@app.cell(hide_code=True)
def _(
    WidgetFlow,
    all_eigenvalues,
    correlation_matrix,
    each_variable,
    from_factor,
    from_noise,
    gap,
    loading,
    squared_loadings,
    variables,
):
    # No arrows are written here: from_widgets reads them off marimo's own
    # dataflow graph, so the picture can't disagree with the code.
    WidgetFlow.from_widgets(
        [
            loading,
            variables,
            each_variable,
            squared_loadings,
            from_factor,
            from_noise,
            correlation_matrix,
            all_eigenvalues,
            gap,
        ],
        direction="right",
        labels=[
            (each_variable, "factor + noise = 1"),
            (squared_loadings, "squared loadings"),
            (from_factor, "from the factor"),
            (from_noise, "from the noise"),
            (correlation_matrix, "sum = correlations"),
            (all_eigenvalues, "eigenvalues (dashed = 1)"),
            (gap, "top − total"),
        ],
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. More than one factor

    The same six variables, now split evenly between the factors.
    The gap now takes one top eigenvalue per factor, minus all the squared loadings.
    Guess first: as you add factors, how many eigenvalues pass the dashed line, and what does the gap do?
    """)


@app.cell(hide_code=True)
def _(
    WidgetFlow,
    factors,
    many_correlation_matrix,
    many_eigenvalues_chart,
    many_from_factors,
    many_from_noise,
    many_gap,
    many_loading,
    many_loading_matrix,
    many_squared_loadings,
):
    WidgetFlow.from_widgets(
        [
            factors,
            many_loading,
            many_loading_matrix,
            many_squared_loadings,
            many_from_factors,
            many_from_noise,
            many_correlation_matrix,
            many_eigenvalues_chart,
            many_gap,
        ],
        direction="right",
        labels=[
            (many_loading_matrix, "loading matrix"),
            (many_squared_loadings, "squared loadings"),
            (many_from_factors, "from the factors"),
            (many_from_noise, "from the noise"),
            (many_correlation_matrix, "sum = correlations"),
            (many_eigenvalues_chart, "eigenvalues (dashed = 1)"),
            (many_gap, f"top {factors.value} − total"),
        ],
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A loading of its own for every variable

    Drag a number sideways, or double-click to type one. A variable's squared loadings can't add up
    to more than 1, so a row that goes over is scaled back. Guess first: if you set both of x6's
    loadings to 0, what happens to the eigenvalues?
    """)


@app.cell(hide_code=True)
def _(
    WidgetFlow,
    own_correlation_matrix,
    own_each_variable,
    own_eigenvalues_chart,
    own_from_factors,
    own_from_noise,
    own_gap,
    own_loadings,
    own_squared_loadings,
    too_big,
):
    WidgetFlow.from_widgets(
        [
            own_loadings,
            own_each_variable,
            own_squared_loadings,
            own_from_factors,
            own_from_noise,
            own_correlation_matrix,
            own_eigenvalues_chart,
            own_gap,
        ],
        direction="right",
        labels=[
            (own_loadings, "loading matrix: edit me"),
            (own_each_variable, f"{too_big} scaled to fit 1" if too_big else "factors + noise = 1"),
            (own_squared_loadings, "squared loadings"),
            (own_from_factors, "from the factors"),
            (own_from_noise, "from the noise"),
            (own_correlation_matrix, "sum = correlations"),
            (own_eigenvalues_chart, "eigenvalues (dashed = 1)"),
            (own_gap, "top 2 − total"),
        ],
    )


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    from wigglystuff import WidgetFlow

    return WidgetFlow, alt, mo, np


@app.cell
def _(mo):
    loading = mo.ui.slider(0, 1, step=0.05, value=0.7, label="loading", show_value=True)
    return (loading,)


@app.cell
def _(mo):
    variables = mo.ui.slider(2, 10, step=1, value=6, label="variables", show_value=True)
    return (variables,)


@app.cell
def _(loading, np, variables, variance_bars):
    # Variables are standardized, so each has variance 1. The factor explains
    # loading² of it. Noise is whatever is left, so it has no slider of its own.
    loadings = np.full(variables.value, loading.value)
    noise = 1 - loadings**2
    each_variable = variance_bars({"factor": loadings**2, "noise": noise})
    return each_variable, loadings, noise


@app.cell
def _(SHARED, heatmap, loadings, np):
    shared_matrix = np.outer(loadings, loadings)
    from_factor = heatmap(shared_matrix, SHARED)
    return from_factor, shared_matrix


@app.cell
def _(NOISE, heatmap, noise, np):
    noise_matrix = np.diag(noise)
    from_noise = heatmap(noise_matrix, NOISE)
    return from_noise, noise_matrix


@app.cell
def _(BOTH, heatmap, noise_matrix, shared_matrix):
    correlation = shared_matrix + noise_matrix
    correlation_matrix = heatmap(correlation, BOTH)
    return correlation, correlation_matrix


@app.cell
def _(correlation, eigenvalue_bars, np):
    eigenvalues = np.linalg.eigvalsh(correlation)[::-1]
    all_eigenvalues = eigenvalue_bars(eigenvalues)
    return all_eigenvalues, eigenvalues


@app.cell
def _(loadings, mo):
    explained = (loadings**2).sum()
    squared_loadings = mo.stat(f"{explained:.2f}", label="total")
    return explained, squared_loadings


@app.cell
def _(eigenvalues, explained, mo):
    gap = mo.stat(f"{eigenvalues[0] - explained:z.2f}", label="gap")
    return (gap,)


@app.cell
def _(mo):
    factors = mo.ui.slider(1, 3, step=1, value=2, label="factors", show_value=True)
    return (factors,)


@app.cell
def _(mo):
    many_loading = mo.ui.slider(0, 1, step=0.05, value=0.7, label="loading", show_value=True)
    return (many_loading,)


@app.cell
def _(SHARED, factors, heatmap, many_loading, np):
    # Six rows (variables), one column per factor. Each variable loads on one factor.
    _owner = np.repeat(np.arange(factors.value), 6 // factors.value)
    many_loadings = many_loading.value * np.eye(factors.value)[_owner]
    many_loading_matrix = heatmap(many_loadings, SHARED, col="F")
    return many_loading_matrix, many_loadings


@app.cell
def _(SHARED, heatmap, many_loadings):
    many_shared = many_loadings @ many_loadings.T
    many_from_factors = heatmap(many_shared, SHARED)
    return many_from_factors, many_shared


@app.cell
def _(NOISE, heatmap, many_loadings, np):
    many_noise = np.diag(1 - (many_loadings**2).sum(axis=1))
    many_from_noise = heatmap(many_noise, NOISE)
    return many_from_noise, many_noise


@app.cell
def _(BOTH, heatmap, many_noise, many_shared):
    many_correlation = many_shared + many_noise
    many_correlation_matrix = heatmap(many_correlation, BOTH)
    return many_correlation, many_correlation_matrix


@app.cell
def _(eigenvalue_bars, many_correlation, np):
    many_eigenvalues = np.linalg.eigvalsh(many_correlation)[::-1]
    many_eigenvalues_chart = eigenvalue_bars(many_eigenvalues)
    return many_eigenvalues, many_eigenvalues_chart


@app.cell
def _(many_loadings, mo):
    many_explained = (many_loadings**2).sum()
    many_squared_loadings = mo.stat(f"{many_explained:.2f}", label="total")
    return many_explained, many_squared_loadings


@app.cell
def _(factors, many_eigenvalues, many_explained, mo):
    many_top = many_eigenvalues[: factors.value].sum()
    many_gap = mo.stat(f"{many_top - many_explained:z.2f}", label="gap")
    return (many_gap,)


@app.cell
def _(mo):
    own_loadings = mo.ui.matrix(
        [[0.9, 0], [0.7, 0], [0.5, 0], [0, 0.8], [0, 0.6], [0, 0.4]],
        min_value=-1,
        max_value=1,
        step=0.05,
        precision=2,
        row_labels=[f"x{i}" for i in range(1, 7)],
        column_labels=["F1", "F2"],
    )
    return (own_loadings,)


@app.cell
def _(np, own_loadings, variance_bars):
    # A variable has only 1 of variance to give. If its squared loadings add up
    # to more than that, its row is scaled back until they fit, with no noise left.
    _asked = np.array(own_loadings.value, dtype=float)
    _size = (_asked**2).sum(axis=1)
    too_big = ", ".join(f"x{i + 1}" for i in np.flatnonzero(_size > 1 + 1e-9))
    own_used = _asked / np.sqrt(np.maximum(_size, 1))[:, None]
    own_noise = (1 - (own_used**2).sum(axis=1)).clip(0)
    own_each_variable = variance_bars(
        {"F1": own_used[:, 0] ** 2, "F2": own_used[:, 1] ** 2, "noise": own_noise}
    )
    return own_each_variable, own_noise, own_used, too_big


@app.cell
def _(SHARED, heatmap, own_used):
    own_shared = own_used @ own_used.T
    own_from_factors = heatmap(own_shared, SHARED)
    return own_from_factors, own_shared


@app.cell
def _(NOISE, heatmap, np, own_noise):
    own_noise_matrix = np.diag(own_noise)
    own_from_noise = heatmap(own_noise_matrix, NOISE)
    return own_from_noise, own_noise_matrix


@app.cell
def _(BOTH, heatmap, own_noise_matrix, own_shared):
    own_correlation = own_shared + own_noise_matrix
    own_correlation_matrix = heatmap(own_correlation, BOTH)
    return own_correlation, own_correlation_matrix


@app.cell
def _(eigenvalue_bars, np, own_correlation):
    own_eigenvalues = np.linalg.eigvalsh(own_correlation)[::-1]
    own_eigenvalues_chart = eigenvalue_bars(own_eigenvalues)
    return own_eigenvalues, own_eigenvalues_chart


@app.cell
def _(mo, own_used):
    own_explained = (own_used**2).sum()
    own_squared_loadings = mo.stat(f"{own_explained:.2f}", label="total")
    return own_explained, own_squared_loadings


@app.cell
def _(mo, own_eigenvalues, own_explained):
    own_gap = mo.stat(f"{own_eigenvalues[:2].sum() - own_explained:z.2f}", label="gap")
    return (own_gap,)


@app.cell(hide_code=True)
def _(alt):
    # How the boxes are drawn. Nothing below affects the numbers.
    SHARED, SECOND, NOISE, BOTH = "#257de0", "#00b894", "#f47230", "#9887ef"
    BELOW_ZERO = "#ec4647"
    part_colors = {"factor": SHARED, "F1": SHARED, "F2": SECOND, "noise": NOISE}
    no_menu = {"embedOptions": {"actions": False}}

    def variance_bars(parts):
        rows = [
            {"variable": f"x{i + 1}", "part": part, "order": k, "variance": float(v)}
            for k, (part, values) in enumerate(parts.items())
            for i, v in enumerate(values)
        ]
        return (
            alt.Chart(alt.Data(values=rows), width=140, height=120, usermeta=no_menu)
            .mark_bar()
            .encode(
                x=alt.X("variable:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("variance:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "part:N",
                    scale=alt.Scale(domain=list(parts), range=[part_colors[p] for p in parts]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                order="order:Q",
                tooltip=["variable:N", "part:N", alt.Tooltip("variance:Q", format=".4f")],
            )
        )

    def heatmap(matrix, color, col="x"):
        n, m = matrix.shape
        rows = [
            {"row": f"x{i + 1}", "col": f"{col}{j + 1}", "value": float(matrix[i, j])}
            for i in range(n)
            for j in range(m)
        ]
        base = alt.Chart(alt.Data(values=rows), width=135 if m == n else 32 * m, height=135).encode(
            x=alt.X("col:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("row:N", sort=None, title=None),
            tooltip=["row:N", "col:N", alt.Tooltip("value:Q", format=".4f")],
        )
        shade = alt.Scale(
            domain=[-1, 0, 1], range=[BELOW_ZERO, "#ffffff", color], interpolate="rgb"
        )
        cells = base.mark_rect().encode(color=alt.Color("value:Q", scale=shade, legend=None))
        numbers = base.mark_text(color="#191919", fontSize=min(10 if matrix.min() >= 0 else 8.5, 64 / n)).encode(
            text=alt.Text("value:Q", format=".2f")
        )
        # past 7 variables the numbers are too small to read; hover instead
        chart = cells + numbers if n <= 7 else alt.layer(cells)
        return chart.properties(usermeta=no_menu)

    def eigenvalue_bars(values):
        n = len(values)
        rows = [{"rank": i + 1, "eigenvalue": float(v)} for i, v in enumerate(values)]
        base = alt.Chart(alt.Data(values=rows), width=110, height=135).encode(
            y=alt.Y("rank:O", title=None),
            tooltip=["rank:O", alt.Tooltip("eigenvalue:Q", format=".4f")],
        )
        bars = base.mark_bar(color=BOTH).encode(
            x=alt.X("eigenvalue:Q", title=None, scale=alt.Scale(domain=[0, n]))
        )
        numbers = base.mark_text(align="left", color="gray").encode(
            x=alt.value(116), text=alt.Text("eigenvalue:Q", format=".2f")
        )
        one = alt.Chart().mark_rule(strokeDash=[4, 3], color="gray").encode(x=alt.datum(1))
        return (bars + numbers + one).properties(usermeta=no_menu)

    return BOTH, NOISE, SHARED, eigenvalue_bars, heatmap, variance_bars


@app.cell(hide_code=True)
def _(mo):
    # Tighter spacing, so the diagram fits a laptop screen.
    mo.Html("<style>.wf.wf { --wf-layer-gap: 28px }</style>")


if __name__ == "__main__":
    app.run()

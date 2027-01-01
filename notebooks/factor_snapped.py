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
    # One factor, and the noise it can't explain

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
    each_variable = variance_bars(loadings**2, noise)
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


@app.cell(hide_code=True)
def _(alt):
    # How the boxes are drawn. Nothing below affects the numbers.
    SHARED, NOISE, BOTH = "#257de0", "#f47230", "#9887ef"
    no_menu = {"embedOptions": {"actions": False}}

    def variance_bars(shared, noise):
        rows = [
            {"variable": f"x{i + 1}", "part": part, "order": k, "variance": float(v)}
            for i, pair in enumerate(zip(shared, noise))
            for k, (part, v) in enumerate(zip(["factor", "noise"], pair))
        ]
        return (
            alt.Chart(alt.Data(values=rows), width=140, height=120, usermeta=no_menu)
            .mark_bar()
            .encode(
                x=alt.X("variable:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("variance:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "part:N",
                    scale=alt.Scale(domain=["factor", "noise"], range=[SHARED, NOISE]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                order="order:Q",
                tooltip=["variable:N", "part:N", alt.Tooltip("variance:Q", format=".4f")],
            )
        )

    def heatmap(matrix, color):
        n = len(matrix)
        rows = [
            {"row": f"x{i + 1}", "col": f"x{j + 1}", "value": float(matrix[i, j])}
            for i in range(n)
            for j in range(n)
        ]
        base = alt.Chart(alt.Data(values=rows), width=135, height=135).encode(
            x=alt.X("col:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("row:N", sort=None, title=None),
            tooltip=["row:N", "col:N", alt.Tooltip("value:Q", format=".4f")],
        )
        shade = alt.Scale(domain=[0, 1], range=["#ffffff", color], interpolate="rgb")
        cells = base.mark_rect().encode(color=alt.Color("value:Q", scale=shade, legend=None))
        numbers = base.mark_text(color="#191919", fontSize=min(10, 64 / n)).encode(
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

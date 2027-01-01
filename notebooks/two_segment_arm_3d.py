# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=6.0",
#     "anywidget>=0.9",
#     "marimo",
#     "numpy>=2.0",
#     "traitlets>=5.14",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Recovering a 3D swing from flat dots")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Recovering a 3D swing from flat dots

    This is the arm from `two_segment_arm.py`, now moving in 3D. One camera films it, and a picture is flat:
    every dot keeps its place left to right and up and down, and loses how near or far it was.

    **How much of the 3D motion can the flat dots give back?**
    """)


@app.cell(hide_code=True)
def _(small):
    small


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## First, make a 3D recording

    Pick a frame on the track, then drag the elbow or the hand. The first picture sets left, right, up and down.
    The one from above sets near and far. Each segment keeps its length, so the third direction follows by itself.

    The third picture shows the same arm in 3D: **drag it to turn it**. On the wall behind the arm hangs the flat picture that the camera takes.
    """)


@app.cell(hide_code=True)
def _(draw):
    draw


@app.cell(hide_code=True)
def _(mo, noise, save_recording, take):
    mo.vstack(
        [
            mo.hstack([noise, take], justify="start", gap=2, wrap=True),
            mo.md("<small>Each recording number is the same motion filmed again, with new noise.</small>"),
            save_recording,
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The 3D motion, recreated from the flat dots

    Your motion is gray, and the recreated one is blue. The model gets the flat dots and the two lengths, nothing else.
    **Drag the picture to turn it.** The pale blue arms are the other answers, and all four land on the same spots on the wall.
    Press **Camera's view** and they melt into one.
    """)


@app.cell(hide_code=True)
def _(answers, mo, second_camera, which):
    mo.vstack(
        [
            second_camera,
            which
            if len(answers) > 1
            else mo.md("Two cameras leave one answer. The second one looks down from above, with the same noise."),
        ]
    )


@app.cell(hide_code=True)
def _(look_around):
    look_around


@app.cell(hide_code=True)
def _(answers, cost_of, mo, off_by, picked, truth, views, noise, accel):
    _rows = []
    for _i, _way in enumerate(answers):
        _miss, _jerk = cost_of(_way, views, noise.value, accel.value)
        _seen, _depth = off_by(_way, truth)
        _name = f"**answer {_i + 1}**, on show" if _i == picked else f"answer {_i + 1}"
        _rows.append(f"| {_name} | {_miss + _jerk:.1f} | {_seen:.1f} cm | {_depth:.1f} cm |")
    mo.vstack(
        [
            mo.md(
                "How far the recreated hand typically is from yours:\n\n"
                "| | total cost, lowest wins | off in the picture | off toward or away from the camera |\n"
                "|:---|---:|---:|---:|\n" + "\n".join(_rows)
            ),
            mo.md("<small>Only the first number is known to the model. The other two need your drawing.</small>"),
        ]
    )


@app.cell(hide_code=True, expand_output=True)
def _(answers, depth_chart, picked, truth):
    depth_chart(truth, answers, picked)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Three things to work out

    Each one has my answer folded under it. Decide on yours first. They describe the swing it starts with.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("**1.** Turn the noise down to 0.5 cm. Does the model now find out which answer is yours?"),
            mo.accordion(
                {
                    "My answer": mo.md(
                        """
                        **No.** The costs stay equal to the last digit. A segment that leans 40° toward the camera and one that
                        leans 40° away look exactly alike: same place, same length in the picture. Two segments with two choices
                        each make four motions, and every one of them fits the dots equally well and moves equally smoothly.
                        So this isn't noise, and better dots can't cure it.
                        """
                    )
                }
            ),
            mo.md(
                "**2.** Pick the answer closest to yours, and put the noise back to 3 cm. "
                "In the last chart, when is its depth least sure: when a segment points at the camera, or when it lies flat in the picture?"
            ),
            mo.accordion(
                {
                    "My answer": mo.md(
                        """
                        **When it lies flat.** The model reads the lean from how short a segment looks. Near flat, the length hardly
                        changes: a 30 cm segment that leans 15° still looks 29 cm long, and that missing centimeter drowns in 3 cm of noise.

                        Flat is also where the two choices meet. A segment that reaches flat may pass through to the other side or turn
                        back, and both look alike. Only the smoothness has an opinion there, and it can be wrong. Try some
                        recording numbers with the noise at 6 cm: often none of the four is yours the whole way.
                        """
                    )
                }
            ),
            mo.md("**3.** Tick the second camera. What does it add that more frames from the first one can't?"),
            mo.accordion(
                {
                    "My answer": mo.md(
                        """
                        **The lost direction itself.** The second camera sees near and far directly, so the four answers become one,
                        and the depth is about as good as the rest. More frames from one camera only blur the noise away.
                        """
                    )
                }
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How the model does it

    The same two beliefs as in the flat notebook: the dots are roughly right, and the arm doesn't turn abruptly.

    $$\begin{aligned} \text{cost} = \;& \sum_{\text{dots}} \left(\frac{\text{miss in the picture}}{\text{noise}}\right)^2 \\ &+ \sum_{\text{segments, frames}} \left(\frac{\text{change in turning}}{\text{expected change}}\right)^2 \end{aligned}$$

    1. **Flatten:** a guessed 3D motion becomes flat dots by dropping the depth. That's the whole camera.
    2. **Improve:** turn both segments a little at every frame, all 60 together, until the cost stops falling.
    3. **Try the other side:** wherever a segment lies nearly flat, send it out on the other side and improve again. Keep whichever costs less.
    4. **Mirror:** flip the lean of either segment for three more motions at the very same cost.

    With only one video, something else has to choose between the four: which way a joint can bend, what the body could
    have done, or the faint clue that near things look bigger. This camera is far away, so that last clue is left out.
    """)


@app.cell(hide_code=True)
def _(accel, mo):
    mo.vstack([accel, mo.md("<small>Left trusts the smooth motion, right trusts the dots.</small>")])


@app.cell
def _(np):
    UPPER, FORE = 30.0, 25.0  # segment lengths in cm, known and fixed

    def place(way):
        """Directions of the two segments (x right, y up, z toward the camera) -> elbow and hand in 3D, in cm."""
        elbow = UPPER * way[..., 0, :]
        hand = elbow + FORE * way[..., 1, :]
        return np.stack([elbow, hand], axis=-2)

    FRONT, ABOVE = [0, 1], [0, 2]  # the two coordinates each camera keeps

    def flatten(way, camera):
        return place(way)[..., camera]

    return ABOVE, FORE, FRONT, UPPER, flatten, place


@app.cell
def _(DT, flatten, np):
    def turning_change(way):
        """How much each segment's turning changes at each frame. Steady turning gives zero."""
        before, here, after = way[:-2], way[1:-1], way[2:]
        change = before - 2 * here + after
        return (change - (change * here).sum(-1, keepdims=True) * here) / DT**2

    def cost_of(way, views, noise, accel):
        """The two sides of the scales: the dots, and the smoothness."""
        miss = sum(((flatten(way, camera) - dots) ** 2).sum() for camera, dots in views) / noise**2
        return miss, (turning_change(way) ** 2).sum() / accel**2

    return (cost_of,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    Below is the plumbing: the search, the motion and its noise, the chart and the two widgets.
    None of it is needed to follow the ideas.
    """)


@app.cell
def _():
    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets

    return alt, anywidget, mo, np, traitlets


@app.cell
def _(DT, FORE, UPPER, cost_of, flatten, np, unit):
    def improve(way, views, noise, accel, rounds=60):
        """Turn the segments until the cost stops falling. Returns the motion and its cost."""
        n = len(way)
        t = np.arange(n)
        mid = t[1:-1]
        smooth = 1 / (DT**2 * accel)
        cost = sum(cost_of(way, views, noise, accel))
        brake = 1e-3
        for _ in range(rounds):
            # each segment can turn in two directions, both square to itself
            spare = np.where(abs(way[..., 2:]) < 0.8, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
            one = unit(np.cross(spare, way))
            turns = np.stack([one, np.cross(way, one)], axis=-1)

            slopes, gaps = [], []
            for camera, dots in views:
                slope = np.zeros((n, 2, 2, n, 2, 2))  # frame, dot, x or y; frame, segment, direction
                slope[t, 0, :, t, 0] = slope[t, 1, :, t, 0] = UPPER * turns[:, 0, camera] / noise
                slope[t, 1, :, t, 1] = FORE * turns[:, 1, camera] / noise
                slopes.append(slope.reshape(-1, 4 * n))
                gaps.append(((dots - flatten(way, camera)) / noise).ravel())
            slope = np.zeros((n - 2, 2, 2, n, 2, 2))
            for k in range(2):
                here = turns[1:-1, k].transpose(0, 2, 1)
                slope[mid - 1, k, :, mid - 1, k] = here @ turns[:-2, k]
                slope[mid - 1, k, :, mid + 1, k] = here @ turns[2:, k]
                along = (way[1:-1, k] * (way[:-2, k] + way[2:, k])).sum(-1)
                slope[mid - 1, k, :, mid, k] = -along[:, None, None] * np.eye(2)
            change = way[:-2] - 2 * way[1:-1] + way[2:]
            slopes.append(smooth * slope.reshape(-1, 4 * n))
            gaps.append(-smooth * np.einsum("tkia,tki->tka", turns[1:-1], change).ravel())

            slopes, gaps = np.concatenate(slopes), np.concatenate(gaps)
            stiffness, pull = slopes.T @ slopes, slopes.T @ gaps
            while True:  # take a shorter step for as long as the step makes things worse
                step = np.linalg.solve(stiffness + brake * np.diag(np.diag(stiffness) + 1e-9), pull)
                new = unit(way + np.einsum("tkia,tka->tki", turns, step.reshape(n, 2, 2)))
                new_cost = sum(cost_of(new, views, noise, accel))
                if new_cost <= cost or brake > 1e9:
                    break
                brake *= 5
            if new_cost > cost:
                break
            gain, way, cost, brake = cost - new_cost, new, new_cost, max(brake / 5, 1e-9)
            if gain < 1e-5:
                break
        return way, cost

    return (improve,)


@app.cell
def _(DT, FORE, UPPER, np, unit):
    def first_guess(views, noise, accel):
        """Smooth the dots, read each segment's lean from its length, and choose sides for the smoothest path."""
        dots = views[0][1]
        n = len(dots)
        bend = np.diff(np.eye(n), 2, axis=0) / (DT**2 * accel)

        def smooth(seen, trust):
            return np.linalg.solve(trust * np.eye(n) + bend.T @ bend, trust * seen)

        way = np.zeros((n, 2, 3))
        for k, (length, joint, root) in enumerate([(UPPER, 0, None), (FORE, 1, 0)]):
            seen = lambda d: (d[:, joint] - (0 if root is None else d[:, root])) / length
            trust = (length / noise) ** 2 / (k + 1)
            flat = smooth(seen(dots), trust)
            if len(views) > 1:  # the second camera shows the depth
                way[:, k] = np.column_stack([flat, smooth(seen(views[1][1])[:, 1:], trust)])
                continue
            flat = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1)
            lean = np.sqrt(np.maximum(1 - (flat**2).sum(1), 0))
            near, far = np.column_stack([flat, lean]), np.column_stack([flat, -lean])
            way[:, k] = smoothest([near, far])
        return unit(way)

    def smoothest(sides):
        """At each frame take one of two directions, so that the turning changes as little as possible in all."""
        n = len(sides[0])
        cost, back = np.zeros((2, 2)), []  # the cheapest way to arrive with the last two choices being (b, c)
        for t in range(2, n):
            total = np.zeros((2, 2, 2))
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        here = sides[b][t - 1]
                        change = sides[a][t - 2] - 2 * here + sides[c][t]
                        total[a, b, c] = cost[a, b] + change @ change - (change @ here) ** 2
            back.append(total.argmin(0))
            cost = total.min(0)
        b, c = np.unravel_index(cost.argmin(), (2, 2))
        path = [c, b]
        for came in reversed(back):
            b, c = came[b, c], b
            path.append(b)
        return np.array([sides[s][t] for t, s in enumerate(reversed(path))])

    return (first_guess,)


@app.cell
def _(first_guess, improve, np):
    def recreate(views, noise, accel):
        """Every motion with the lowest cost: four with one camera, one with two."""
        way, cost = improve(first_guess(views, noise, accel), views, noise, accel)
        if len(views) > 1:
            return [way]

        # a segment that comes out of a flat moment on the other side may fit better
        tried, tries = set(), 0
        again = True
        while again and tries < 12:
            again = False
            for k, t in flat_moments(way):
                if (k, t // 3, round(cost, 1)) in tried or tries >= 12:
                    continue
                tried.add((k, t // 3, round(cost, 1)))
                tries += 1
                other = way.copy()
                other[t + 1 :, k, 2] *= -1
                other, other_cost = improve(other, views, noise, accel, rounds=12)
                if other_cost < cost - 1e-3:
                    way, cost = improve(other, views, noise, accel)
                    again = True
                    break

        if way[0, 0, 2] < 0:  # always list them in the same order
            way = way * [[1, 1, -1], [1, 1, 1]]
        if way[0, 1, 2] < 0:
            way = way * [[1, 1, 1], [1, 1, -1]]
        return [way * np.array([[1, 1, a], [1, 1, b]]) for a in (1, -1) for b in (1, -1)]

    def flat_moments(way):
        for k in range(2):
            lean = abs(way[:, k, 2])
            for t in range(1, len(lean) - 1):
                if lean[t] <= lean[t - 1] and lean[t] < lean[t + 1] and lean[t] < 0.6:
                    yield k, t

    return (recreate,)


@app.cell
def _(np):
    def unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    return (unit,)


@app.cell
def _(np, unit):
    def motion_from(poses, frames):
        """A smooth way through the poses. Each is a frame, then the directions of the upper arm and the forearm."""
        poses = np.array(poses, dtype=float)
        at, aim = poses[:, 0], poses[:, 1:]
        gap = np.diff(at)[:, None]
        climb = np.diff(aim, axis=0) / gap
        before, after = climb[:-1], climb[1:]
        same_way = before * after > 0
        between = np.where(same_way, 2 * before * after / np.where(same_way, before + after, 1), 0)
        speed = np.concatenate([climb[:1], between, climb[-1:]])

        t = np.arange(frames)
        k = np.clip(np.searchsorted(at, t, side="right") - 1, 0, len(at) - 2)  # the pose before each frame
        u = ((t - at[k]) / gap[k, 0])[:, None]
        way = (
            aim[k] * (1 + 2 * u) * (1 - u) ** 2
            + gap[k] * speed[k] * u * (1 - u) ** 2
            + aim[k + 1] * u**2 * (3 - 2 * u)
            + gap[k] * speed[k + 1] * u**2 * (u - 1)
        )
        # the tiny push keeps a segment from vanishing halfway between two opposite directions
        return unit(way.reshape(-1, 2, 3) + 1e-4 * np.array([0, 1, 2]))

    return (motion_from,)


@app.cell
def _(draw, motion_from):
    DT, FRAMES = 1 / 30, 60
    truth = motion_from(draw.value["poses"], FRAMES)  # the motion drawn at the top
    return DT, FRAMES, truth


@app.cell
def _(ABOVE, FRAMES, FRONT, flatten, noise, np, second_camera, take, truth):
    _rng = np.random.default_rng(take.value)
    _seen = [(camera, flatten(truth, camera) + _rng.normal(0, noise.value, (FRAMES, 2, 2))) for camera in (FRONT, ABOVE)]
    views = _seen if second_camera.value else _seen[:1]  # what the model gets
    return (views,)


@app.cell
def _(accel, noise, recreate, views):
    answers = recreate(views, noise.value, accel.value)
    return (answers,)


@app.cell
def _(answers, which):
    picked = int(which.value[-1]) - 1 if len(answers) > 1 else 0
    return (picked,)


@app.cell
def _(np, place):
    def off_by(way, truth):
        """How far the hand typically is from the truth, in cm: in the picture, and toward the camera."""
        gap = (place(way) - place(truth))[:, 1]
        return np.sqrt((gap[:, :2] ** 2).sum(1).mean()), np.sqrt((gap[:, 2] ** 2).mean())

    return (off_by,)


@app.cell(hide_code=True)
def _(draw, views):
    # show the dots in the drawing, with the poses they were filmed from
    draw.widget.recording = {"poses": draw.value["poses"], "dots": [dots.round(1).tolist() for _, dots in views]}


@app.cell(hide_code=True)
def _(answers, look_around, picked, place, truth, views):
    _arms = [("drawn", truth)] + [("other", way) for i, way in enumerate(answers) if i != picked] + [("picked", answers[picked])]
    look_around.widget.dots = [dots.round(1).tolist() for _, dots in views]
    look_around.widget.arms = [{"kind": kind, "way": place(way).round(2).tolist()} for kind, way in _arms]


@app.cell(hide_code=True)
def _(DT, FRAMES, mo, np, place, truth, views):
    _names = ["frame", "seconds", "seen_elbow_x_cm", "seen_elbow_y_cm", "seen_hand_x_cm", "seen_hand_y_cm"]
    if len(views) > 1:
        _names += ["above_elbow_x_cm", "above_elbow_z_cm", "above_hand_x_cm", "above_hand_z_cm"]
    _names += [f"true_{joint}_{axis}_cm" for joint in ("elbow", "hand") for axis in "xyz"]
    _t = np.arange(FRAMES)
    _table = np.column_stack([_t, _t * DT, *[dots.reshape(FRAMES, -1) for _, dots in views], place(truth).reshape(FRAMES, -1)])
    _rows = [f"{int(row[0])}," + ",".join(f"{x:.3f}" for x in row[1:]) for row in _table]
    save_recording = mo.download(
        "\n".join([",".join(_names), *_rows]).encode(),
        filename="arm_3d_recording.csv",
        mimetype="text/csv",
        label="Download the data",
    )
    return (save_recording,)


@app.cell(hide_code=True)
def _(mo):
    noise = mo.ui.slider(0.5, 6, step=0.5, value=3, label="noise in the dots, cm", show_value=True)
    take = mo.ui.slider(1, 50, step=1, value=1, label="recording number", show_value=True)
    accel = mo.ui.slider(steps=[5, 10, 20, 40, 80, 160], value=20, label="expected change in turning, rad/s²", show_value=True)
    second_camera = mo.ui.checkbox(label="add a second camera, looking down from above")
    which = mo.ui.radio([f"answer {i}" for i in (1, 2, 3, 4)], value="answer 1", inline=True, label="show")
    small = mo.ui.checkbox(label="small charts, for a phone")
    return accel, noise, second_camera, small, take, which


@app.cell(hide_code=True)
def _(alt, place, small):
    def depth_chart(truth, answers, picked):
        """How near the elbow and the hand are to the camera, over time."""
        names = ["drawn", "recreated"] + (["the other answers"] if len(answers) > 1 else [])
        color = alt.Color(
            "who:N",
            scale=alt.Scale(domain=names, range=["#a0a0a0", "#257de0", "#a8cbf3"][: len(names)]),
            legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=4, symbolOpacity=1, labelLimit=0, columns=1 if small.value else 0),
        )
        lines = [("drawn", truth, 7, 0.5)]
        lines += [("the other answers", way, 1.5, 1) for i, way in enumerate(answers) if i != picked]
        lines += [("recreated", answers[picked], 2, 1)]
        panels = []
        for j, joint in enumerate(["elbow", "hand"]):
            layers = []
            for who, way, width, opacity in lines:
                rows = [{"frame": t, "depth": round(float(z), 2), "who": who} for t, z in enumerate(place(way)[:, j, 2])]
                layers.append(
                    alt.Chart(alt.Data(values=rows))
                    .mark_line(strokeWidth=width, opacity=opacity)
                    .encode(
                        x=alt.X("frame:Q", title="frame", scale=alt.Scale(domain=[0, 59]), axis=alt.Axis(grid=False)),
                        y=alt.Y("depth:Q", title=f"{joint}, cm toward camera", scale=alt.Scale(domain=[-60, 60]), axis=alt.Axis(tickCount=5)),
                        color=color,
                        tooltip=["who:N", "frame:Q", "depth:Q"],
                    )
                )
            panels.append(alt.layer(*layers).properties(width=205 if small.value else 560, height=150))
        return alt.vconcat(*panels, spacing=8).properties(usermeta={"embedOptions": {"actions": False}})

    return (depth_chart,)


@app.cell(hide_code=True)
def _(DrawMotion, LookAround, mo):
    draw = mo.ui.anywidget(DrawMotion())
    look_around = mo.ui.anywidget(LookAround())
    return draw, look_around


@app.cell(hide_code=True)
def _(np):
    def aim(turn, lean):
        """A direction: its angle in the picture, and how far it leans toward the camera, in degrees."""
        turn, lean = np.radians(turn), np.radians(lean)
        return [round(float(a), 3) for a in (np.cos(turn) * np.cos(lean), np.sin(turn) * np.cos(lean), np.sin(lean))]

    # the swing it starts with: the frame, then the upper arm and the forearm
    SWING = [
        [0, *aim(-100, -20), *aim(-50, -35)],
        [18, *aim(-165, -40), *aim(-80, -55)],
        [32, *aim(-80, 10), *aim(-130, -20)],
        [42, *aim(-30, 45), *aim(-20, 50)],
        [59, *aim(40, 35), *aim(110, 60)],
    ]
    return (SWING,)


@app.cell(hide_code=True)
def _(ARM_CSS, SWING, anywidget, traitlets):
    class DrawMotion(anywidget.AnyWidget):
        """Draws a 3D motion as a few poses, and shows the flat dots that the camera saw."""

        poses = traitlets.List(SWING).tag(sync=True)
        swing = traitlets.List(SWING).tag(sync=True)
        recording = traitlets.Dict({}).tag(sync=True)
        _css = ARM_CSS
        _esm = r"""
        const UPPER = 30, FORE = 25, LAST = 59, GAP = 2;
        const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
        const unit = (v) => { const r = Math.hypot(...v) || 1; return v.map((a) => a / r); };

        // the smooth curve through the poses; motion_from does the same in Python
        function at(poses, frame) {
          const n = poses.length;
          let k = 0;
          while (k < n - 2 && frame >= poses[k + 1][0]) k++;
          const climb = (i, j) => (poses[i + 1][j] - poses[i][j]) / (poses[i + 1][0] - poses[i][0]);
          const slope = (i, j) => {
            if (i === 0) return climb(0, j);
            if (i === n - 1) return climb(n - 2, j);
            const a = climb(i - 1, j), b = climb(i, j);
            return a * b > 0 ? (2 * a * b) / (a + b) : 0;
          };
          const h = poses[k + 1][0] - poses[k][0], u = (frame - poses[k][0]) / h;
          const v = [1, 2, 3, 4, 5, 6].map((j) =>
            poses[k][j] * (1 + 2 * u) * (1 - u) ** 2 + h * slope(k, j) * u * (1 - u) ** 2 +
            poses[k + 1][j] * u * u * (3 - 2 * u) + h * slope(k + 1, j) * u * u * (u - 1) + 1e-4 * ((j + 2) % 3));
          return [...unit(v.slice(0, 3)), ...unit(v.slice(3))];
        }

        // two directions -> where the elbow and the hand are
        function place(d) {
          const elbow = d.slice(0, 3).map((a) => UPPER * a);
          return [elbow, elbow.map((a, i) => a + FORE * d[3 + i])];
        }

        function el(tag, attrs, parent, text) {
          const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
          for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
          if (text !== undefined) node.textContent = text;
          if (parent) parent.appendChild(node);
          return node;
        }

        function makeBar(root) {
          const bar = root.appendChild(document.createElement("div"));
          bar.className = "bar";
          return (text, action) => {
            const b = bar.appendChild(document.createElement("button"));
            b.textContent = text;
            b.type = "button";
            b.onclick = action;
            return b;
          };
        }

        // a track of frames to click, drag or step through with the arrow keys
        function makeTrack(root, go) {
          const svg = el("svg", { viewBox: "0 0 600 34", class: "track", role: "slider", tabindex: 0, "aria-label": "frame", "aria-valuemin": 0, "aria-valuemax": LAST }, root);
          const x = (f) => 10 + (f / LAST) * 580;
          el("line", { x1: 10, x2: 590, y1: 12, y2: 12, class: "rail" }, svg);
          for (const f of [0, 10, 20, 30, 40, 50]) el("text", { x: x(f), y: 31, class: "tick", "text-anchor": "middle" }, svg, f);
          el("text", { x: 590, y: 31, class: "tick", "text-anchor": "end" }, svg, "frame");
          const marks = el("g", {}, svg);
          const now = el("line", { y1: 1, y2: 22, class: "now" }, svg);
          const frameOf = (e) => {
            const r = svg.getBoundingClientRect();
            return Math.round(clamp(((((e.clientX - r.left) / r.width) * 600 - 10) / 580) * LAST, 0, LAST));
          };
          let held = null;
          svg.onpointerdown = (e) => { e.preventDefault(); svg.focus(); svg.setPointerCapture(e.pointerId); held = e.target.dataset.k ?? "now"; if (held === "now") go(frameOf(e)); else go(null, +held); };
          svg.onpointermove = (e) => { if (held !== null) go(frameOf(e), held === "now" ? undefined : +held); };
          svg.onpointerup = svg.onpointercancel = () => { if (held !== null && held !== "now") go(null, +held, true); held = null; };
          return {
            svg, marks, x,
            show(f) { now.setAttribute("x1", x(f)); now.setAttribute("x2", x(f)); svg.setAttribute("aria-valuenow", Math.round(f)); },
          };
        }

        // plays the two seconds in real time
        function makePlayer(button, get, set) {
          let id = 0;
          const stop = () => { if (id) set(Math.round(get())); cancelAnimationFrame(id); id = 0; button.textContent = "Play"; };
          const start = () => {
            button.textContent = "Pause";
            const begun = performance.now() - (get() >= LAST ? 0 : (get() / 30) * 1000);
            const tick = (time) => {
              const f = clamp(((time - begun) / 1000) * 30, 0, LAST);
              set(f);
              if (f >= LAST) return stop();
              id = requestAnimationFrame(tick);
            };
            id = requestAnimationFrame(tick);
          };
          button.onclick = () => (id ? stop() : start());
          return stop;
        }

        // a picture of the arm in 3D that turns when you drag it. The camera's flat picture hangs on a wall behind the arm,
        // and the second camera's lies on the floor
        function makeScene(parent, { W, H, scale, yaw, climb }) {
          const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "scene", role: "group", tabindex: 0, "aria-label": "The arm in 3D. Drag, or use the arrow keys, to turn it." }, parent);
          const title = el("text", { x: W / 2, y: 12, class: "label", "text-anchor": "middle" }, svg);
          const g = el("g", { transform: `translate(${W / 2} ${H / 2 + 8})` }, svg);
          const wall = el("path", { class: "wall" }, g), ring = el("path", { class: "ring" }, g), sight = el("path", { class: "sight" }, g);
          const sign = el("text", { class: "label", "text-anchor": "middle" }, g, "camera");
          const layers = el("g", {}, g);
          el("circle", { r: 4, class: "pin" }, g);
          const BACK = -60, FLOOR = -58, EDGE = 58;
          const onWall = ([x, y]) => [x, y, BACK], onFloor = ([x, z]) => [x, FLOOR, z];

          const spot = ([x, y, z]) => {
            const a = (yaw * Math.PI) / 180, c = (climb * Math.PI) / 180;
            const near = x * Math.sin(a) + z * Math.cos(a);
            return [(x * Math.cos(a) - z * Math.sin(a)) * scale, -(y * Math.cos(c) - near * Math.sin(c)) * scale].map((v) => +v.toFixed(1));
          };
          const line = (points) => "M" + points.map(spot).join("L");
          const specks = (points) => points.map((p) => { const [x, y] = spot(p); return `M${(x - 1.6).toFixed(1)},${y}a1.6,1.6 0 1 0 3.2,0a1.6,1.6 0 1 0 -3.2,0`; }).join("");

          let arms = [], dots = [];
          function paint() {
            const rounded = [Math.round(yaw), Math.round(climb)];
            title.textContent = `Drag to turn it: ${rounded.some(Boolean) ? `${Math.abs(rounded[0])}° around, ${rounded[1]}° up` : "the camera's view"}`;
            wall.setAttribute("d", line([[-EDGE, -EDGE], [EDGE, -EDGE], [EDGE, EDGE], [-EDGE, EDGE]].map(onWall)) + "Z");
            ring.setAttribute("d", line(Array.from({ length: 61 }, (_, i) => onFloor([55 * Math.cos((i * Math.PI) / 30), 55 * Math.sin((i * Math.PI) / 30)]))));
            sight.setAttribute("d", line([[0, 0, 0], [0, 0, 60]]));
            const end = spot([0, 0, 68]);
            sign.setAttribute("x", end[0]);
            sign.setAttribute("y", end[1] + 4);
            sign.style.display = sight.style.display = Math.hypot(...spot([0, 0, 60])) > 40 ? "" : "none";
            layers.replaceChildren();
            dots.forEach((seen, v) => [0, 1].forEach((k) =>
              el("path", { d: specks(seen.map((both) => (v ? onFloor : onWall)(both[k]))), class: k ? "dot" : "dot elbow" }, layers)));
            for (const { kind, way, at, flat } of arms) {
              if (flat) { // how this arm looks in each flat picture, and the lines that lead there
                const falls = [([x, y]) => onWall([x, y]), ([x, , z]) => onFloor([x, z])].slice(0, Math.max(1, dots.length));
                for (const fall of falls) {
                  el("path", { d: line([[0, 0, 0], ...at].map(fall)), class: `shade ${kind}` }, layers);
                  for (const p of at) el("path", { d: line([p, fall(p)]), class: "sight" }, layers);
                }
              }
              el("path", { d: line(way), class: `way ${kind}` }, layers);
              el("path", { d: line([[0, 0, 0], ...at]), class: `arm ${kind}` }, layers);
            }
          }
          const look = (y, c) => { yaw = ((y + 540) % 360) - 180; climb = clamp(c, -90, 90); paint(); };
          svg.onpointerdown = (e) => {
            e.preventDefault();
            svg.focus({ preventScroll: true });
            svg.setPointerCapture(e.pointerId);
            let [x, y] = [e.clientX, e.clientY];
            svg.onpointermove = (ev) => {
              look(yaw - (ev.clientX - x) * 0.5, climb + (ev.clientY - y) * 0.5);
              [x, y] = [ev.clientX, ev.clientY];
            };
            svg.onpointerup = svg.onpointercancel = () => { svg.onpointermove = svg.onpointerup = svg.onpointercancel = null; };
          };
          svg.onkeydown = (e) => {
            const by = { ArrowLeft: [5, 0], ArrowRight: [-5, 0], ArrowUp: [0, -5], ArrowDown: [0, 5] }[e.key];
            if (!by) return;
            e.preventDefault();
            look(yaw + by[0], climb + by[1]);
          };
          return { look, show(theArms, theDots) { arms = theArms; dots = theDots; paint(); } };
        }

        function render({ model, el: root }) {
          let poses = structuredClone(model.get("poses"));
          let now = poses[Math.min(1, poses.length - 1)][0];
          root.classList.add("arm3d");
          const box = root.appendChild(document.createElement("div"));
          box.className = "panels";
          const SIZE = 300, scale = SIZE / 124, MID = SIZE / 2, TOP = 20;

          // two looks at the same arm: which coordinate goes up, and which one is left out
          const views = [
            { title: "What the camera sees", up: 1, out: 2, flip: 1 },
            { title: "From above, with the camera at the bottom", up: 2, out: 1, flip: -1 },
          ].map((view, v) => {
            const svg = el("svg", { viewBox: `0 0 ${SIZE} ${SIZE + TOP}`, class: "view", role: "group", "aria-label": view.title }, box);
            el("text", { x: MID, y: 12, class: "label", "text-anchor": "middle" }, svg, view.title);
            const g = el("g", { transform: `translate(${MID} ${MID + TOP})` }, svg);
            el("circle", { r: (UPPER + FORE) * scale, class: "reach" }, g);
            if (v === 1) el("path", { d: `M-9,${MID - 2}L0,${MID - 14}L9,${MID - 2}Z`, class: "pin" }, g);
            const spot = (p) => [p[0] * scale, -view.flip * p[view.up] * scale];
            const dots = el("g", {}, g), path = el("path", { class: "path" }, g), limb = el("path", { class: "limb" }, g);
            el("circle", { r: 5, class: "pin" }, g);
            const grips = ["elbow", "hand"].map((name) =>
              el("circle", { r: 9, class: "grip", tabindex: 0, role: "button", "aria-label": `Drag the ${name}, ${v ? "from above" : "camera's view"}` }, g));
            return { ...view, svg, g, spot, dots, path, limb, grips };
          });
          const scene = makeScene(box, { W: SIZE, H: SIZE + TOP, scale: 1.75, yaw: -40, climb: 20 });
          const caption = root.appendChild(document.createElement("div"));
          caption.className = "caption";

          const track = makeTrack(root, (frame, k, done) => {
            stop();
            if (k === undefined) now = frame;
            else if (frame === null) { now = poses[k][0]; if (done) return send(); }
            else if (k > 0 && k < poses.length - 1) now = poses[k][0] = clamp(frame, poses[k - 1][0] + GAP, poses[k + 1][0] - GAP);
            draw();
          });
          track.svg.onkeydown = (e) => {
            const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
            if (!step) return;
            e.preventDefault();
            stop();
            now = clamp(Math.round(now) + step, 0, LAST);
            draw();
          };
          const button = makeBar(root);
          const stop = makePlayer(button("Play"), () => now, (f) => { now = f; draw(); });
          const remove = button("Remove this pose", () => { const i = chosen(); if (i > 0 && i < poses.length - 1) { poses.splice(i, 1); send(); } });
          button("Start empty", () => { stop(); const still = [0.17, -0.94, 0.3, 0.5, -0.81, 0.3]; poses = [[0, ...still], [LAST, ...still]]; now = 0; send(); });
          button("Back to the swing", () => { stop(); poses = structuredClone(model.get("swing")); now = poses[1][0]; send(); });

          const chosen = () => poses.findIndex((p) => p[0] === Math.round(now));
          const tidy = (p) => [p[0], ...[...unit(p.slice(1, 4)), ...unit(p.slice(4))].map((a) => Math.round(a * 1000) / 1000)];

          // the pose at a frame: the one there, a close neighbor, or a new one on the curve
          function poseAt(frame) {
            frame = Math.round(frame);
            let i = poses.findIndex((p) => Math.abs(p[0] - frame) < GAP);
            if (i < 0) {
              i = poses.findIndex((p) => p[0] > frame);
              poses.splice(i, 0, [frame, ...at(poses, frame)]);
            }
            now = poses[i][0];
            return poses[i];
          }
          function send() {
            poses = poses.map(tidy);
            model.set("poses", structuredClone(poses));
            model.save_changes();
            draw();
          }

          function draw() {
            const d = at(poses, now), p = place(d), f = Math.round(now);
            const way = Array.from({ length: 2 * LAST + 1 }, (_, i) => place(at(poses, i / 2))[1]);
            const { poses: of, dots } = model.get("recording");
            const fresh = dots && JSON.stringify(of) === JSON.stringify(poses);
            for (const view of views) {
              const [e, h] = p.map(view.spot);
              view.limb.setAttribute("d", `M0,0L${e}L${h}`);
              [e, h].forEach((q, k) => { view.grips[k].setAttribute("cx", q[0]); view.grips[k].setAttribute("cy", q[1]); });
              view.path.setAttribute("d", "M" + way.map((q) => view.spot(q).map((a) => a.toFixed(1))).join("L"));
              view.dots.style.display = fresh ? "" : "none";
            }
            scene.show([{ kind: "mine", way, at: p, flat: true }], fresh ? dots : []);
            const lean = (z) => { const a = Math.round((Math.asin(clamp(z, -1, 1)) * 180) / Math.PI); return a ? `${Math.abs(a)}° ${a > 0 ? "toward" : "away from"} the camera` : "neither way"; };
            caption.textContent = `Frame ${f}: the upper arm leans ${lean(d[2])}, the forearm ${lean(d[5])}.`;
            track.show(now);
            const i = chosen();
            remove.disabled = !(i > 0 && i < poses.length - 1);
            track.marks.replaceChildren();
            poses.forEach((q, k) => el("circle", { cx: track.x(q[0]), cy: 12, r: 6, class: k === i ? "point on" : "point", "data-k": k }, track.marks));
          }

          function turn(pose, k, view, side, to) {
            // the two coordinates in this view follow the pointer, and the segment's length settles the third
            const from = k ? place(pose.slice(1))[0] : [0, 0, 0], long = k ? FORE : UPPER;
            let a = (to[0] - from[0]) / long, b = (to[1] - from[view.up]) / long;
            const r = Math.hypot(a, b);
            if (r > 1) { a /= r; b /= r; }
            const d = [a, 0, 0];
            d[view.up] = b;
            d[view.out] = side * Math.sqrt(Math.max(0, 1 - a * a - b * b));
            d.forEach((v, j) => { pose[1 + 3 * k + j] = v; });
          }
          views.forEach((view) => view.grips.forEach((grip, k) => {
            grip.onpointerdown = (e) => {
              e.preventDefault();
              stop();
              grip.setPointerCapture(e.pointerId);
              const side = at(poses, now)[3 * k + view.out] < 0 ? -1 : 1;
              let pose;
              grip.onpointermove = (ev) => {
                pose ??= poseAt(now);
                const r = view.svg.getBoundingClientRect(), s = SIZE / r.width;
                turn(pose, k, view, side, [((ev.clientX - r.left) * s - MID) / scale, (-view.flip * ((ev.clientY - r.top) * s - MID - TOP)) / scale]);
                draw();
              };
              grip.onpointerup = grip.onpointercancel = () => { grip.onpointermove = grip.onpointerup = grip.onpointercancel = null; if (pose) send(); };
            };
            grip.onkeydown = (e) => {
              const by = { ArrowUp: [0, 2], ArrowDown: [0, -2], ArrowRight: [2, 0], ArrowLeft: [-2, 0] }[e.key];
              if (!by) return;
              e.preventDefault();
              stop();
              const side = at(poses, now)[3 * k + view.out] < 0 ? -1 : 1, pose = poseAt(now), p = place(pose.slice(1))[k];
              turn(pose, k, view, side, [p[0] + by[0], p[view.up] + view.flip * by[1]]);
              send();
            };
          }));

          function drawDots() {
            const { dots = [] } = model.get("recording");
            views.forEach((view, v) => {
              view.dots.replaceChildren();
              for (const both of dots[v] ?? []) both.forEach((d, k) =>
                el("circle", { cx: d[0] * scale, cy: -view.flip * d[1] * scale, r: 2, class: k ? "dot" : "dot elbow" }, view.dots));
            });
            draw();
          }
          model.on("change:recording", drawDots);
          drawDots();
          return () => { stop(); model.off("change:recording", drawDots); };
        }
        export default { render };
        """

    return (DrawMotion,)


@app.cell(hide_code=True)
def _(ARM_CSS, anywidget, traitlets):
    class LookAround(anywidget.AnyWidget):
        """Shows several arms in 3D, from any side."""

        dots = traitlets.List([]).tag(sync=True)
        arms = traitlets.List([]).tag(sync=True)
        _css = ARM_CSS
        _esm = r"""
        const UPPER = 30, FORE = 25, LAST = 59, GAP = 2;
        const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
        const unit = (v) => { const r = Math.hypot(...v) || 1; return v.map((a) => a / r); };

        // the smooth curve through the poses; motion_from does the same in Python
        function at(poses, frame) {
          const n = poses.length;
          let k = 0;
          while (k < n - 2 && frame >= poses[k + 1][0]) k++;
          const climb = (i, j) => (poses[i + 1][j] - poses[i][j]) / (poses[i + 1][0] - poses[i][0]);
          const slope = (i, j) => {
            if (i === 0) return climb(0, j);
            if (i === n - 1) return climb(n - 2, j);
            const a = climb(i - 1, j), b = climb(i, j);
            return a * b > 0 ? (2 * a * b) / (a + b) : 0;
          };
          const h = poses[k + 1][0] - poses[k][0], u = (frame - poses[k][0]) / h;
          const v = [1, 2, 3, 4, 5, 6].map((j) =>
            poses[k][j] * (1 + 2 * u) * (1 - u) ** 2 + h * slope(k, j) * u * (1 - u) ** 2 +
            poses[k + 1][j] * u * u * (3 - 2 * u) + h * slope(k + 1, j) * u * u * (u - 1) + 1e-4 * ((j + 2) % 3));
          return [...unit(v.slice(0, 3)), ...unit(v.slice(3))];
        }

        // two directions -> where the elbow and the hand are
        function place(d) {
          const elbow = d.slice(0, 3).map((a) => UPPER * a);
          return [elbow, elbow.map((a, i) => a + FORE * d[3 + i])];
        }

        function el(tag, attrs, parent, text) {
          const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
          for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
          if (text !== undefined) node.textContent = text;
          if (parent) parent.appendChild(node);
          return node;
        }

        function makeBar(root) {
          const bar = root.appendChild(document.createElement("div"));
          bar.className = "bar";
          return (text, action) => {
            const b = bar.appendChild(document.createElement("button"));
            b.textContent = text;
            b.type = "button";
            b.onclick = action;
            return b;
          };
        }

        // a track of frames to click, drag or step through with the arrow keys
        function makeTrack(root, go) {
          const svg = el("svg", { viewBox: "0 0 600 34", class: "track", role: "slider", tabindex: 0, "aria-label": "frame", "aria-valuemin": 0, "aria-valuemax": LAST }, root);
          const x = (f) => 10 + (f / LAST) * 580;
          el("line", { x1: 10, x2: 590, y1: 12, y2: 12, class: "rail" }, svg);
          for (const f of [0, 10, 20, 30, 40, 50]) el("text", { x: x(f), y: 31, class: "tick", "text-anchor": "middle" }, svg, f);
          el("text", { x: 590, y: 31, class: "tick", "text-anchor": "end" }, svg, "frame");
          const marks = el("g", {}, svg);
          const now = el("line", { y1: 1, y2: 22, class: "now" }, svg);
          const frameOf = (e) => {
            const r = svg.getBoundingClientRect();
            return Math.round(clamp(((((e.clientX - r.left) / r.width) * 600 - 10) / 580) * LAST, 0, LAST));
          };
          let held = null;
          svg.onpointerdown = (e) => { e.preventDefault(); svg.focus(); svg.setPointerCapture(e.pointerId); held = e.target.dataset.k ?? "now"; if (held === "now") go(frameOf(e)); else go(null, +held); };
          svg.onpointermove = (e) => { if (held !== null) go(frameOf(e), held === "now" ? undefined : +held); };
          svg.onpointerup = svg.onpointercancel = () => { if (held !== null && held !== "now") go(null, +held, true); held = null; };
          return {
            svg, marks, x,
            show(f) { now.setAttribute("x1", x(f)); now.setAttribute("x2", x(f)); svg.setAttribute("aria-valuenow", Math.round(f)); },
          };
        }

        // plays the two seconds in real time
        function makePlayer(button, get, set) {
          let id = 0;
          const stop = () => { if (id) set(Math.round(get())); cancelAnimationFrame(id); id = 0; button.textContent = "Play"; };
          const start = () => {
            button.textContent = "Pause";
            const begun = performance.now() - (get() >= LAST ? 0 : (get() / 30) * 1000);
            const tick = (time) => {
              const f = clamp(((time - begun) / 1000) * 30, 0, LAST);
              set(f);
              if (f >= LAST) return stop();
              id = requestAnimationFrame(tick);
            };
            id = requestAnimationFrame(tick);
          };
          button.onclick = () => (id ? stop() : start());
          return stop;
        }

        // a picture of the arm in 3D that turns when you drag it. The camera's flat picture hangs on a wall behind the arm,
        // and the second camera's lies on the floor
        function makeScene(parent, { W, H, scale, yaw, climb }) {
          const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "scene", role: "group", tabindex: 0, "aria-label": "The arm in 3D. Drag, or use the arrow keys, to turn it." }, parent);
          const title = el("text", { x: W / 2, y: 12, class: "label", "text-anchor": "middle" }, svg);
          const g = el("g", { transform: `translate(${W / 2} ${H / 2 + 8})` }, svg);
          const wall = el("path", { class: "wall" }, g), ring = el("path", { class: "ring" }, g), sight = el("path", { class: "sight" }, g);
          const sign = el("text", { class: "label", "text-anchor": "middle" }, g, "camera");
          const layers = el("g", {}, g);
          el("circle", { r: 4, class: "pin" }, g);
          const BACK = -60, FLOOR = -58, EDGE = 58;
          const onWall = ([x, y]) => [x, y, BACK], onFloor = ([x, z]) => [x, FLOOR, z];

          const spot = ([x, y, z]) => {
            const a = (yaw * Math.PI) / 180, c = (climb * Math.PI) / 180;
            const near = x * Math.sin(a) + z * Math.cos(a);
            return [(x * Math.cos(a) - z * Math.sin(a)) * scale, -(y * Math.cos(c) - near * Math.sin(c)) * scale].map((v) => +v.toFixed(1));
          };
          const line = (points) => "M" + points.map(spot).join("L");
          const specks = (points) => points.map((p) => { const [x, y] = spot(p); return `M${(x - 1.6).toFixed(1)},${y}a1.6,1.6 0 1 0 3.2,0a1.6,1.6 0 1 0 -3.2,0`; }).join("");

          let arms = [], dots = [];
          function paint() {
            const rounded = [Math.round(yaw), Math.round(climb)];
            title.textContent = `Drag to turn it: ${rounded.some(Boolean) ? `${Math.abs(rounded[0])}° around, ${rounded[1]}° up` : "the camera's view"}`;
            wall.setAttribute("d", line([[-EDGE, -EDGE], [EDGE, -EDGE], [EDGE, EDGE], [-EDGE, EDGE]].map(onWall)) + "Z");
            ring.setAttribute("d", line(Array.from({ length: 61 }, (_, i) => onFloor([55 * Math.cos((i * Math.PI) / 30), 55 * Math.sin((i * Math.PI) / 30)]))));
            sight.setAttribute("d", line([[0, 0, 0], [0, 0, 60]]));
            const end = spot([0, 0, 68]);
            sign.setAttribute("x", end[0]);
            sign.setAttribute("y", end[1] + 4);
            sign.style.display = sight.style.display = Math.hypot(...spot([0, 0, 60])) > 40 ? "" : "none";
            layers.replaceChildren();
            dots.forEach((seen, v) => [0, 1].forEach((k) =>
              el("path", { d: specks(seen.map((both) => (v ? onFloor : onWall)(both[k]))), class: k ? "dot" : "dot elbow" }, layers)));
            for (const { kind, way, at, flat } of arms) {
              if (flat) { // how this arm looks in each flat picture, and the lines that lead there
                const falls = [([x, y]) => onWall([x, y]), ([x, , z]) => onFloor([x, z])].slice(0, Math.max(1, dots.length));
                for (const fall of falls) {
                  el("path", { d: line([[0, 0, 0], ...at].map(fall)), class: `shade ${kind}` }, layers);
                  for (const p of at) el("path", { d: line([p, fall(p)]), class: "sight" }, layers);
                }
              }
              el("path", { d: line(way), class: `way ${kind}` }, layers);
              el("path", { d: line([[0, 0, 0], ...at]), class: `arm ${kind}` }, layers);
            }
          }
          const look = (y, c) => { yaw = ((y + 540) % 360) - 180; climb = clamp(c, -90, 90); paint(); };
          svg.onpointerdown = (e) => {
            e.preventDefault();
            svg.focus({ preventScroll: true });
            svg.setPointerCapture(e.pointerId);
            let [x, y] = [e.clientX, e.clientY];
            svg.onpointermove = (ev) => {
              look(yaw - (ev.clientX - x) * 0.5, climb + (ev.clientY - y) * 0.5);
              [x, y] = [ev.clientX, ev.clientY];
            };
            svg.onpointerup = svg.onpointercancel = () => { svg.onpointermove = svg.onpointerup = svg.onpointercancel = null; };
          };
          svg.onkeydown = (e) => {
            const by = { ArrowLeft: [5, 0], ArrowRight: [-5, 0], ArrowUp: [0, -5], ArrowDown: [0, 5] }[e.key];
            if (!by) return;
            e.preventDefault();
            look(yaw + by[0], climb + by[1]);
          };
          return { look, show(theArms, theDots) { arms = theArms; dots = theDots; paint(); } };
        }

        function render({ model, el: root }) {
          let now = 32;
          root.classList.add("arm3d");
          const scene = makeScene(root, { W: 460, H: 380, scale: 2.15, yaw: -40, climb: 20 });
          const caption = root.appendChild(document.createElement("div"));
          caption.className = "caption";
          const button = makeBar(root);
          const stop = makePlayer(button("Play"), () => now, (f) => { now = f; draw(); });
          button("Camera's view", () => scene.look(0, 0));
          button("From the side", () => scene.look(90, 0));
          button("From above", () => scene.look(0, 90));
          button("At an angle", () => scene.look(-40, 20));
          const track = makeTrack(root, (frame) => { if (frame !== null) { stop(); now = frame; draw(); } });
          track.svg.onkeydown = (e) => {
            const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
            if (!step) return;
            e.preventDefault();
            stop();
            now = clamp(Math.round(now) + step, 0, LAST);
            draw();
          };

          function draw() {
            const f = Math.min(Math.floor(now), LAST - 1), u = now - f;
            const arms = model.get("arms").map(({ kind, way }) => ({
              kind,
              way: way.map((p) => p[1]),
              at: [0, 1].map((k) => way[f][k].map((a, i) => a * (1 - u) + way[f + 1][k][i] * u)),
              flat: kind === "picked",
            }));
            scene.show(arms, model.get("dots"));
            caption.textContent = `Frame ${Math.round(now)}. All the model gets: the camera's flat picture on the wall${model.get("dots").length > 1 ? ", and the second camera's on the floor" : ""}.`;
            track.show(now);
          }
          model.on("change:arms", draw);
          draw();
          return () => { stop(); model.off("change:arms", draw); };
        }
        export default { render };
        """

    return (LookAround,)


@app.cell(hide_code=True)
def _():
    ARM_CSS = """
    .arm3d { font-family: inherit; color: inherit; max-width: 1080px; padding: 4px; }
    .arm3d .panels { display: flex; flex-wrap: wrap; gap: 12px 24px; }
    .arm3d svg { overflow: visible; }
    .arm3d .view, .arm3d .panels .scene { flex: 1 1 240px; max-width: 340px; min-width: 0; }
    .arm3d .scene { display: block; width: 100%; max-width: 560px; cursor: grab; touch-action: none; outline: none; }
    .arm3d .scene:active { cursor: grabbing; }
    .arm3d .scene:focus-visible .wall { stroke-opacity: 0.8; }
    .arm3d .wall { fill: currentColor; fill-opacity: 0.04; stroke: currentColor; stroke-opacity: 0.2; }
    .arm3d .shade { fill: none; stroke: #a0a0a0; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; }
    .arm3d .shade.picked { stroke: #257de0; stroke-opacity: 0.6; }
    .arm3d .reach { fill: currentColor; fill-opacity: 0.03; stroke: currentColor; stroke-opacity: 0.2; }
    .arm3d .ring { fill: currentColor; fill-opacity: 0.03; stroke: currentColor; stroke-opacity: 0.2; }
    .arm3d .sight { stroke: currentColor; stroke-opacity: 0.4; stroke-dasharray: 4 4; }
    .arm3d .path { fill: none; stroke: currentColor; stroke-opacity: 0.3; stroke-width: 1.5; }
    .arm3d .limb, .arm3d .arm { fill: none; stroke: #a0a0a0; stroke-width: 10; stroke-linecap: round; stroke-linejoin: round; }
    .arm3d .way { fill: none; stroke: #a0a0a0; stroke-opacity: 0.5; stroke-width: 5; stroke-linejoin: round; }
    .arm3d .arm.mine { stroke: #257de0; stroke-width: 7; }
    .arm3d .way.mine { stroke: currentColor; stroke-opacity: 0.35; stroke-width: 1.5; }
    .arm3d .arm.drawn { stroke-width: 12; stroke-opacity: 0.6; }
    .arm3d .arm.picked { stroke: #257de0; stroke-width: 5; }
    .arm3d .way.picked { stroke: #257de0; stroke-opacity: 1; stroke-width: 2; }
    .arm3d .arm.other { stroke: #257de0; stroke-width: 3; stroke-opacity: 0.35; }
    .arm3d .way.other { stroke: #257de0; stroke-opacity: 0.3; stroke-width: 1; }
    .arm3d .pin { fill: currentColor; }
    .arm3d .dot { fill: #808080; fill-opacity: 0.6; }
    .arm3d .dot.elbow { fill: none; stroke: #808080; stroke-opacity: 0.8; }
    .arm3d .grip { fill: #257de0; stroke: #fff; stroke-width: 2; cursor: grab; touch-action: none; outline: none; }
    .arm3d .grip:focus-visible { stroke: currentColor; stroke-width: 3; }
    .arm3d .track { display: block; width: 100%; max-width: 620px; cursor: pointer; touch-action: none; margin-top: 8px; outline: none; }
    .arm3d .track:focus-visible .rail { stroke-opacity: 0.8; }
    .arm3d .rail { stroke: currentColor; stroke-opacity: 0.25; stroke-width: 4; stroke-linecap: round; }
    .arm3d .now { stroke: #257de0; stroke-width: 3; stroke-linecap: round; pointer-events: none; }
    .arm3d .point { fill: #fff; stroke: #257de0; stroke-width: 2; cursor: ew-resize; }
    .arm3d .point.on { fill: #257de0; stroke: #fff; }
    .arm3d text { fill: currentColor; font-size: 12px; user-select: none; }
    .arm3d .tick { opacity: 0.7; font-size: 11px; }
    .arm3d .caption { font-size: 14px; margin-top: 6px; min-height: 1.5em; }
    .arm3d .bar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
    .arm3d button { font: inherit; font-size: 14px; color: inherit; background: transparent; border: 1px solid color-mix(in srgb, currentColor 30%, transparent); border-radius: 6px; padding: 5px 10px; cursor: pointer; }
    .arm3d button:hover:enabled { background: color-mix(in srgb, currentColor 8%, transparent); }
    .arm3d button:disabled { opacity: 0.4; cursor: default; }
    """
    return (ARM_CSS,)


if __name__ == "__main__":
    app.run()

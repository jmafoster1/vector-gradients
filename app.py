"""Ink gradients: draw a flow, drop in colours, export the result.

Run with:  .venv/bin/python app.py
"""
import io
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import panel as pn
from bokeh.events import Pan, PanEnd, PanStart, Tap
from bokeh.models import ColumnDataSource, Range1d
from bokeh.plotting import figure
from PIL import Image

from flow import PARTS, Burst, Flow, Stroke, Swirl, streamlets
from ink import MIXERS, Drop, InkSolver, render

PREVIEW_PIXELS = 450_000    # preview resolution (exports choose their own)
GRAB = 0.03                 # how close to a handle counts as clicking it

ASPECTS = {"16:9": 16 / 9, "3:2": 3 / 2, "4:3": 4 / 3, "1:1": 1.0,
           "4:5": 4 / 5, "9:16": 9 / 16}

PALETTES = {
    "Sunset": ["#ff5e5b", "#ffc145", "#5f0f7a", "#ff8fab", "#2d1e6b"],
    "Lagoon": ["#00b4d8", "#03045e", "#90e0ef", "#2ec4b6", "#fdf0d5"],
    "Meadow": ["#606c38", "#fefae0", "#dda15e", "#a7c957", "#386641"],
    "Candy": ["#f72585", "#7209b7", "#4cc9f0", "#ffd6ff", "#4361ee"],
    "Clay": ["#e07a5f", "#f4f1de", "#3d405b", "#81b29a", "#f2cc8f"],
}

# Flow presets. x is given as a fraction of the width, y of the height.
PRESETS = {
    "Sweep": lambda a: Flow([Stroke(
        [[a * t, 0.5 + 0.25 * np.sin(2 * np.pi * t)]
         for t in np.linspace(0.05, 0.95, 24).tolist()], 0.25, 1.0)]),
    "Whirlpool": lambda a: Flow([Swirl(a / 2, 0.5, 0.3, 1.2)]),
    "Two swirls": lambda a: Flow([Swirl(a * 0.3, 0.5, 0.22, 1.2),
                                  Swirl(a * 0.7, 0.5, 0.22, -1.2)]),
    "Wash down": lambda a: Flow(drift=0.8, drift_angle=-90, turbulence=0.3),
    "Marbled": lambda a: Flow(turbulence=1.0, turbulence_scale=0.7, seed=3),
    "Bloom": lambda a: Flow([Burst(a / 2, 0.5, 0.3, 1.2)]),
    "Still": lambda a: Flow(),
}


@dataclass
class Document:
    """Everything that defines a gradient. This is what gets saved."""
    aspect: float = 16 / 9
    flow: Flow = field(default_factory=Flow)
    drops: list = field(default_factory=list)
    run: float = 0.5            # how far ink travels before drying
    spread: float = 0.15        # how far ink diffuses before drying
    blend: float = 1.0          # softness of the transitions between inks
    mix: str = "OKLab"
    paper: float = 0.0
    paper_color: str = "#ffffff"
    grain: float = 0.0

    def to_json(self):
        d = asdict(self)
        d["flow"]["parts"] = [{"kind": p.kind, **asdict(p)} for p in self.flow.parts]
        return json.dumps(d, indent=1)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        f = d.pop("flow")
        parts = [PARTS[p.pop("kind")](**p) for p in f.pop("parts")]
        drops = [Drop(**p) for p in d.pop("drops")]
        return cls(flow=Flow(parts, **f), drops=drops, **d)


def starter():
    a = 16 / 9
    places = [(0.15, 0.75), (0.75, 0.85), (0.3, 0.2), (0.55, 0.5), (0.88, 0.25)]
    return Document(flow=PRESETS["Sweep"](a), drops=[
        Drop(x * a, y, c) for (x, y), c in zip(places, PALETTES["Sunset"])])


class App:
    def __init__(self):
        self.doc = starter()
        self.history, self.position = [self.doc.to_json()], 0
        self.selected = None        # the Drop or flow part being edited
        self.drag = None            # what the current mouse drag is doing
        self.solver = self.solver_key = None
        self.dirty = True
        self.rest_until = 0         # see refresh()
        self.lines_key = None
        self.syncing = False        # True while code (not the user) sets widgets
        self.bound = []             # (widget, get) pairs to refresh from the doc
        self.build_canvas()
        self.build_controls()
        self.sync()
        self.draw()

    # --- canvas -----------------------------------------------------------

    def build_canvas(self):
        self.image = ColumnDataSource(dict(image=[], w=[]))
        self.lines = ColumnDataSource(dict(xs=[], ys=[]))
        self.tips = ColumnDataSource(dict(x=[], y=[], angle=[]))
        self.strokes = ColumnDataSource(dict(xs=[], ys=[]))
        self.handles = ColumnDataSource(dict(x=[], y=[], fill=[], size=[], edge=[]))
        self.reach = ColumnDataSource(dict(x=[], y=[], r=[]))
        f = self.fig = figure(
            x_range=Range1d(0, 1), y_range=Range1d(0, 1), tools="",
            toolbar_location=None, min_border=0, outline_line_color=None)
        f.axis.visible = False
        f.grid.visible = False
        f.image_rgba("image", x=0, y=0, dw="w", dh=1, source=self.image)
        dark = f.multi_line("xs", "ys", source=self.lines, line_color="black",
                            line_width=3, line_alpha=0.25, line_cap="round")
        light = f.multi_line("xs", "ys", source=self.lines, line_color="white",
                             line_width=1.4, line_alpha=0.9, line_cap="round")
        # Bokeh's triangle points up, so turn it by -90 degrees.
        tips = f.scatter("x", "y", angle="angle", source=self.tips, size=6,
                         marker="triangle", fill_color="white",
                         line_color="black", line_alpha=0.3)
        strokes = f.multi_line("xs", "ys", source=self.strokes, line_width=5,
                               line_color="#111111", line_alpha=0.45,
                               line_cap="round", line_join="round")
        reach = f.circle("x", "y", radius="r", source=self.reach, fill_alpha=0,
                         line_color="white", line_dash="dashed", line_width=1.5)
        handles = f.scatter("x", "y", size="size", source=self.handles,
                            fill_color="fill", line_color="edge", line_width=3)
        self.flow_marks = [dark, light, tips]
        self.other_marks = [strokes, reach, handles]
        f.on_event(PanStart, self.on_drag_start)
        f.on_event(Pan, self.on_drag)
        f.on_event(PanEnd, self.on_drag_end)
        f.on_event(Tap, self.on_tap)

    def resize_canvas(self):
        a = self.doc.aspect
        w = min(1000, int(680 * a))
        self.fig.frame_width, self.fig.frame_height = w, round(w / a)
        self.fig.x_range.end = a

    # --- controls ---------------------------------------------------------

    def build_controls(self):
        W = 290
        section = lambda text: pn.pane.Markdown(f"**{text}**", margin=(8, 10, 0, 10))
        hint = lambda text: pn.pane.Markdown(
            text, styles={"color": "#666", "font-size": "12px"}, width=W,
            margin=(0, 10))

        def slider(name, get, attr, start, end, step=0.01):
            s = pn.widgets.FloatSlider(name=name, start=start, end=end,
                                       step=step, width=W)
            return self.bind(s, get, attr)

        doc = lambda: self.doc
        flow = lambda: self.doc.flow

        self.step = pn.widgets.RadioButtonGroup(
            options={"1 · Flow": "flow", "2 · Colour": "colour"}, value="flow",
            button_type="primary", width=W)
        self.step.param.watch(self.on_step, "value")

        # Step 1: flow
        self.tool = pn.widgets.RadioButtonGroup(
            options={"Current": "stroke", "Swirl": "swirl", "Burst": "burst"},
            width=W)
        preset = pn.widgets.MenuButton(
            name="Start from a preset", items=list(PRESETS), width=W)
        preset.on_click(self.on_preset)
        self.part_panel = pn.Column(
            section("Selected flow part"),
            slider("Strength (negative reverses)", self.get_selected,
                   "strength", -2, 2),
            slider("Reach", self.get_selected, "radius", 0.03, 0.8),
            self.button("Delete", self.delete_selected))
        self.flow_panel = pn.Column(
            hint("Drag on the canvas to draw a current, or to place a swirl or "
                 "burst (drag further for a wider one). Drag a round handle to "
                 "move that part; click it to edit."),
            self.tool, preset, self.part_panel,
            section("Background motion"),
            slider("Drift", flow, "drift", 0, 2),
            slider("Drift direction (°)", flow, "drift_angle", -180, 180, 1),
            slider("Turbulence", flow, "turbulence", 0, 2),
            slider("Turbulence size", flow, "turbulence_scale", 0.2, 2),
            self.bind(pn.widgets.IntSlider(name="Turbulence pattern", start=1,
                                           end=100, width=W), flow, "seed"))

        # Step 2: colour
        self.palette = pn.widgets.Select(
            name="Colours for new drops", options=list(PALETTES), width=W)
        self.drop_panel = pn.Column(
            section("Selected drop"),
            self.bind(pn.widgets.ColorPicker(name="Colour", width=W),
                      self.get_selected, "color"),
            slider("Amount of ink", self.get_selected, "amount", 0.05, 5),
            self.button("Delete", self.delete_selected))
        self.colour_panel = pn.Column(
            hint("Click the canvas to add a drop. Drag a drop to move it; "
                 "click it to edit."),
            self.palette,
            self.button("Recolour all drops from palette", self.recolour),
            self.drop_panel,
            section("Mixing"),
            self.bind(pn.widgets.Select(name="Mix colours as",
                                        options=list(MIXERS), width=W), doc, "mix"),
            slider("Paper showing through", doc, "paper", 0, 1),
            self.bind(pn.widgets.ColorPicker(name="Paper colour", width=W),
                      doc, "paper_color"),
            slider("Grain", doc, "grain", 0, 1))

        # Always visible
        self.show_flow = pn.widgets.Checkbox(name="Show flow lines", value=True)
        self.show_handles = pn.widgets.Checkbox(name="Show handles", value=True)
        for w in (self.show_flow, self.show_handles):
            w.param.watch(lambda e: self.draw_marks(), "value")
        aspect = self.bind(pn.widgets.Select(name="Shape", options=ASPECTS,
                                             width=130), doc, "aspect")
        self.export_width = pn.widgets.IntInput(
            name="Export width (px)", value=2560, start=64, end=8192,
            step=64, width=130)
        save_png = pn.widgets.FileDownload(
            callback=self.export_png, filename="gradient.png",
            label="Export PNG", button_type="success", width=200)
        save_json = pn.widgets.FileDownload(
            callback=lambda: io.BytesIO(self.doc.to_json().encode()),
            filename="gradient.json", label="Save project", width=200)
        load = pn.widgets.FileInput(accept=".json", width=W)
        load.param.watch(self.on_load, "value")

        self.controls = pn.Column(
            self.step, self.flow_panel, self.colour_panel,
            section("Ink"),
            slider("Run – how far ink is carried", doc, "run", 0, 2),
            slider("Spread – how far ink soaks", doc, "spread", 0.03, 0.4),
            slider("Blend – softness of edges", doc, "blend", 0.1, 4),
            width=330, height=860, scroll=True)
        self.notice = pn.pane.Alert("", alert_type="warning", visible=False,
                                    width=640, margin=(5, 10))
        self.canvas = pn.Column(
            pn.Row(self.button("Undo", lambda: self.step_history(-1), 80),
                   self.button("Redo", lambda: self.step_history(1), 80),
                   self.button("Clear", self.clear, 80),
                   self.show_flow, self.show_handles, align="center"),
            pn.pane.Bokeh(self.fig),
            self.notice,
            pn.Row(aspect, self.export_width,
                   pn.Column(save_png, save_json),
                   pn.Column(hint("Open a saved project:"), load)))

    def button(self, name, action, width=290):
        b = pn.widgets.Button(name=name, width=width)
        b.on_click(lambda e: action())
        return b

    def bind(self, widget, get, attr):
        """Tie a widget to attribute `attr` of whatever object get() returns."""
        self.bound.append((widget, lambda: getattr(get(), attr, None)))

        def changed(event):
            target = get()
            if self.syncing or target is None or not hasattr(target, attr):
                return
            if attr == "aspect":
                self.set_aspect(event.new)
            else:
                setattr(target, attr, event.new)
            self.dirty = True

        def released(event):
            if not self.syncing:
                self.commit()

        widget.param.watch(changed, "value")
        # Sliders update live but only make an undo step when released.
        throttled = "value_throttled" in widget.param
        widget.param.watch(released, "value_throttled" if throttled else "value")
        return widget

    def sync(self):
        """Make the widgets and canvas match the document and selection."""
        self.syncing = True
        for widget, get in self.bound:
            value = get()
            if value is not None:
                widget.value = value
        self.syncing = False
        in_flow = self.step.value == "flow"
        self.flow_panel.visible = in_flow
        self.colour_panel.visible = not in_flow
        self.part_panel.visible = in_flow and self.selected is not None
        self.drop_panel.visible = not in_flow and self.selected is not None
        self.resize_canvas()
        self.dirty = True

    def get_selected(self):
        return self.selected

    # --- drawing ----------------------------------------------------------

    def refresh(self):
        """Redraw if anything changed. Called on a timer, so that a burst of
        mouse events costs one redraw rather than many."""
        started = time.perf_counter()
        if not self.dirty or started < self.rest_until:
            return
        self.draw()
        # Leave at least as much time for mouse events as drawing took, so
        # that a slow computer drops frames instead of lagging behind.
        now = time.perf_counter()
        self.rest_until = now + (now - started)

    def draw(self):
        self.dirty = False
        d = self.doc
        key = repr((d.flow, d.aspect, d.run, d.spread))
        if key != self.solver_key:
            self.solver = InkSolver(d.flow, d.aspect, d.run, d.spread)
            self.solver_key = key
        height = round(np.sqrt(PREVIEW_PIXELS / d.aspect))
        rgb = self.render(round(height * d.aspect), height)
        rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
        rgba = np.ascontiguousarray(rgba[::-1])     # Bokeh wants bottom row first
        self.image.data = dict(
            image=[rgba.view(np.uint32).reshape(rgb.shape[:2])], w=[d.aspect])
        self.draw_marks()
        self.update_notice()

    def update_notice(self):
        """Explain the cases where the flow cannot affect the picture."""
        d = self.doc
        colors = {drop.color.lower() for drop in d.drops}
        if d.paper > 0:
            colors.add(d.paper_color.lower())
        text = ""
        if d.drops and len(colors) < 2:
            text = ("There is only one colour, so it fills the canvas whatever "
                    "the flow does. Add a drop of another colour, or raise "
                    "**Paper showing through** in the Colour step.")
        elif d.drops and d.run == 0:
            text = "**Run** is 0, so the flow has no effect. Raise it to carry the ink."
        self.notice.object = text
        self.notice.visible = bool(text)

    def render(self, width, height):
        d = self.doc
        return render(self.solver, d.drops, width, height, blend=d.blend,
                      mix=d.mix, paper=d.paper, paper_color=d.paper_color,
                      grain=d.grain)

    def draw_marks(self):
        d, in_flow = self.doc, self.step.value == "flow"
        for m in self.flow_marks:
            m.visible = self.show_flow.value
        for m in self.other_marks:
            m.visible = self.show_handles.value
        key = repr((d.flow, d.aspect))
        if self.show_flow.value and key != self.lines_key:
            self.lines_key = key
            xs, ys, angles = streamlets(d.flow, d.aspect)
            self.lines.data = dict(xs=xs, ys=ys)
            self.tips.data = dict(x=[x[-1] for x in xs], y=[y[-1] for y in ys],
                                  angle=[a - np.pi / 2 for a in angles])
        items = self.items()
        at = [self.position_of(i) for i in items]
        self.handles.data = dict(
            x=[p[0] for p in at], y=[p[1] for p in at],
            fill=["#ffffff" if in_flow else i.color for i in items],
            size=[22 if i is self.selected else 15 for i in items],
            edge=["#111111" if in_flow else "#ffffff" for i in items])
        lines = [i.points for i in items if isinstance(i, Stroke)]
        self.strokes.data = dict(xs=[[p[0] for p in l] for l in lines],
                                 ys=[[p[1] for p in l] for l in lines])
        s = self.selected
        ring = in_flow and s is not None
        self.reach.data = dict(x=[s.handle[0]] if ring else [],
                               y=[s.handle[1]] if ring else [],
                               r=[s.radius] if ring else [])

    # --- mouse ------------------------------------------------------------

    def items(self):
        """The things with handles in the current step."""
        return self.doc.flow.parts if self.step.value == "flow" else self.doc.drops

    @staticmethod
    def position_of(item):
        return (item.x, item.y) if isinstance(item, Drop) else item.handle

    def hit(self, x, y):
        best, best_distance = None, GRAB
        for item in self.items():
            px, py = self.position_of(item)
            distance = np.hypot(px - x, py - y)
            if distance <= best_distance:
                best, best_distance = item, distance
        return best

    def clamp(self, e):
        return (float(np.clip(e.x, 0, self.doc.aspect)), float(np.clip(e.y, 0, 1)))

    def add_drop(self, x, y):
        colors = PALETTES[self.palette.value]
        self.selected = Drop(x, y, colors[len(self.doc.drops) % len(colors)])
        self.doc.drops.append(self.selected)

    def on_drag_start(self, e):
        x, y = self.clamp(e)
        item = self.hit(x, y)
        if item is not None:
            self.selected, self.drag = item, "move"
        elif self.step.value == "colour":
            self.add_drop(x, y)
            self.drag = "move"
        elif self.tool.value == "stroke":
            self.selected, self.drag = Stroke([[x, y]]), "draw"
            self.doc.flow.parts.append(self.selected)
        else:
            self.selected = PARTS[self.tool.value](x, y, 0.05)
            self.doc.flow.parts.append(self.selected)
            self.drag = "size"
        self.sync()

    def on_drag(self, e):
        if self.drag is None:
            return
        x, y = self.clamp(e)
        s = self.selected
        if self.drag == "move" and isinstance(s, Drop):
            s.x, s.y = x, y
        elif self.drag == "move":
            s.move_to(x, y)
        elif self.drag == "size":
            s.radius = float(np.clip(np.hypot(x - s.x, y - s.y), 0.05, 0.8))
        elif np.hypot(x - s.points[-1][0], y - s.points[-1][1]) > 0.012:
            s.points.append([x, y])
        self.dirty = True

    def on_drag_end(self, e):
        if self.drag is None:
            return
        self.on_drag(e)
        if self.drag == "draw" and len(self.selected.points) < 2:
            self.doc.flow.parts.remove(self.selected)   # too short to mean anything
            self.selected = None
        self.drag = None
        self.sync()
        self.commit()

    def on_tap(self, e):
        x, y = self.clamp(e)
        self.selected = self.hit(x, y)
        if self.selected is None and self.step.value == "colour":
            self.add_drop(x, y)
            self.commit()
        self.sync()

    # --- actions ----------------------------------------------------------

    def on_step(self, event):
        self.selected = None
        self.sync()

    def on_preset(self, event):
        self.doc.flow = PRESETS[event.new](self.doc.aspect)
        self.finish()

    def finish(self):
        """After a change that replaces things: deselect, record, redraw."""
        self.selected = None
        self.commit()
        self.sync()

    def delete_selected(self):
        items = self.items()
        items[:] = [i for i in items if i is not self.selected]
        self.finish()

    def clear(self):
        """Empty the current step only."""
        if self.step.value == "flow":
            self.doc.flow = Flow()
        else:
            self.doc.drops = []
        self.finish()

    def recolour(self):
        colors = PALETTES[self.palette.value]
        for i, drop in enumerate(self.doc.drops):
            drop.color = colors[i % len(colors)]
        self.commit()
        self.sync()

    def set_aspect(self, aspect):
        """Change shape, keeping everything at the same relative place."""
        scale = aspect / self.doc.aspect
        for part in self.doc.flow.parts:
            part.scale_x(scale)
        for drop in self.doc.drops:
            drop.x *= scale
        self.doc.aspect = aspect
        self.resize_canvas()

    def commit(self):
        """Record an undo step (if anything actually changed)."""
        state = self.doc.to_json()
        if state != self.history[self.position]:
            self.history = self.history[:self.position + 1][-100:] + [state]
            self.position = len(self.history) - 1

    def step_history(self, n):
        self.position = int(np.clip(self.position + n, 0, len(self.history) - 1))
        self.doc = Document.from_json(self.history[self.position])
        self.selected = None
        self.sync()

    def on_load(self, event):
        if not event.new:
            return
        try:
            doc = Document.from_json(event.new.decode())
            doc.aspect = min(ASPECTS.values(), key=lambda a: abs(a - doc.aspect))
        except (ValueError, KeyError, TypeError, AttributeError) as err:
            pn.state.notifications.error(f"Couldn't read that project file: {err}")
            return
        self.doc = doc
        self.finish()

    def export_png(self):
        self.draw()         # make sure the solver matches the document
        width = self.export_width.value
        buffer = io.BytesIO()
        image = Image.fromarray(self.render(width, round(width / self.doc.aspect)))
        image.save(buffer, "PNG", compress_level=3)
        buffer.seek(0)
        return buffer

    def view(self):
        return pn.Row(self.controls, self.canvas, margin=10)


def create():
    app = App()
    pn.state.add_periodic_callback(app.refresh, period=40)
    return app.view()


if __name__ == "__main__":
    pn.extension(notifications=True)
    pn.serve(create, title="Ink gradients", show=True, port=5007,
             address="localhost")     # only reachable from this computer

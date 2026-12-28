# Ink gradients

Make gradients by drawing how ink flows across wet paper, then dropping in colours.

## Run

    uv venv .venv && uv pip install -p .venv -r requirements.txt   # first time only
    .venv/bin/python app.py

It opens at http://localhost:5007. Stop it with Ctrl+C.

## Use

1. **Flow**: drag to draw currents, swirls and bursts, or start from a preset.
   Background drift moves the whole canvas.
2. **Colour**: click to add drops of ink; drag them around; click one to edit it.

The *Ink* sliders apply in both steps:

- **Follow**: how strongly the flow shapes the result. At 0 ink soaks outwards in
  circles as well as being carried; at 1 it moves almost only along the flow.
- **Run**: how far the flow carries ink before it dries. At 0 the flow is ignored.
- **Spread**: how far ink soaks outwards by itself.
- **Blend**: low gives crisp edges between colours, high gives soft mixtures.
  Raise it if a high Follow makes edges too sharp.

Inks mix where they meet, so the colour under a drop can differ from the colour
you picked, especially with high Blend. Raise that drop's *Amount of ink* to
strengthen it.

*Save project* keeps an editable `.json`; *Export PNG* writes the image.

## Edit

- `flow.py`: the vector field, and the kinds of thing you can draw in it
- `ink.py`: the ink simulation, colour mixing and rendering
- `app.py`: the browser interface, palettes (`PALETTES`) and flow presets (`PRESETS`)

Restart the app after editing. If the preview feels slow, lower `CELLS` in
`ink.py` or `PREVIEW_PIXELS` in `app.py`.

# How the pieces of `speech/` fit together

- **Strokes:** `(32, 4, 2)` float32, cubic Bezier control points in page fractions, `(0, 0)` top left, x right, y down.
  The page is 120 mm square. This is `../sim.py`'s and `../arm/draw.py`'s format.
- **Used slots:** a drawing may need fewer than 32 strokes. `n` (uint8) says how many are real; they come first, in
  drawing order, and the other slots are 0. The arm gets `strokes[:n]`.
- **Limits, because the arm's base motor sticks for about 3 mm:** no stroke shorter than 8 mm, no detail smaller
  than 5 mm across, ink at least 4.8 mm (0.04) from the page's edge.
- **Direction and order:** `direct` and `draw_order` of `../artist/data.py`: start at the end nearer the top left,
  outline first, details last.
- **A set** is a folder with `strokes.npy` (N, 32, 4, 2), `n.npy` (N,), and `items.jsonl`, one line a drawing:
  `{"animal": "dog", "text": "a sitting corgi with big ears", "source": "flux" or "quickdraw", "id": "..."}`.
  `text` never contains a source; the trainer adds "a doodle of" to quickdraw items so that style can be asked for or not.
- **Never trained on:** animals in `animals.UNSEEN`, and descriptions for which `animals.held_back(text)` is true.
- **ControlSketch is not used for training,** here or as a warm start: it states no licence.
- **Environment:** `speech/.venv` (Python 3.12) on the Mac; the same packages plus CUDA torch on the rented machine.

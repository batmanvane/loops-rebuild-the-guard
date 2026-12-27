# The film "Loops rebuild the guard" (second version, December 2026)

Made in code. Nothing here is typed by hand that could be read from a result file.

- `script.py` the narration. Numbers are read from `results/`, `study2b/results/` and `data/ouro_states.json`. Writes `lines.json`, `data/numbers.json`.
- `states.py` exploratory picture data: where the hidden state of Ouro 1.4B sits after every loop for the 200 + 200 test
  requests, with and without the push of the fixed experiment. It reproduces the stored shares (-1%, 15%, 46%, 78%) exactly.
- `record.py` speaks every line three times with Caramel-2 (female voice). `pick.py` transcribes the takes and keeps the one closest to the script.
- `build_data.py` puts timeline and all plotted data into `data/film.json`.
- `index.html`, `core.js`, `lib.js`, `scenes1-3.js` draw the picture at time t (three.js, WebGL). `render.mjs` captures frames with a headless browser.
- `audio.py` voice, drone, loop pulses, push bells (loudness follows the measured share left), mixed to `mix.wav`.
- `make.sh` runs everything after the voice takes exist.

On screen, DATA marks measured results, DIAGRAM marks explanatory drawings, EXPLORATORY marks results that were not fixed in advance.

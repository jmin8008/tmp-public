# fara-cua

Microsoft **Fara1.5-27B** (computer-use agent) driving a real browser against one
allow-listed host, for UX / flow / accessibility evaluation of internal web apps.

---

## 🏆 What this adds to Fara

Fara's own model card lists **"Languages other than English"** as out of scope,
and on a Korean UI it shows: it read `답변을 준비하고 있습니다` as
`담법을 제본하고 있습니다`, and typing `멸균 완료된 100 mL 리저버` came out as
`몀갔 완료된 100 mL 리제버`. The agent could navigate by layout but could not
judge a single word of content — and one mistyped query cascaded into a
16-step stuck loop.

**This harness removes that ceiling without giving the agent anything a real
user doesn't have.**

### The idea: encode the page, not the prompt

The obvious fix — OCR the Korean and inject the text into the prompt — quietly
breaks the experiment. Fara perceives *only pixels*; hand it a text sidecar and
you've given it DOM knowledge no human user has, so the run stops measuring
"can an agent operate this UI" and starts measuring something else.

So `--localize` rewrites the **rendered DOM** to English immediately before the
screenshot is encoded. The agent still sees exactly one thing: pixels. Clicks
stay correct because the screenshot and the click target come from the same
post-swap DOM.

### Three tiers, cheapest first

| Tier | Handles | Cost | Cached |
|---|---|---|---|
| `glossary.json` | stable UI vocabulary (79 terms) | **0 s** | yes |
| pattern rules | templated strings — `3시간 전` → `3h ago` | **0 s** | **no** — value space is unbounded |
| local LLM | genuinely new strings (chat titles, streamed answers) | on demand | written back to glossary |

Never cached: relative timestamps. Caching them would grow the glossary without
bound for zero benefit — a rule costs nothing and covers every value.

Runs stay **deterministic**: two runs of the same task see byte-identical text,
which is what makes traces diffable. With no translator reachable the first two
tiers still apply and unknown strings stay Korean — degraded, never broken.
Translation runs on a **local** endpoint, so an air-gapped deployment stays air-gapped.

**Measured:** 120 substitutions per sync, full UI chrome in English, glossary
file unchanged at 4.7 KB. Click grounding stays 2–17 px from target centre.

### Two modes, two different questions

| Mode | Question it answers |
|---|---|
| default | Can a vision-only agent operate this **Korean** app? |
| `--localize` | Does this app's **flow and content** hold up, language aside? |

English strings run longer than Korean, so layout can reflow — take **layout**
measurements (fold cutoffs, overflow) from the default mode.

### What it found

Two snapshots of the same app, same 44 official questions, before and after its
dataset grew 183 → 1066 products:

| | before | after |
|---|---|---|
| Success on loaded categories | 67 % | **83 %** |
| Category misroutes | 2 | **18** |
| └ of those, confidently cited | 1 / 2 | **18 / 18** |
| Max response time | 300 s (timeout) | **30.2 s** |
| Dead air inside a response | 89–93 % | **0 %** |

Loading more data turned *"I don't know"* into *"here is a confident, cited,
wrong answer"* — a 288-product category absorbed 10 of the 18 misroutes. In a
lab-supplies context that is the more dangerous failure, and it is the kind of
regression a black-box agent surfaces before a unit test ever will.

---

## What it is

Fara observes a page **only through screenshots** and emits actions as
`<tool_call>` blocks — click, type, scroll, navigate, terminate. This harness is
a faithful port of `microsoft/fara`'s `Fara15Agent` loop:

| Piece | Detail |
|---|---|
| System prompt | identity + critical-points + Nous fn-call template, verbatim |
| Screenshot | `smart_resize` to a multiple of 32 (patch 16 × merge 2) |
| **Coordinates** | model emits **0–1000 normalized**, mapped to the 1440×900 viewport |
| History | most recent 3 screenshots only; older turns keep text |

The coordinate space is the part that silently breaks a naive port — Fara does
**not** emit screenshot pixels. Measured grounding on a real Korean UI was
2–17 px off target centre (3/3 inside the element).

### Safety deviations from upstream

Upstream assumes a Docker sandbox. This runs on your machine, so instead:

- `visit_url` is restricted to an **allow-list** (the target host + loopback)
- `web_search` is disabled outright — evaluation stays offline
- every step is written to `runs/<name>/result.json` with thoughts + observation

---

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python openai pillow playwright openpyxl
.venv/bin/python -m playwright install chromium
```

### Serving the model

Weights live in the shared HF cache (~20 GB):

```
~/.cache/huggingface/hub/models--mlx-community--Fara1.5-27B-OptiQ-4bit
```

That repo splits the vision tower into `optiq/optiq_vision.safetensors`, a
subdirectory `vllm-mlx` does not scan — loading it directly fails with
*"Missing 333 parameters: vision_tower.*"*. `make_model_dir.py` builds a
flattened symlink directory (0 bytes, no copy) that loads cleanly:

```bash
.venv/bin/python make_model_dir.py            # -> ./Fara1.5-27B-mlx
uv tool run --from vllm-mlx vllm-mlx serve ./Fara1.5-27B-mlx \
  --served-model-name fara --mllm --host 127.0.0.1 --port 8010
```

Resident size ≈ 21 GB. On a machine that also hosts the app's own LLM, expect
the two to contend for GPU.

---

## Running

```bash
.venv/bin/python fara_cua.py \
  --name t1_recommend --max-rounds 14 \
  --url https://your-app.example/ \
  --task "You are evaluating an internal web app (read-only). Click the first
          suggested-question button in the centre grid. The app is slow — use
          'wait' with time=10 repeatedly until an answer appears. Then terminate
          and report in English: did product cards appear, and were citation
          badges shown. Do not delete anything and do not leave this site."
```

Add `--localize` to run against an English rendering of the same page.
Output lands in `runs/<name>/` — `result.json` plus a PNG per step.

**Without `--localize`, phrase tasks positionally, not by label text.** Fara
cannot read Korean, so "the button in the top-left of the grid" works where
"the button that says 멸균된 셀 스프레더" does not.

**With `--localize`, invert that rule — name the label, never the position.**
Localization changes the text, and changed text reflows the layout. On this
app's suggestion grid the six chips sit 2 × 3 in Korean and 2 / 2 / 1 / 1 in
English, because the English labels are wider:

| chip | Korean centre | English centre |
|---|---|---|
| sterile 100 mL reservoir | 507, 465 | 466, 442 |
| 100 mL SOC reservoir | 753, 465 | 770, 442 |
| TC-treated 6-well plate | 503, 511 | 474, 488 |
| sterile cell spreader | 790, 511 | 806, 488 |
| gas-permeable membrane | 448, 557 | 616, 534 |
| SBS agar plate 500 cm² | 760, 557 | 616, 580 |

"Second row, right column" therefore names a different chip in each rendering,
and a task written against one silently evaluates the other. Two runs authored
that way clicked the gas-permeable chip while reporting on the cell spreader.

Write the target as a label and make the agent confirm the click landed:

```text
Click the button whose label reads 'Do you have a 100 mL SOC reservoir?'.
Click the CENTRE of that chip. Then confirm the greeting and the chip grid are
gone and the question appears as a sent message; if they are still there the
click missed, so click the same label again.
```

The harness backs this up: a pointer action now compares a greyscale thumbnail
of the viewport before and after (pixels, not the DOM — see `_fingerprint`) and,
when nothing moved, says so in the observation instead of reporting a bare
success. `history_back` is also bound to the allow-list, because going back past
the first app page lands on `about:blank`, which in headless Chromium has no
address bar to recover from.

### The coordinate mapping is not the problem — grounding is

Worth recording, because the failure looks exactly like a scaling bug and the
model itself concluded it was one ("the previous attempts suggest the click
lands at a consistent scaled position") and then wrecked a correct guess by
"correcting" it.

`calibration/grid.html` renders a 3 × 3 of large labelled boxes at exactly known
centres. Asked to click their middles, Fara emitted:

| target | centre | model emitted (0–1000) | required | landed |
|---|---|---|---|---|
| BOX 9 | 1200, 750 | 832, 832 | 833, 833 | **2 px off** |
| BOX 5 | 720, 450 | 501, 585 | 500, 500 | x exact, y +76 px |
| BOX 5 | 720, 450 | 581, 501 | 500, 500 | y exact, x +116 px |
| BOX 1 | 240, 150 | 127, 127 | 167, 167 | −58, −36 px |

`832, 832` landing 2 px from centre settles it: 0–1000 → viewport is correct.
The misses are per-axis grounding noise, not an offset — one attempt has x
perfect and y wrong, the next has the reverse — and the model tends to emit the
same value on both axes (`832,832`, `708,708`, `127,127`). No affine correction
fixes that, which is why the harness reports miss/hit rather than trying to
compensate. On the app's suggestion grid the chips are only 38 px tall, so noise
of this size reliably lands one row off.

### Replaying a question list

```bash
.venv/bin/python run_question_list.py --xlsx questions.xlsx --out results.json
```

Sends every question as plain natural language — no `category_slug` — so the run
exercises category detection too, and classifies each result into one failure
mode (`OK` / `FALLBACK` / `NO_CAND` / `MISROUTE` / `NO_CAT` / `CRASH` / `TIMEOUT`)
so runs stay comparable over time.

---

## Files

| File | Purpose |
|---|---|
| `fara_cua.py` | harness — prompt, coordinate mapping, localization, action dispatch, loop |
| `glossary.json` | Korean → English UI vocabulary, extended at runtime |
| `run_question_list.py` | replay an official question list, classify each outcome |
| `make_model_dir.py` | flattens the OptiQ weights so `vllm-mlx` can load them |
| `report.html` | evaluation write-up |
| `runs/` | per-task traces and screenshots |

---

Built on [microsoft/fara](https://github.com/microsoft/fara) (MIT). The agent
loop, system prompt and `computer_use` schema are ported from `Fara15Agent`;
the localization layer, allow-list sandboxing, question-list replay and the
flattened-weights loader are additions.

# Notebook AI Backend

FastAPI service implementing the "recognition → understanding → generation"
pipeline for the Notebook app, wired to the HTR model built earlier in this
project. This covers Phases 2–5 of the roadmap; Phase 1 (the Flutter ink
canvas) lives in the app itself.

```
Flutter canvas (ink + page image)
        │  crop per line/word + bbox
        ▼
POST /recognize   ──► AI System A (HTR)      "what did I write?"
        │  Element {type, raw_text, corrected_text, confidence, bbox}
        ▼
POST /structure   ──► AI System B (LLM)      "what does it mean?"
        │  structured markdown
        ▼
POST /generate    ──► AI System C (docgen)   "how should it be organized?"
        │
        ▼
   .docx / .md file
```

## Why three separate endpoints, not one

Per the original design: recognition, understanding, and generation are kept
as separate stages with a JSON contract between each, so:
- A bad HTR read doesn't require re-running the LLM.
- You can swap the content classifier for a trained model later without
  touching recognition or generation.
- The original ink is never discarded — `/recognize` never mutates it, it
  only produces a parallel, correctable text layer (see `corrected_text` vs
  `raw_text` on every `Element`).

## Layout

```
app/
  main.py                 FastAPI app, CORS, health check
  config.py                Settings (env vars)
  schemas.py                Pydantic models — the JSON contract
  services/
    htr_service.py          Loads the exported HTR model, runs beam search
                             + the dictionary correction from the notebook
    classifier_service.py    Heuristic content classifier (heading/body/
                             bullet/equation-flag/diagram-flag)
    llm_service.py           Calls Claude with structured page JSON;
                             one prompt template per "personality"
                             (clean_notes / study_guide / flashcards / ...)
    docgen_service.py         Minimal markdown -> .docx / .md renderer
  routers/
    recognize.py, structure.py, generate.py
tests/                      pytest unit tests for each service + the API
```

## Setting it up

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in ANTHROPIC_API_KEY and HTR_MODEL_DIR
uvicorn app.main:app --reload
```

`HTR_MODEL_DIR` should point at the folder the notebook's save cell wrote —
it expects `htr_encoder.keras`, `htr_decoder.keras`, `htr_config.json`, and
`train_vocab.txt` in that directory. **Until you point this at your trained
model, `/recognize` runs in a clearly-labeled stub mode** (returns
`"[HTR model not loaded]"` with `confidence: 0.0`) so the rest of the
pipeline is testable without the model weights.

## What's a stub vs. what's real

- **`/recognize`**: real beam-search + dictionary-correction logic, ported
  directly from the notebook. Needs your trained model files to produce
  real text; falls back to a stub response otherwise.
- **`/structure`**: real Claude API call. Needs `ANTHROPIC_API_KEY`.
- **`/generate`**: fully real and self-contained — no external model or API
  needed, converts structured markdown into a `.docx` or `.md` file.
- **classifier**: real, but heuristic (rule-based on line geometry), by
  design — see the module docstring for why, and how it's meant to be
  replaced later.

## Deliberately out of scope (v1)

Equation OCR, diagram graph-extraction, and table detection are not
implemented — each is its own specialized model (TrOCR/Donut/Nougat-class
problems). The classifier flags likely equations/diagrams by geometry so the
UI can show "unsupported content — tap to add manually" rather than silently
mangling them; wiring in a real math/diagram model is a v2 step, dropped
into `classifier_service.py` and a new `Element` type without touching the
rest of the pipeline.

"""Serves the HTR model trained in the notebook.

Loads exactly what the notebook's save cell produces:
    htr_encoder.keras, htr_decoder.keras, htr_config.json, train_vocab.txt

Beam search + dictionary correction logic is ported directly from the
notebook (same functions, same defaults) so results match what you saw
there. If the model files aren't present, `HTRService.available` is False
and `recognize()` returns a clearly-labeled stub instead of crashing --
this lets the rest of the pipeline (/structure, /generate) be developed and
tested independently of having trained weights on hand.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from app.schemas import BoundingBox, RecognizeResponse

logger = logging.getLogger(__name__)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _split_punct(token: str) -> tuple[str, str, str]:
    start, end = 0, len(token)
    while start < end and not token[start].isalnum():
        start += 1
    while end > start and not token[end - 1].isalnum():
        end -= 1
    return token[:start], token[start:end], token[end:]


def _match_case(new: str, ref: str) -> str:
    if ref.isupper() and len(ref) > 1:
        return new.upper()
    if ref[:1].isupper():
        return new.capitalize()
    return new


@dataclass
class HTRConfig:
    characters: list[str]
    max_len: int
    image_size: tuple[int, int]
    pad_id: int
    bos_id: int
    eos_id: int
    unk_id: int
    num_specials: int


@dataclass
class LexiconResult:
    raw: str
    final: str
    is_real: bool
    changed: bool
    source: str
    confidence: float


class HTRService:
    def __init__(self, model_dir: str, beam_width: int = 5,
                 lex_margin: float = 3.0, lex_max_edit: int = 2, lex_min_len: int = 3):
        self.model_dir = model_dir
        self.beam_width = beam_width
        self.lex_margin = lex_margin
        self.lex_max_edit = lex_max_edit
        self.lex_min_len = lex_min_len

        self.available = False
        self.config: HTRConfig | None = None
        self.train_vocab: set[str] = set()
        self._encoder = None
        self._decoder = None
        self._spell = None

        self._try_load()

    # ------------------------------------------------------------------ loading
    def _try_load(self) -> None:
        cfg_path = os.path.join(self.model_dir, "htr_config.json")
        enc_path = os.path.join(self.model_dir, "htr_encoder.keras")
        dec_path = os.path.join(self.model_dir, "htr_decoder.keras")
        vocab_path = os.path.join(self.model_dir, "train_vocab.txt")

        if not all(os.path.exists(p) for p in (cfg_path, enc_path, dec_path)):
            logger.warning(
                "HTR model not found in %s -- running in stub mode. "
                "Point HTR_MODEL_DIR at the notebook's saved model to enable real recognition.",
                self.model_dir)
            return

        with open(cfg_path, encoding="utf-8") as f:
            raw = json.load(f)
        self.config = HTRConfig(
            characters=raw["characters"],
            max_len=raw["max_len"],
            image_size=tuple(raw["image_size"]),
            pad_id=raw["special_ids"]["pad"],
            bos_id=raw["special_ids"]["bos"],
            eos_id=raw["special_ids"]["eos"],
            unk_id=raw["special_ids"]["unk"],
            num_specials=raw["num_specials"],
        )

        if os.path.exists(vocab_path):
            with open(vocab_path, encoding="utf-8") as f:
                self.train_vocab = {w.strip().lower() for w in f if w.strip()}

        # Imported lazily: importing TensorFlow is slow and unnecessary in
        # stub mode / while running the classifier & docgen unit tests.
        import tensorflow as tf
        self._tf = tf

        # `custom_objects` covers models saved before the notebook registered
        # LearnedPositionalEncoding with @keras.saving.register_keras_serializable()
        # -- and, more importantly, makes this service self-sufficient rather
        # than depending on that registration having been present when the
        # model was trained. safe_mode=False is required separately because
        # the model contains Lambda(dense_guard) layers; Keras blocks
        # deserializing arbitrary Python bytecode from Lambda layers by
        # default.
        def dense_guard(x):
            if isinstance(x, tf.SparseTensor):
                return tf.sparse.to_dense(x)
            return x

        class LearnedPositionalEncoding(tf.keras.layers.Layer):
            """Must match the notebook's class exactly (same __init__/call/
            get_config) since we're deserializing weights trained against it."""
            def __init__(self, max_len, d_model, **kwargs):
                super().__init__(**kwargs)
                self.max_len = max_len
                self.d_model = d_model
                self.emb = tf.keras.layers.Embedding(max_len, d_model)

            def call(self, x):
                if isinstance(x, tf.SparseTensor):
                    x = tf.sparse.to_dense(x)
                seq_len = tf.shape(x)[1]
                positions = tf.range(seq_len)
                return x + self.emb(positions)[None, :, :]

            def get_config(self):
                cfg = super().get_config()
                cfg.update({"max_len": self.max_len, "d_model": self.d_model})
                return cfg

        custom_objects = {
            "dense_guard": dense_guard,
            "LearnedPositionalEncoding": LearnedPositionalEncoding,
        }
        load_kwargs = dict(compile=False, safe_mode=False, custom_objects=custom_objects)
        self._encoder = tf.keras.models.load_model(enc_path, **load_kwargs)
        self._decoder = tf.keras.models.load_model(dec_path, **load_kwargs)

        from spellchecker import SpellChecker
        self._spell = SpellChecker()

        self.available = True
        logger.info("HTR model loaded from %s (%d chars, vocab %d words)",
                    self.model_dir, len(self.config.characters), len(self.train_vocab))

    # ------------------------------------------------------------------ image prep
    def _decode_image(self, image_base64: str, invert: bool) -> np.ndarray:
        raw = base64.b64decode(image_base64)
        img = Image.open(io.BytesIO(raw)).convert("L")
        if invert:
            img = Image.eval(img, lambda p: 255 - p)

        w_target, h_target = self.config.image_size
        w, h = img.size
        scale = min(w_target / w, h_target / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        img = img.resize((new_w, new_h))

        pad_w, pad_h = w_target - new_w, h_target - new_h
        left, top = pad_w // 2, pad_h // 2
        canvas = Image.new("L", (w_target, h_target), color=255)
        canvas.paste(img, (left, top))

        arr = np.array(canvas, dtype=np.float32) / 255.0
        arr = arr.T  # match the notebook's width-major transpose
        arr = np.flip(arr, axis=1)
        return arr[..., None]

    # ------------------------------------------------------------------ decoding
    def _ids_to_text(self, ids: np.ndarray) -> str:
        cfg = self.config
        out = []
        for i in ids.tolist():
            if i in (cfg.pad_id, cfg.bos_id, cfg.eos_id):
                break
            if i == cfg.unk_id:
                continue
            char_idx = i - cfg.num_specials
            if 0 <= char_idx < len(cfg.characters):
                out.append(cfg.characters[char_idx])
        return "".join(out)

    def _beam_search(self, image: np.ndarray) -> list[tuple[str, float]]:
        tf = self._tf
        cfg = self.config
        img_batch = tf.constant(image[None, ...])
        memory = self._encoder(img_batch, training=False)

        beams = [([cfg.bos_id], 0.0)]
        finished: list[tuple[list[int], float]] = []

        for _ in range(cfg.max_len):
            if not beams:
                break
            candidates = []
            for seq, lp in beams:
                tokens = tf.constant([seq])
                logits = self._decoder([memory, tokens], training=False)
                log_probs = tf.nn.log_softmax(logits[0, -1, :]).numpy()
                top_idx = np.argsort(log_probs)[-self.beam_width:]
                for idx in top_idx:
                    candidates.append((seq + [int(idx)], lp + float(log_probs[idx])))

            candidates.sort(key=lambda x: x[1], reverse=True)
            beams = []
            for seq, lp in candidates[: self.beam_width]:
                if seq[-1] == cfg.eos_id:
                    finished.append((seq, lp))
                else:
                    beams.append((seq, lp))
            if len(finished) >= self.beam_width:
                break

        finished.extend(beams)
        finished.sort(key=lambda x: x[1], reverse=True)
        return [(self._ids_to_text(np.array(seq[1:])), lp) for seq, lp in finished[: self.beam_width]]

    # ------------------------------------------------------------------ dictionary correction
    def _is_real_word(self, word: str) -> bool:
        w = word.lower()
        if not w:
            return True
        if w in self.train_vocab or w in self._spell:
            return True
        if "-" in w:
            parts = [p for p in w.split("-") if p]
            return bool(parts) and all(p in self.train_vocab or p in self._spell for p in parts)
        return False

    def _checkable(self, core: str) -> bool:
        return len(core) >= self.lex_min_len and all(ch.isalpha() or ch in "'-" for ch in core)

    def _lexicon_decide(self, hyps: list[tuple[str, float]]) -> LexiconResult:
        if not hyps:
            return LexiconResult("", "", True, False, "none", 0.0)

        texts = [t for t, _ in hyps]
        lps = np.array([lp for _, lp in hyps], dtype=np.float64)
        probs = np.exp(lps - lps.max())
        confidence = float(probs[0] / probs.sum())

        raw, raw_lp = hyps[0]
        lead, core, trail = _split_punct(raw)

        if not self._checkable(core) or self._is_real_word(core):
            return LexiconResult(raw, raw, True, False, "model", confidence)

        for text, lp in hyps[1:]:
            _, c2, _ = _split_punct(text)
            if self._checkable(c2) and self._is_real_word(c2) and (raw_lp - lp) <= self.lex_margin:
                return LexiconResult(raw, text, False, True, "beam", confidence)

        cand = self._spell.correction(core.lower())
        if cand and cand != core.lower():
            allowed = 1 if len(core) <= 4 else self.lex_max_edit
            if _levenshtein(core.lower(), cand) <= allowed:
                final = f"{lead}{_match_case(cand, core)}{trail}"
                return LexiconResult(raw, final, False, True, "spellcheck", confidence)

        return LexiconResult(raw, raw, False, False, "model", confidence)

    # ------------------------------------------------------------------ public API
    def recognize(self, image_base64: str, bbox: BoundingBox, invert: bool = False) -> RecognizeResponse:
        if not self.available:
            return RecognizeResponse(
                raw_text="[HTR model not loaded]", corrected_text="[HTR model not loaded]",
                confidence=0.0, was_corrected=False, correction_source="none", bbox=bbox)

        image = self._decode_image(image_base64, invert)
        hyps = self._beam_search(image)
        result = self._lexicon_decide(hyps)

        return RecognizeResponse(
            raw_text=result.raw, corrected_text=result.final, confidence=result.confidence,
            was_corrected=result.changed, correction_source=result.source, bbox=bbox)

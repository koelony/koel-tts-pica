#!/usr/bin/env python3
"""Synthesize Hong Kong Cantonese speech with Koelony Pica (Qwen3-TTS-12Hz-1.7B-Base).

Usage:
  python examples/synthesize.py \
    --model koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview \
    --ref-audio ref.wav \
    --ref-text "今日天氣咁好。" \
    --text "不如我哋陣間出去飲杯咖啡啦！" \
    --out out.wav
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# A comma or full stop inside a number, such as 1,000 or 3.5, does not end a clause.
# Closing quotes and brackets stay with the clause they close.
_CLAUSE_SPLIT_RE = re.compile(r"((?:[。！？!?；;，、\n]|,(?!\d)|\.(?=[\s」』”’）)】》]|$))+[」』”’）)】》]*\n*)")
# The units an overlong clause can be cut between: masked tags, Latin words, characters. Each unit
# keeps the punctuation after it, so no chunk starts with, or is only, punctuation.
_UNIT_RE = re.compile(r"(?:\ue000\d+\ue001|[A-Za-z0-9][A-Za-z0-9.,'’-]*|.)[。！？!?；;：:，、,.…」』”’）)】》]*\s*", re.DOTALL)
# Includes the supplementary planes, where some Cantonese characters such as 𠮶 are.
_CJK_RE = re.compile(r"[\u3400-\u9fff\U00020000-\U0003ffff]")
_PHON_SPAN_RE = re.compile(r"<\|phon_start\|>.*?<\|phon_end\|>")
_JYUTPING_SYL_RE = re.compile(r"^([a-z]+)([1-6])$")


def format_phon_tag(jyutping_phrase: str) -> str:
    """Convert space-separated Jyutping syllables (e.g. 'saa1 de1') into inline model tags."""
    tokens: list[str] = []
    for raw in jyutping_phrase.strip().split():
        m = _JYUTPING_SYL_RE.match(raw.lower())
        if m is None:
            raise ValueError(f"Invalid Jyutping syllable with tone 1-6: {raw!r}")
        base, tone = m.group(1), m.group(2)
        tokens.append(f"{base}<|t{tone}|>")
    if not tokens:
        raise ValueError("jyutping_phrase must contain at least one syllable")
    return "<|phon_start|>" + " ".join(tokens) + "<|phon_end|>"


def _phon_placeholder(span: str) -> str:
    """Return one character for each tagged syllable, to measure a phon span by its spoken length."""
    return "字" * max(1, len(re.findall(r"<\|t[1-6]\|>", span)))


def split_text_chunks(text: str, max_chars: int = 55) -> list[tuple[str, str]]:
    """Split long text on punctuation into chunks of <= max_chars visible characters.

    Every line starts a new chunk. A clause that is too long on its own is cut between characters
    or Latin words. A tagged syllable counts as one character. Lines with nothing to say, such as
    a row of dots, are dropped.

    Returns a list of (chunk_text, trailing_punct) pairs so callers can insert natural pauses
    between stitched chunks. Inline <|phon_start|>...<|phon_end|> spans are kept atomic.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    placeholders: list[str] = []

    def _mask(match: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(match.group(0))
        return f"\ue000{idx}\ue001"

    masked = _PHON_SPAN_RE.sub(_mask, cleaned)

    def _unmask(s: str) -> str:
        return re.sub(r"\uE000(\d+)\uE001", lambda m: placeholders[int(m.group(1))], s)

    def _visible_len(s: str) -> int:
        return len(re.sub(r"\uE000(\d+)\uE001", lambda m: _phon_placeholder(placeholders[int(m.group(1))]), s))

    chunks: list[tuple[str, str]] = []
    cur_text = ""
    cur_punct = ""

    def _flush() -> None:
        nonlocal cur_text, cur_punct
        if re.search(r"\w", cur_text):
            chunks.append((_unmask(cur_text.strip()), cur_punct))
        cur_text = cur_punct = ""

    parts = _CLAUSE_SPLIT_RE.split(masked)
    for i in range(0, len(parts), 2):
        punct = parts[i + 1] if i + 1 < len(parts) else ""
        if not parts[i] and not punct:
            continue
        clause = parts[i] + punct.replace("\n", "")
        if _visible_len((cur_text + clause).strip()) > max_chars:
            _flush()
        if _visible_len(clause.strip()) > max_chars:
            for unit in _UNIT_RE.findall(clause):
                if _visible_len((cur_text + unit).strip()) > max_chars:
                    _flush()
                cur_text += unit
        else:
            cur_text += clause
        cur_punct = punct.rstrip("」』”’）)】》\n")[-1:] or ("\n" if "\n" in punct else "")
        if "\n" in punct:
            _flush()
    _flush()
    return chunks


def pause_ms_for_punct(punct: str) -> int:
    """Return target silence duration in milliseconds after a chunk's trailing punctuation."""
    if punct in ("。", "！", "？", "!", "?", ".", "\n"):
        return 200
    if punct in ("；", ";"):
        return 120
    return 100


def trim_silence(wav, sr: int, threshold: float = 0.008, pad_head_s: float = 0.04, pad_tail_s: float = 0.08):
    """Trim excessive leading and trailing silence from a 1D float waveform."""
    import numpy as np

    arr = np.asarray(wav, dtype=np.float32)
    idx = np.where(np.abs(arr) > threshold)[0]
    if idx.size == 0:
        return arr
    start = max(0, int(idx[0]) - int(pad_head_s * sr))
    end = min(arr.shape[0], int(idx[-1]) + int(pad_tail_s * sr))
    return arr[start:end]


def stitch_chunks(wavs: list, puncts: list[str], sr: int, fade_ms: float = 5.0):
    """Concatenate chunk waveforms with punctuation-aware pauses and short linear fades."""
    import numpy as np

    if not wavs:
        return np.zeros(0, dtype=np.float32)
    if len(wavs) == 1:
        return np.asarray(wavs[0], dtype=np.float32)

    fade_n = max(1, int(sr * fade_ms / 1000.0))
    pieces: list = []
    for i, raw in enumerate(wavs):
        seg = np.asarray(raw, dtype=np.float32).copy()
        n = seg.shape[0]
        fn = min(fade_n, n // 4)
        if fn > 1:
            ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)
            seg[:fn] *= ramp
            seg[-fn:] *= ramp[::-1]
        pieces.append(seg)
        if i + 1 < len(wavs):
            gap_ms = pause_ms_for_punct(puncts[i] if i < len(puncts) else "")
            pieces.append(np.zeros(int(sr * gap_ms / 1000.0), dtype=np.float32))
    return np.concatenate(pieces, axis=0)


def estimate_max_new_tokens(text: str) -> int:
    """Compute a conservative max_new_tokens cap (12.5 Hz codec) for a chunk."""
    visible = _PHON_SPAN_RE.sub(lambda m: _phon_placeholder(m.group(0)), text)
    n_cjk = len(_CJK_RE.findall(visible))
    # A digit can take two syllables: 50 is read as 五十.
    n_words = len(re.findall(r"[A-Za-z]+|[0-9]", visible))
    units = max(4, n_cjk + 2 * n_words)
    est_sec = 0.45 * units + 1.5
    return max(128, min(2048, int(est_sec * 12.5 * 2.0) + 16))


def _import_hk_preprocess():
    """Import hk_preprocess whether executed as a module or as `python examples/synthesize.py`."""
    try:
        from examples import hk_preprocess
    except ImportError:
        import hk_preprocess  # type: ignore[no-redef]
    return hk_preprocess


def prepare_input_text(
    raw_text: str,
    *,
    preprocess: bool = False,
    hk_lexicon: bool = False,
    lexicon_path: str | Path | None = None,
) -> str:
    """Apply optional Stage 1+2 HK text preprocessing and Stage 3 pronunciation lexicon tagging.

    When all opt-in flags are disabled (the default), returns `raw_text` unchanged.
    """
    use_lexicon = bool(hk_lexicon or lexicon_path is not None)
    if not preprocess and not use_lexicon:
        return raw_text
    hk_prep = _import_hk_preprocess()
    return hk_prep.preprocess_hk_text(
        raw_text,
        normalize_numbers=bool(preprocess),
        normalize_punctuation=bool(preprocess),
        ensure_terminal_punct=bool(preprocess),
        apply_lexicon=use_lexicon,
        lexicon_path=lexicon_path,
    )


def prepare_chunks(
    raw_text: str,
    *,
    max_chars: int = 55,
    preprocess: bool = False,
    hk_lexicon: bool = False,
    lexicon_path: str | Path | None = None,
) -> list[tuple[str, str]]:
    """Prepare and chunk text for synthesis, preserving exact default behavior when opt-in flags are off."""
    prepared = prepare_input_text(
        raw_text,
        preprocess=preprocess,
        hk_lexicon=hk_lexicon,
        lexicon_path=lexicon_path,
    )
    if max_chars <= 0:
        return [(prepared.strip(), "")] if prepared.strip() else []
    if preprocess:
        hk_prep = _import_hk_preprocess()
        segments = hk_prep.split_long_or_multi_sentence(prepared, max_chars=max_chars, split_multi_sentence=True)
        out: list[tuple[str, str]] = []
        for seg in segments:
            tail = seg.rstrip("」』”’）)】》")[-1:]
            punct = tail if tail in "。！？!?；;，、,." else ""
            out.append((seg, punct))
        return out
    return split_text_chunks(prepared, max_chars=max_chars)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--model",
        default="koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview",
        help="Hugging Face repo ID or local model directory",
    )
    ap.add_argument("--ref-audio", required=True, help="Path to 5 to 15 second reference voice audio (WAV/FLAC/MP3)")
    ap.add_argument("--ref-text", default=None, help="Exact transcript of --ref-audio (required unless --x-vector-only)")
    ap.add_argument("--x-vector-only", action="store_true", help="Clone voice from speaker embedding only (no ref_text needed)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text to synthesize")
    group.add_argument("--text-file", type=Path, help="UTF-8 text file to synthesize")
    ap.add_argument("--out", type=Path, default=Path("out.wav"), help="Output 24 kHz WAV path")
    ap.add_argument("--device", default="cuda:0", help="PyTorch device map (e.g. cuda:0, cpu)")
    ap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16", help="Model weight dtype")
    ap.add_argument(
        "--max-chars",
        type=int,
        default=55,
        help="Max visible characters per chunk (0 disables splitting, and audio then stops at about 160 seconds)",
    )
    ap.add_argument(
        "--preprocess",
        action="store_true",
        help="Apply Stage 1+2 HK Cantonese text normalization and punctuation hygiene before chunking",
    )
    ap.add_argument(
        "--hk-lexicon",
        action="store_true",
        help="Apply Stage 3 optional HK Cantonese pronunciation and kin-reduplication lexicon tags",
    )
    ap.add_argument(
        "--lexicon-path",
        type=Path,
        default=None,
        help="Optional custom JSON lexicon path (enables Stage 3 pronunciation tagging when set)",
    )
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible sampling")
    ap.add_argument("--temperature", type=float, default=0.9, help="Talker sampling temperature")
    ap.add_argument("--top-k", type=int, default=50, help="Talker top-k")
    ap.add_argument("--top-p", type=float, default=1.0, help="Talker top-p")
    ap.add_argument("--repetition-penalty", type=float, default=1.05, help="Talker repetition penalty")
    ap.add_argument("--subtalker-temperature", type=float, default=0.38, help="Code predictor temperature")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if not args.x_vector_only and not (args.ref_text and args.ref_text.strip()):
        ap.error("--ref-text is required for ICL mode (or pass --x-vector-only)")

    if not Path(args.ref_audio).is_file():
        ap.error(f"--ref-audio file not found: {args.ref_audio}")
    if args.text_file is not None and not args.text_file.is_file():
        ap.error(f"--text-file file not found: {args.text_file}")
    if args.lexicon_path is not None and not args.lexicon_path.is_file():
        ap.error(f"--lexicon-path file not found: {args.lexicon_path}")

    if args.max_chars < 0:
        ap.error("--max-chars must be zero or positive")
    for source in (Path(args.ref_audio), args.text_file, args.lexicon_path):
        if source is not None and args.out.exists() and args.out.samefile(source):
            ap.error("--out must be different from input files")
    try:
        raw_text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        ap.error(f"Cannot read --text-file as UTF-8: {error}")
    try:
        chunks = prepare_chunks(
            raw_text,
            max_chars=args.max_chars,
            preprocess=bool(args.preprocess),
            hk_lexicon=bool(args.hk_lexicon),
            lexicon_path=args.lexicon_path,
        )
    except (OSError, ValueError) as error:
        ap.error(f"Cannot prepare input text or lexicon: {error}")
    if not chunks:
        ap.error("Input text is empty")

    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    tts = Qwen3TTSModel.from_pretrained(
        args.model,
        dtype=dtype_map[args.dtype],
        device_map=args.device,
    )
    prompt = tts.create_voice_clone_prompt(
        ref_audio=str(args.ref_audio),
        ref_text=None if args.x_vector_only else args.ref_text,
        x_vector_only_mode=bool(args.x_vector_only),
    )

    rendered = []
    puncts = []
    sr_out = 24000
    for idx, (chunk_text, punct) in enumerate(chunks):
        if args.seed is not None:
            s = int(args.seed) + idx * 1009
            torch.manual_seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
        wavs, sr = tts.generate_voice_clone(
            text=chunk_text,
            language="auto",
            voice_clone_prompt=prompt,
            non_streaming_mode=True,
            max_new_tokens=estimate_max_new_tokens(chunk_text),
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            subtalker_dosample=True,
            subtalker_temperature=args.subtalker_temperature,
            subtalker_top_p=0.8,
            subtalker_top_k=15,
        )
        sr_out = int(sr)
        rendered.append(trim_silence(wavs[0], sr_out))
        puncts.append(punct)

    final_wav = stitch_chunks(rendered, puncts, sr_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), final_wav, sr_out)
    dur_s = float(len(final_wav)) / float(sr_out) if sr_out > 0 else 0.0
    print(f"Wrote {args.out} ({dur_s:.2f}s @ {sr_out} Hz, {len(chunks)} chunk(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())

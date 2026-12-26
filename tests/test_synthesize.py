"""Pure-CPU contract tests for koel-tts-pica repository and synthesize helper."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples import synthesize as synth  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_format_phon_tag_basic() -> None:
    out = synth.format_phon_tag("saa1 de1 ngau4")
    _check(out == "<|phon_start|>saa<|t1|> de<|t1|> ngau<|t4|><|phon_end|>", f"unexpected tag: {out}")


def test_format_phon_tag_rejects_bad_tone() -> None:
    bad = False
    try:
        synth.format_phon_tag("saa7")
    except ValueError:
        bad = True
    _check(bad, "expected ValueError for tone 7")


def test_split_text_chunks_respects_budget_and_atomic_tags() -> None:
    tag = synth.format_phon_tag("saa1 de1")
    text = f"今日天氣咁好，不如我哋陣間去食碗{tag}牛肉麵啦！食完之後再去銅鑼灣行下街，順便買杯凍檸茶飲返下，好唔好呀？"
    chunks = synth.split_text_chunks(text, max_chars=30)
    _check(len(chunks) >= 2, f"expected multiple chunks, got {chunks}")
    joined = "".join(c for c, _ in chunks)
    _check(joined == text, f"roundtrip mismatch: {joined!r} != {text!r}")
    _check(any(tag in c for c, _ in chunks), "inline phon tag was split across chunks")


def test_split_text_chunks_keeps_numbers_spaces_and_lines() -> None:
    for text, max_chars, expected in (
        ("第一行\n第二行", 55, [("第一行", "\n"), ("第二行", "")]),
        ("好呀。\n\n得閒再傾。", 55, [("好呀。", "。"), ("得閒再傾。", "。")]),
        ("Hello, world. 你好", 55, [("Hello, world. 你好", "")]),
        ("價錢係 1,000 蚊，平過 3.5 折", 14, [("價錢係 1,000 蚊，", "，"), ("平過 3.5 折", "")]),
    ):
        got = synth.split_text_chunks(text, max_chars=max_chars)
        _check(got == expected, f"{text!r}: {got}")


def test_split_text_chunks_cuts_long_clauses() -> None:
    tag = synth.format_phon_tag("saa1 de1")
    text = "我" * 40 + tag + "牛肉麵" + "hamburger" + "你" * 40
    chunks = synth.split_text_chunks(text, max_chars=30)
    _check("".join(c for c, _ in chunks) == text, f"text changed: {chunks}")
    _check(all(len(c.replace(tag, "字")) <= 30 for c, _ in chunks), f"too long: {chunks}")
    _check(any(tag in c for c, _ in chunks), "inline phon tag was split across chunks")
    _check(any("hamburger" in c for c, _ in chunks), "a word was split across chunks")


def test_split_text_chunks_keeps_punctuation_with_its_clause() -> None:
    for text, max_chars, expected in (
        ("我" * 30 + "。", 30, [("我" * 29, ""), ("我。", "。")]),
        ("佢話：「好呀。」跟住就走咗。", 8, [("佢話：「好呀。」", "。"), ("跟住就走咗。", "。")]),
        ("「好呀。」\n得閒再傾。", 55, [("「好呀。」", "。"), ("得閒再傾。", "。")]),
        ("好呀。\n……\n得閒再傾。", 55, [("好呀。", "。"), ("得閒再傾。", "。")]),
        ("。。。", 55, []),
    ):
        got = synth.split_text_chunks(text, max_chars=max_chars)
        _check(got == expected, f"{text!r}: {got}")


def test_tagged_syllables_count_towards_length() -> None:
    tag = synth.format_phon_tag(" ".join(["saa1"] * 40))
    chunks = synth.split_text_chunks("我哋去食" + tag + "牛肉麵", max_chars=40)
    _check([c for c, _ in chunks] == ["我哋去食", tag, "牛肉麵"], f"unexpected chunks: {chunks}")
    _check(synth.estimate_max_new_tokens(tag) == synth.estimate_max_new_tokens("沙" * 40), "tagged span got a shorter cap")
    _check(synth.estimate_max_new_tokens("𠮶" * 40) == synth.estimate_max_new_tokens("嗰" * 40), "rare character not counted")
    _check(synth.estimate_max_new_tokens("9" * 40) > synth.estimate_max_new_tokens("9"), "digits not counted")


def test_missing_input_files_are_reported_before_loading_the_model(tmp_path, capsys) -> None:
    missing = str(tmp_path / "missing.wav")
    try:
        synth.main(["--ref-audio", missing, "--x-vector-only", "--text", "你好"])
    except SystemExit as error:
        _check(error.code == 2, f"unexpected exit code {error.code}")
    _check("--ref-audio file not found" in capsys.readouterr().err, "missing file was not reported")


def test_stitch_chunks_and_trim_silence() -> None:
    sr = 24000
    tone_a = np.full(sr // 2, 0.2, dtype=np.float32)
    tone_b = np.full(sr // 2, -0.2, dtype=np.float32)
    stitched = synth.stitch_chunks([tone_a, tone_b], ["。", ""], sr=sr)
    expected_len = len(tone_a) + len(tone_b) + int(sr * 0.200)
    _check(len(stitched) == expected_len, f"unexpected stitched len {len(stitched)} != {expected_len}")

    padded = np.concatenate([np.zeros(sr, dtype=np.float32), tone_a, np.zeros(sr, dtype=np.float32)])
    trimmed = synth.trim_silence(padded, sr=sr)
    _check(len(trimmed) < len(padded), "trim_silence did not trim leading/trailing zeros")


def test_estimate_max_new_tokens_bounds() -> None:
    short_cap = synth.estimate_max_new_tokens("你好呀！")
    long_cap = synth.estimate_max_new_tokens("今日天氣真係幾好" * 8)
    _check(128 <= short_cap < long_cap <= 2048, f"unexpected caps: {short_cap}, {long_cap}")


def test_readme_hygiene_and_links() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for forbidden in ("\u2014", "\u2013", "\u2015", "/home/"):
        _check(forbidden not in readme, f"forbidden token {forbidden!r} found in README.md")
    _check("koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview" in readme, "missing HF repo reference in README.md")
    _check("Qwen/Qwen3-TTS-12Hz-1.7B-Base" in readme, "missing base model credit in README.md")
    _check("buymeacoffee.com/joe2643" in readme, "missing support link in README.md")


def test_required_repo_files_exist() -> None:
    for rel in (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "SHA256SUMS.txt",
        ".gitignore",
        ".github/FUNDING.yml",
        "assets/koelony-lockup.svg",
        "assets/koelony-lockup-inverse.svg",
        "examples/synthesize.py",
        "scripts/download_from_hf.sh",
    ):
        _check((REPO_ROOT / rel).is_file(), f"missing required file: {rel}")


def test_invalid_cli_inputs_fail_before_inference(tmp_path, capsys) -> None:
    ref = tmp_path / "ref.wav"
    ref.touch()
    source = tmp_path / "input.txt"
    source.write_bytes(bytes([255]))
    for options, message in (
        (["--text", "你好", "--max-chars", "-1"], "--max-chars"),
        (["--text-file", str(source)], "UTF-8"),
        (["--text", "你好", "--out", str(ref)], "--out"),
        (["--text-file", str(source), "--out", str(source)], "--out"),
    ):
        with pytest.raises(SystemExit) as error:
            synth.main(["--ref-audio", str(ref), "--x-vector-only", *options])
        assert error.value.code == 2
        assert message in capsys.readouterr().err

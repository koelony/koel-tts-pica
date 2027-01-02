#!/usr/bin/env python3
"""Pure-Python Hong Kong Cantonese text preprocessor and optional pronunciation lexicon tagger.

Zero external dependencies (Python >= 3.10 standard library only).

Stages:
  1. HK text normalization: Cantonese spoken numbers, HKD currency (368蚊, $368, HK$12.50),
     clock times (10點15分, 10:15, 2點半), percentages (15.5%), dates, and ordinals, while
     preserving plain decimals (3.14), hyphenated compounds (Wi-Fi, USB-C), model names,
     URLs, emails, CLI flags, and existing inline <|phon_start|>...<|phon_end|> spans.
  2. Punctuation and boundary hygiene: prose double-dash to comma pause, foreign-name
     interpunct removal between CJK characters (preserving 3.14 and turning Latin initials
     like C.S. into light spaces), ellipsis and compound ?!/!? normalization, idempotent
     CJK-to-Latin single-space insertion, short punctuationless title termination, and
     safe multi-sentence/long-form splitting.
  3. Optional HK pronunciation and kin-reduplication sandhi tagging using an Apache-2.0
     JSON lexicon with explicit negative-control guards, without modifying already-tagged
     <|phon_start|>...<|phon_end|> spans.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_LEXICON_PATH",
    "HKLexicon",
    "LexiconEntry",
    "TargetSpec",
    "apply_hk_lexicon",
    "digits_to_yue",
    "format_phon_tag",
    "load_hk_lexicon",
    "normalize_hk_numbers",
    "normalize_hk_punctuation",
    "num_to_yue",
    "preprocess_hk_text",
    "split_long_or_multi_sentence",
]

DEFAULT_LEXICON_PATH: Path = Path(__file__).resolve().parent.parent / "assets" / "hk_pronunciation_lexicon.json"

_DIGITS: str = "零一二三四五六七八九"
_CJK_CLASS: str = r"\u3400-\u9fff\U00020000-\U0003134f"
_OPEN_QUOTES: str = "「『（(“‘《〈【"
_CLOSE_QUOTES: str = "」』）)”’》〉】"
_ZH_NUM_CLASS: str = "零〇一二兩两三四五六七八九十百千萬億"
_RANGE_NUM_CLASS: str = "0-9零〇一二兩两三四五六七八九十百千萬億"
_PAUSE_PUNCT: frozenset[str] = frozenset("，,、；;：:。！？!?")
_TERMINAL_PUNCT: frozenset[str] = frozenset("。！？!?")
_NON_TERMINAL_PAUSE: frozenset[str] = frozenset("，,、；;：:")

_FW_DIGIT_TRANS = str.maketrans({chr(0xFF10 + i): str(i) for i in range(10)})

# Classifiers/units after which standalone 2 is spoken as 兩 in HK Cantonese.
# Calendar months (月) and day numbers (號) intentionally stay 二.
_LOENG_SINGLE_UNITS: frozenset[str] = frozenset(
    "個隻條張次點蚊位件本部架杯碗粒對雙份間層樓歲年週周星期分秒倍成折碼"
    "支枝頭款種樣句首場餐晚毫仙元塊嚿盒包袋瓶罐打斤磅尺吋米里步下吓頁段"
    "套組隊班批封棟座幢廳室人鐘天度日"
)
_LOENG_MULTI_UNITS: tuple[str, ...] = (
    "分鐘",
    "小時",
    "鐘頭",
    "星期",
    "禮拜",
    "個月",
    "蚊雞",
    "公斤",
    "公里",
    "厘米",
    "毫米",
    "公升",
    "毫升",
    "萬",
    "億",
    "千",
    "百",
)

# Protected spans that Stage 1 and Stage 2 must never break.
_PHON_SPAN_RE = re.compile(r"<\|phon_start\|>.*?<\|phon_end\|>|<phn>.*?</phn>", re.DOTALL)
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s\u3000-\u303f\uff00-\uffef\u4e00-\u9fff]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CLI_FLAG_RE = re.compile(r"(?<![A-Za-z0-9-])--[A-Za-z0-9][A-Za-z0-9_-]*")
_DECADE_RE = re.compile(r"(?<![A-Za-z0-9])'?(?:1[0-9]{3}|2[0-9]{3}|[1-9]0)'?s(?![A-Za-z0-9])")

# Latin or mixed alphanumeric words (Wi-Fi, USB-C, 800V, 320kW, GPT-4o, v3.1, node.js, BBC, VR).
# Excludes currency prefixes like HK$40 or US$50 so Stage 1 currency normalization can handle them.
_LATIN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"\d+(?:\.\d+)?[A-Za-z][A-Za-z0-9._+&#'-]*"
    r"|"
    r"(?!(?:HK|US|CN|NT|MOP|RMB|AUD|CAD|GBP|EUR|JPY)\s*[\$＄])"
    r"[A-Za-z][A-Za-z0-9._+&#'-]*(?:\+\+|#)?"
    r")"
)
_SPACE_MODEL_NUM_RE = re.compile(
    r"[ \t]+(?!(?:HK|ＨＫ|US)?[\$＄])"
    r"(?!\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\d))"
    r"(?!\d{1,2}[:：]\d{2}(?!\d))"
    r"(\d+(?:\.\d+)?[A-Za-z0-9._+-]*)"
    r"(?![0-9A-Za-z._+-])"
    r"(?![蚊元毫仙萬億千百年月日號點分秒%％個隻條張次位件本部架杯碗份間層歲人倍度:：])"
)
_SPACE_LATIN_NEXT_RE = re.compile(
    r"[ \t]+(?!(?:HK|US|CN|NT|MOP|RMB|AUD|CAD|GBP|EUR|JPY)\s*[\$＄])"
    r"[A-Za-z][A-Za-z0-9._+&#'-]*(?:\+\+|#)?"
)

# Plain decimal numbers like 3.14 (not currency, not percentage) are preserved intact.
_PLAIN_DECIMAL_RE = re.compile(r"(?<![0-9A-Za-z.])\d+\.\d+(?![0-9A-Za-z.%％蚊])")

# Stage 1 numeric patterns.
_ISO_DATE_RE = re.compile(r"(?<![0-9A-Za-z])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?![0-9A-Za-z])")
_CJK_FULL_DATE_RE = re.compile(r"(?<![0-9])(\d{4})年(\d{1,2})月(\d{1,2})([日號])")
_CJK_YEAR_MONTH_RE = re.compile(r"(?<![0-9])(\d{4})年(\d{1,2})月")
_CJK_MONTH_DAY_RE = re.compile(r"(?<![0-9])(\d{1,2})月(\d{1,2})([日號])")
_CJK_YEAR_RE = re.compile(r"(?<![0-9])(\d{4})年")
_CJK_MONTH_RE = re.compile(r"(?<![0-9])(\d{1,2})月")
_CJK_DAY_HO_RE = re.compile(r"(?<![0-9])(\d{1,2})號")

_CURRENCY_PREFIX_RE = re.compile(r"(?:(?:HK|ＨＫ)\s*[\$＄]|[\$＄])\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?([萬億])?")
_CURRENCY_MAN_RE = re.compile(r"(?<![0-9.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?蚊")

_CLOCK_COLON_RE = re.compile(r"(?<![0-9])(\d{1,2})[:：](\d{2})(?:[:：](\d{2}))?(?![0-9])")
_CLOCK_CJK_RE = re.compile(r"(?<![0-9])(\d{1,2})點(\d{1,2})分(?:(\d{1,2})秒)?")
_CLOCK_CJK_HALF_RE = re.compile(r"(?<![0-9])(\d{1,2})點半")

_PERCENT_RE = re.compile(r"(?<![0-9])(-?\d{1,3}(?:,\d{3})+|-?\d+)(?:\.(\d+))?[%％]")
_ORDINAL_RE = re.compile(r"第(\d{1,3}(?:,\d{3})+|\d+)")
_NEG_INT_RE = re.compile(r"(?:(?<=^)|(?<=[\s，。！？；：、(\[「『\u4e00-\u9fff]))-(\d{1,3}(?:,\d{3})+|\d+)(?![0-9.])")
_INTEGER_RE = re.compile(r"(?<![0-9.])(\d{1,3}(?:,\d{3})+|\d+)(?![0-9.])")

# Stage 2 punctuation & boundary hygiene patterns.
_CJK_INTERPUNCT_RE = re.compile(rf"(?<=[{_CJK_CLASS}])(?<![{_ZH_NUM_CLASS}])[·・‧．](?=[{_CJK_CLASS}])")
_LATIN_INITIALS_FULLWIDTH_RE = re.compile(rf"(?<![A-Za-z0-9])((?:[A-Z][．・‧·][ \t]*)+)(?=[A-Z\s{_CJK_CLASS}]|$)")
_LATIN_INITIALS_ASCII_RE = re.compile(rf"(?<![A-Za-z0-9])((?:[A-Z]\.){{2,}})(?=[{_CJK_CLASS}\s]|$)")
_PROSE_DASH_RE = re.compile(r"[ \t]*(?:[\u2014\u2500]+|(?<![A-Za-z0-9-])-{2,}(?![A-Za-z0-9-]))[ \t]*")
_ELLIPSIS_RE = re.compile(r"[ \t]*(?:\u2026+|(?<![.])\.{3,}(?!\.)|。{3,})[ \t]*")
_COMPOUND_Q_EXCL_CJK_RE = re.compile(r"(?:？！|！？)+")
_COMPOUND_Q_EXCL_ASCII_RE = re.compile(r"(?:\?!|!\?)+")

_RANGE_LEFT_RE = re.compile(
    rf"(?:[{_RANGE_NUM_CLASS}][A-Za-z{_CJK_CLASS}]{{0,3}}[%℃°]?|"
    rf"(?:星期|禮拜|[周週])[{_RANGE_NUM_CLASS}日天])\s*$"
)
_RANGE_RIGHT_RE = re.compile(rf"^\s*(?:[上下]午|星期|禮拜|[周週])?\s*[{_RANGE_NUM_CLASS}]")

# CJK <-> Latin boundary spacing (protects pure digits like 3.14 while spacing BBC, VR, Wi-Fi, 320kW).
_LATIN_ALNUM_SPAN_RE = re.compile(r"(?:\d+(?:\.\d+)?[A-Za-z][A-Za-z0-9._+&#'-]*|[A-Za-z][A-Za-z0-9._+&#'-]*(?:\+\+|#)?)")
_CJK_CHAR_RE = re.compile(rf"[{_CJK_CLASS}]")
_DUP_COMMA_RE = re.compile(r"，{2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# Jyutping, regex core extraction, and splitting patterns.
_JYUTPING_SYL_RE = re.compile(r"^([a-z]+)([1-6])$")
_REGEX_CORE_EXTRACT_RE = re.compile(r"\(\?P<core>([^)]+)\)")
_SENTENCE_SPLIT_RE = re.compile(r"([。！？!?]+[」』”’）)】》]*)")
_CLAUSE_SPLIT_RE = re.compile(r"((?:[。！？!?；;，、]|,(?!\d)|\.(?=[\s」』”’）)】》]|$))+[」』”’）)】》]*)")
_UNIT_SPLIT_RE = re.compile(
    r"(?:\ue000\d+\ue001|[A-Za-z0-9][A-Za-z0-9.,'’-]*|.)[。！？!?；;：:，、,.…」』”’）)】》]*\s*",
    re.DOTALL,
)


@dataclass(frozen=True)
class TargetSpec:
    """Character-level pronunciation override inside a matched lexicon core."""

    offset: int
    char: str
    jyutping: str


@dataclass(frozen=True)
class LexiconEntry:
    """Single pronunciation override rule (literal or boundary-guarded regex)."""

    term: str
    category: str
    match_type: str
    pattern: str
    targets: tuple[TargetSpec, ...]
    whole_span_tag: str = ""
    compiled_regex: re.Pattern[str] | None = None
    trigger_substring: str = ""


@dataclass(frozen=True)
class HKLexicon:
    """Compiled HK Cantonese pronunciation lexicon and negative-control guards."""

    schema_version: str
    literal_entries: dict[str, LexiconEntry]
    regex_entries: tuple[LexiconEntry, ...]
    guard_terms: frozenset[str]
    first_char_terms: dict[str, tuple[tuple[str, bool], ...]]
    regex_by_trigger_char: dict[str, tuple[LexiconEntry, ...]]
    fallback_regex_entries: tuple[LexiconEntry, ...]


def format_phon_tag(jyutping_phrase: str, *, per_syllable: bool = False) -> str:
    """Convert space-separated Jyutping syllables into Pica inline phoneme tags.

    Default (`per_syllable=False`) matches `examples/synthesize.py`:
        'saa1 de1' -> '<|phon_start|>saa<|t1|> de<|t1|><|phon_end|>'
    When `per_syllable=True`:
        'saa1 de1' -> '<|phon_start|>saa<|t1|><|phon_end|><|phon_start|>de<|t1|><|phon_end|>'
    """
    tokens: list[str] = []
    for raw in jyutping_phrase.strip().split():
        m = _JYUTPING_SYL_RE.match(raw.lower())
        if m is None:
            raise ValueError(f"Invalid Jyutping syllable with tone 1-6: {raw!r}")
        base, tone = m.group(1), m.group(2)
        tokens.append(f"{base}<|t{tone}|>")
    if not tokens:
        raise ValueError("jyutping_phrase must contain at least one syllable")
    if per_syllable:
        return "".join(f"<|phon_start|>{tok}<|phon_end|>" for tok in tokens)
    return "<|phon_start|>" + " ".join(tokens) + "<|phon_end|>"


def digits_to_yue(digit_str: str) -> str:
    """Convert ASCII digits one-by-one into Traditional HK Cantonese characters."""
    out: list[str] = []
    for ch in digit_str:
        if "0" <= ch <= "9":
            out.append(_DIGITS[ord(ch) - 48])
        else:
            raise ValueError(f"Expected ASCII digits, got {digit_str!r}")
    return "".join(out)


def _under_10k(n: int, *, leading: bool = True) -> str:
    if n <= 0 or n >= 10000:
        raise ValueError(f"Expected 1 <= n <= 9999, got {n}")
    parts: list[str] = []
    zero_pending = False
    started = False
    rem = n
    for val, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d = rem // val
        rem %= val
        if d:
            if zero_pending:
                parts.append("零")
                zero_pending = False
            parts.append(_DIGITS[d] + unit)
            started = True
        elif started and rem:
            zero_pending = True
    text = "".join(parts)
    if leading and text.startswith("一十"):
        text = text[1:]
    return text


def num_to_yue(n: int, *, use_loeng_for_two: bool = False) -> str:
    """Convert an integer into Traditional HK Cantonese cardinal text."""
    if n == 0:
        return "零"
    if n < 0:
        return "負" + num_to_yue(-n, use_loeng_for_two=use_loeng_for_two)
    if n == 2:
        return "兩" if use_loeng_for_two else "二"

    parts: list[str] = []
    rem = n
    for val, unit in ((10**12, "兆"), (10**8, "億"), (10**4, "萬"), (1, "")):
        chunk = rem // val
        rem %= val
        if chunk:
            is_first = not parts
            if not is_first and chunk < 1000:
                parts.append("零")
            parts.append(_under_10k(chunk, leading=is_first) + unit)
    out = re.sub(r"零+", "零", "".join(parts))
    return re.sub(r"^二(?=[百千萬億兆])", "兩", out)


def _decimal_parts_to_yue(int_part: str, frac_part: str | None) -> str:
    clean_int = int_part.replace(",", "")
    neg = clean_int.startswith("-")
    if neg:
        clean_int = clean_int[1:]
    val = int(clean_int) if clean_int else 0
    prefix = "負" if neg else ""
    base = prefix + num_to_yue(val, use_loeng_for_two=False)
    if frac_part:
        return f"{base}點{digits_to_yue(frac_part)}"
    return base


def _format_hkd(
    dollars_str: str,
    cents_str: str | None,
    *,
    scale_unit: str | None = None,
) -> str:
    dollars = int(dollars_str.replace(",", ""))
    if scale_unit:
        amt = _decimal_parts_to_yue(dollars_str, cents_str) if cents_str else num_to_yue(dollars, use_loeng_for_two=True)
        return f"{amt}{scale_unit}蚊"
    if not cents_str:
        return num_to_yue(dollars, use_loeng_for_two=True) + "蚊"

    padded = cents_str.ljust(2, "0")[:2]
    dime, cent = int(padded[0]), int(padded[1])
    if dime == 0 and cent == 0:
        return num_to_yue(dollars, use_loeng_for_two=True) + "蚊"

    out: list[str] = []
    if dollars > 0:
        out.append(num_to_yue(dollars, use_loeng_for_two=True) + "蚊")
    if dime > 0 and cent == 0:
        out.append(_DIGITS[dime] + "毫")
    elif dime == 0 and cent > 0:
        out.append(("零" if dollars > 0 else "") + _DIGITS[cent] + "仙")
    else:
        out.append(_DIGITS[dime] + "毫" + _DIGITS[cent] + "仙")
    return "".join(out)


def _format_clock(hour: int, minute: int, second: int | None = None) -> str:
    h_text = num_to_yue(hour, use_loeng_for_two=True) + "點"
    if second is not None:
        m_pre = "零" if 0 < minute < 10 else ""
        m_text = "零分" if minute == 0 else f"{m_pre}{num_to_yue(minute)}分"
        s_pre = "零" if 0 < second < 10 else ""
        s_text = "零秒" if second == 0 else f"{s_pre}{num_to_yue(second)}秒"
        return h_text + m_text + s_text
    if minute == 0:
        return h_text
    if minute < 10:
        return f"{h_text}零{num_to_yue(minute)}分"
    return f"{h_text}{num_to_yue(minute)}分"


def _expand_latin_phrase(work: str, end: int) -> int:
    cur = end
    while cur < len(work):
        m_num = _SPACE_MODEL_NUM_RE.match(work, cur)
        if m_num is not None:
            cur = m_num.end()
            continue
        m_lat = _SPACE_LATIN_NEXT_RE.match(work, cur)
        if m_lat is not None:
            cur = m_lat.end()
            continue
        break
    return cur


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda item: (item[0], -item[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _find_protected_spans(work: str, *, protect_plain_decimals: bool = True) -> list[tuple[int, int]]:
    raw: list[tuple[int, int]] = []
    for pat in (_PHON_SPAN_RE, _URL_RE, _EMAIL_RE, _CLI_FLAG_RE, _DECADE_RE):
        for m in pat.finditer(work):
            raw.append((m.start(), m.end()))

    pos = 0
    while pos < len(work):
        m = _LATIN_TOKEN_RE.search(work, pos)
        if m is None:
            break
        end = _expand_latin_phrase(work, m.end())
        raw.append((m.start(), end))
        pos = end

    if protect_plain_decimals:
        for m in _PLAIN_DECIMAL_RE.finditer(work):
            left_window = work[max(0, m.start() - 5) : m.start()]
            if re.search(r"(?:HK|ＨＫ)?\s*[\$＄]\s*$", left_window):
                continue
            raw.append((m.start(), m.end()))

    return _merge_spans(raw)


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    for s, e in spans:
        if s >= end:
            break
        if e > start:
            return True
    return False


def _follows_loeng_unit(text: str, pos: int) -> bool:
    if pos >= len(text):
        return False
    tail = text[pos:]
    if any(tail.startswith(unit) for unit in _LOENG_MULTI_UNITS):
        return True
    return text[pos] in _LOENG_SINGLE_UNITS


def _apply_span_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
    if not edits:
        return text
    edits_sorted = sorted(edits, key=lambda item: item[0])
    out: list[str] = []
    cursor = 0
    for start, end, rep in edits_sorted:
        if start > cursor:
            out.append(text[cursor:start])
        out.append(rep)
        cursor = end
    if cursor < len(text):
        out.append(text[cursor:])
    return "".join(out)


def normalize_hk_numbers(text: str) -> str:
    """Stage 1: Normalize HK Cantonese numbers, currency, clock time, dates, and percentages.

    Strictly preserves plain decimals (3.14), hyphenated Latin terms (Wi-Fi, USB-C),
    product/model strings, URLs, emails, CLI flags, and inline phoneme tags.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    if not text:
        return text

    work = text.translate(_FW_DIGIT_TRANS)
    occupied = _find_protected_spans(work, protect_plain_decimals=True)
    edits: list[tuple[int, int, str]] = []

    def _add(start: int, end: int, rep: str) -> None:
        if start >= end or _overlaps(start, end, occupied):
            return
        occupied.append((start, end))
        occupied.sort(key=lambda item: item[0])
        edits.append((start, end, rep))

    def _run(pattern: re.Pattern[str], builder: Callable[[re.Match[str]], str | None]) -> None:
        for m in pattern.finditer(work):
            if _overlaps(m.start(), m.end(), occupied):
                continue
            rep = builder(m)
            if rep is not None:
                _add(m.start(), m.end(), rep)

    # 1. Dates and years.
    def _iso_date(m: re.Match[str]) -> str | None:
        y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return None
        return f"{digits_to_yue(y)}年{num_to_yue(mo)}月{num_to_yue(d)}日"

    def _full_date(m: re.Match[str]) -> str | None:
        y, mo, d, suf = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return None
        return f"{digits_to_yue(y)}年{num_to_yue(mo)}月{num_to_yue(d)}{suf}"

    def _ym_date(m: re.Match[str]) -> str | None:
        y, mo = m.group(1), int(m.group(2))
        if not (1 <= mo <= 12):
            return None
        return f"{digits_to_yue(y)}年{num_to_yue(mo)}月"

    def _md_date(m: re.Match[str]) -> str | None:
        mo, d, suf = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return None
        return f"{num_to_yue(mo)}月{num_to_yue(d)}{suf}"

    _run(_ISO_DATE_RE, _iso_date)
    _run(_CJK_FULL_DATE_RE, _full_date)
    _run(_CJK_YEAR_MONTH_RE, _ym_date)
    _run(_CJK_MONTH_DAY_RE, _md_date)
    _run(_CJK_YEAR_RE, lambda m: f"{digits_to_yue(m.group(1))}年")
    _run(_CJK_MONTH_RE, lambda m: f"{num_to_yue(int(m.group(1)))}月" if 1 <= int(m.group(1)) <= 12 else None)
    _run(_CJK_DAY_HO_RE, lambda m: f"{num_to_yue(int(m.group(1)))}號" if 1 <= int(m.group(1)) <= 31 else None)

    # 2. HKD currency ($368, HK$368, HK$12.50, 368蚊, 2000蚊).
    _run(_CURRENCY_PREFIX_RE, lambda m: _format_hkd(m.group(1), m.group(2), scale_unit=m.group(3)))
    _run(_CURRENCY_MAN_RE, lambda m: _format_hkd(m.group(1), m.group(2)))

    # 3. Clock times (10:15, 10點15分, 2點半).
    def _clock_match(m: re.Match[str]) -> str | None:
        h, mi = int(m.group(1)), int(m.group(2))
        sec = int(m.group(3)) if m.group(3) is not None else None
        if not (0 <= h <= 24 and 0 <= mi <= 59):
            return None
        if sec is not None and not (0 <= sec <= 59):
            return None
        return _format_clock(h, mi, sec)

    _run(_CLOCK_COLON_RE, _clock_match)
    _run(_CLOCK_CJK_RE, _clock_match)
    _run(
        _CLOCK_CJK_HALF_RE,
        lambda m: f"{num_to_yue(int(m.group(1)), use_loeng_for_two=True)}點半" if 0 <= int(m.group(1)) <= 24 else None,
    )

    # 4. Percentages (15.5%, 100%, 0.5%, -3.2%).
    _run(_PERCENT_RE, lambda m: "百分之" + _decimal_parts_to_yue(m.group(1), m.group(2)))

    # 5. Ordinals (第2, 第10).
    _run(_ORDINAL_RE, lambda m: "第" + num_to_yue(int(m.group(1).replace(",", "")), use_loeng_for_two=False))

    # 6. Signed and unsigned integers.
    _run(_NEG_INT_RE, lambda m: "負" + num_to_yue(int(m.group(1).replace(",", "")), use_loeng_for_two=False))

    def _int_match(m: re.Match[str]) -> str:
        raw = m.group(1)
        val = int(raw.replace(",", ""))
        if "," not in raw and len(raw) > 1 and raw.startswith("0"):
            return digits_to_yue(raw)
        use_loeng = val == 2 and _follows_loeng_unit(work, m.end())
        return num_to_yue(val, use_loeng_for_two=use_loeng)

    _run(_INTEGER_RE, _int_match)

    return _apply_span_edits(text, edits)


def _is_range_bridge(left: str, right: str) -> bool:
    return bool(_RANGE_LEFT_RE.search(left) and _RANGE_RIGHT_RE.match(right))


def _insert_cjk_latin_spaces(text: str) -> str:
    """Insert a single ASCII space at CJK-Latin boundaries outside protected spans."""
    placeholders: list[str] = []

    def _mask(m: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"\ue000{idx}\ue001"

    masked = _PHON_SPAN_RE.sub(_mask, text)
    masked = _URL_RE.sub(_mask, masked)
    masked = _EMAIL_RE.sub(_mask, masked)

    out: list[str] = []
    cursor = 0
    for m in _LATIN_ALNUM_SPAN_RE.finditer(masked):
        s, e = m.start(), m.end()
        seg = masked[cursor:s]
        if seg and _CJK_CHAR_RE.match(seg[-1]):
            out.append(seg)
            out.append(" ")
        else:
            out.append(seg)
        out.append(m.group(0))
        if e < len(masked) and _CJK_CHAR_RE.match(masked[e]):
            out.append(" ")
        cursor = e
    out.append(masked[cursor:])
    spaced = _MULTI_SPACE_RE.sub(" ", "".join(out))
    return re.sub(r"\ue000(\d+)\ue001", lambda m: placeholders[int(m.group(1))], spaced)


def _ensure_short_title_termination(text: str) -> str:
    """Append terminal full stop to punctuationless lines/titles to prevent early ICL EOS."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return text
    result: list[str] = []
    for raw_line in lines:
        body = raw_line.rstrip("\r\n")
        eol = raw_line[len(body) :]
        stripped = body.rstrip()
        if not stripped:
            result.append(raw_line)
            continue
        core = stripped.rstrip(_CLOSE_QUOTES)
        if not core:
            result.append(raw_line)
            continue
        last_ch = core[-1]
        if last_ch in _TERMINAL_PUNCT or last_ch in _NON_TERMINAL_PAUSE or last_ch == ".":
            result.append(raw_line)
            continue
        result.append(stripped + "。" + eol)
    return "".join(result)


def normalize_hk_punctuation(text: str, *, ensure_terminal_punct: bool = True) -> str:
    """Stage 2: Punctuation and boundary hygiene addressing Issues #4 and #5."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    if not text:
        return text

    # Pass A: Latin initials with fullwidth/middle dots (C．S．陳先生 -> C S 陳先生) and tight ASCII (C.S.陳先生).
    hard_protected = _merge_spans(
        [(m.start(), m.end()) for pat in (_PHON_SPAN_RE, _URL_RE, _EMAIL_RE, _CLI_FLAG_RE) for m in pat.finditer(text)]
    )
    init_edits: list[tuple[int, int, str]] = []
    for pat in (_LATIN_INITIALS_FULLWIDTH_RE, _LATIN_INITIALS_ASCII_RE):
        for m in pat.finditer(text):
            if _overlaps(m.start(), m.end(), hard_protected):
                continue
            letters = re.findall(r"[A-Z]", m.group(1))
            if not letters:
                continue
            rep = " ".join(letters)
            after = text[m.end() : m.end() + 1]
            if after and not after.isspace() and after not in _PAUSE_PUNCT and after not in _CLOSE_QUOTES:
                rep = rep + " "
            init_edits.append((m.start(), m.end(), rep))
            hard_protected.append((m.start(), m.end()))
            hard_protected.sort(key=lambda item: item[0])
    work = _apply_span_edits(text, init_edits)

    # Pass B: CJK middle dots, prose dashes, ellipses, and compound ?!/!?.
    occupied = _find_protected_spans(work, protect_plain_decimals=True)
    edits: list[tuple[int, int, str]] = []

    def _add(start: int, end: int, rep: str) -> None:
        if start >= end or _overlaps(start, end, occupied):
            return
        if work[start:end] == rep:
            return
        occupied.append((start, end))
        occupied.sort(key=lambda item: item[0])
        edits.append((start, end, rep))

    for m in _CJK_INTERPUNCT_RE.finditer(work):
        _add(m.start(), m.end(), "")

    for m in _PROSE_DASH_RE.finditer(work):
        s, e = m.start(), m.end()
        if _overlaps(s, e, occupied):
            continue
        core = work[s:e].strip()
        left = work[:s]
        right = work[e:]
        if _is_range_bridge(left, right):
            continue
        if len(core) == 1 and core in ("\u2014", "\u2500"):
            if not (
                re.search(rf"[{_CJK_CLASS}" + re.escape(_CLOSE_QUOTES) + r"]\s*$", left)
                and re.match(rf"^\s*[{_CJK_CLASS}" + re.escape(_OPEN_QUOTES) + r"A-Za-z0-9]", right)
            ):
                continue
        left_s = left.rsplit("\n", 1)[-1].rstrip()
        right_s = right.split("\n", 1)[0].lstrip()
        if not left_s or left_s[-1] in _OPEN_QUOTES:
            _add(s, e, "")
        elif not right_s or all(ch in _CLOSE_QUOTES for ch in right_s):
            _add(s, e, "" if left_s[-1] in _TERMINAL_PUNCT else "。")
        elif left_s[-1] in _PAUSE_PUNCT or right_s[0] in _PAUSE_PUNCT:
            _add(s, e, "")
        else:
            _add(s, e, "，")

    for m in _ELLIPSIS_RE.finditer(work):
        s, e = m.start(), m.end()
        if _overlaps(s, e, occupied):
            continue
        left = work[:s]
        right = work[e:]
        if re.search(r"\d\s*$", left) and re.match(r"^\s*\d", right):
            continue
        left_s = left.rsplit("\n", 1)[-1].rstrip()
        right_s = right.split("\n", 1)[0].lstrip()
        if not left_s or left_s[-1] in _OPEN_QUOTES:
            _add(s, e, "")
        elif not right_s or all(ch in _CLOSE_QUOTES for ch in right_s):
            _add(s, e, "" if left_s[-1] in _TERMINAL_PUNCT else "。")
        elif left_s[-1] in _PAUSE_PUNCT or right_s[0] in _PAUSE_PUNCT:
            _add(s, e, "")
        else:
            _add(s, e, "，")

    for m in _COMPOUND_Q_EXCL_CJK_RE.finditer(work):
        _add(m.start(), m.end(), "？")
    for m in _COMPOUND_Q_EXCL_ASCII_RE.finditer(work):
        left_s = work[: m.start()].rstrip()
        rep = "？" if (left_s and _CJK_CHAR_RE.match(left_s[-1])) else "?"
        _add(m.start(), m.end(), rep)

    work = _apply_span_edits(work, edits)
    work = _DUP_COMMA_RE.sub("，", work)
    work = _insert_cjk_latin_spaces(work)
    if ensure_terminal_punct:
        work = _ensure_short_title_termination(work)
    return work


def _render_core_with_targets(core_text: str, entry: LexiconEntry) -> str:
    """Render a matched core substring by replacing targeted offsets with Pica 1 inline tags."""
    if not entry.targets:
        return entry.whole_span_tag if entry.whole_span_tag else core_text

    target_by_offset: dict[int, str] = {}
    for spec in entry.targets:
        if 0 <= spec.offset < len(core_text):
            target_by_offset[spec.offset] = spec.jyutping

    out: list[str] = []
    idx = 0
    n = len(core_text)
    while idx < n:
        if idx in target_by_offset:
            run_syls: list[str] = []
            while idx < n and idx in target_by_offset:
                run_syls.append(target_by_offset[idx])
                idx += 1
            out.append(format_phon_tag(" ".join(run_syls)))
        else:
            out.append(core_text[idx])
            idx += 1
    return "".join(out)


def _extract_regex_trigger(pattern: str) -> str:
    m = _REGEX_CORE_EXTRACT_RE.search(pattern)
    if m is None:
        return ""
    core_raw = m.group(1)
    if re.search(r"[\\\[\]().*+?|^${}]", core_raw):
        return ""
    return core_raw


def _parse_lexicon_payload(payload: dict[str, Any]) -> HKLexicon:
    schema_version = str(payload.get("schema_version", payload.get("version", "1.0")))
    literal_entries: dict[str, LexiconEntry] = {}
    regex_entries: list[LexiconEntry] = []
    guard_terms: set[str] = set()

    for raw in payload.get("guards", []):
        if isinstance(raw, str):
            term = raw.strip()
        elif isinstance(raw, dict):
            term = str(raw.get("term", "")).strip()
        else:
            continue
        if term:
            guard_terms.add(term)

    # Support optional flat {"overrides": {"沙嗲": "saa1 de1"}} shorthand in custom lexicons.
    overrides = payload.get("overrides")
    if isinstance(overrides, dict):
        for raw_term, raw_jp in overrides.items():
            term = str(raw_term).strip()
            jp = str(raw_jp).strip()
            if term and jp:
                tag = format_phon_tag(jp)
                literal_entries[term] = LexiconEntry(
                    term=term,
                    category="custom",
                    match_type="literal",
                    pattern=term,
                    targets=(),
                    whole_span_tag=tag,
                )

    for raw in payload.get("entries", []):
        if not isinstance(raw, dict):
            continue
        term = str(raw.get("term", "")).strip()
        if not term:
            continue
        action = str(raw.get("action", "emit")).strip()
        if action == "guard":
            guard_terms.add(term)
            continue

        category = str(raw.get("category", "hk_word")).strip()
        match_type = str(raw.get("match_type", "literal")).strip()
        pattern = str(raw.get("pattern", term)).strip() or term

        raw_targets = raw.get("targets")
        targets: list[TargetSpec] = []
        whole_tag = ""
        if isinstance(raw_targets, list) and raw_targets:
            for item in raw_targets:
                if not isinstance(item, dict):
                    continue
                jp = str(item.get("jyutping", "")).strip()
                # Validate syllable eagerly at load time.
                format_phon_tag(jp)
                targets.append(
                    TargetSpec(
                        offset=int(item["offset"]),
                        char=str(item.get("char", "")),
                        jyutping=jp,
                    )
                )
        else:
            jp_phrase = str(raw.get("jyutping", "")).strip()
            if not jp_phrase:
                continue
            whole_tag = format_phon_tag(jp_phrase)

        if match_type == "regex":
            compiled = re.compile(pattern)
            if "core" not in compiled.groupindex:
                raise ValueError(f"Regex lexicon entry {term!r} must define a (?P<core>...) capture group")
            trigger = _extract_regex_trigger(pattern)
            regex_entries.append(
                LexiconEntry(
                    term=term,
                    category=category,
                    match_type="regex",
                    pattern=pattern,
                    targets=tuple(targets),
                    whole_span_tag=whole_tag,
                    compiled_regex=compiled,
                    trigger_substring=trigger,
                )
            )
        elif match_type == "literal":
            literal_entries[pattern] = LexiconEntry(
                term=term,
                category=category,
                match_type="literal",
                pattern=pattern,
                targets=tuple(targets),
                whole_span_tag=whole_tag,
            )
        else:
            raise ValueError(f"Unsupported lexicon match_type {match_type!r} for {term!r}")

    # Build fast first-character index for all literal terms (guards + emits).
    grouped: dict[str, list[tuple[str, bool]]] = {}
    for g in guard_terms:
        grouped.setdefault(g[0], []).append((g, True))
    for term in literal_entries:
        if term not in guard_terms:
            grouped.setdefault(term[0], []).append((term, False))
    first_char_terms: dict[str, tuple[tuple[str, bool], ...]] = {
        ch: tuple(sorted(items, key=lambda pair: (-len(pair[0]), 0 if pair[1] else 1, pair[0]))) for ch, items in grouped.items()
    }

    # Index regex rules by first character of their literal core trigger for sub-ms scanning.
    regex_by_char: dict[str, list[LexiconEntry]] = {}
    fallback_regex: list[LexiconEntry] = []
    for entry in regex_entries:
        if entry.trigger_substring:
            regex_by_char.setdefault(entry.trigger_substring[0], []).append(entry)
        else:
            fallback_regex.append(entry)

    return HKLexicon(
        schema_version=schema_version,
        literal_entries=literal_entries,
        regex_entries=tuple(regex_entries),
        guard_terms=frozenset(guard_terms),
        first_char_terms=first_char_terms,
        regex_by_trigger_char={ch: tuple(items) for ch, items in regex_by_char.items()},
        fallback_regex_entries=tuple(fallback_regex),
    )


@lru_cache(maxsize=8)
def _load_lexicon_cached(resolved_path: str) -> HKLexicon:
    path = Path(resolved_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Lexicon JSON root must be an object: {path}")
    return _parse_lexicon_payload(payload)


def load_hk_lexicon(lexicon_path: str | Path | None = None) -> HKLexicon:
    """Load and cache the HK Cantonese pronunciation lexicon JSON."""
    path = Path(lexicon_path) if lexicon_path is not None else DEFAULT_LEXICON_PATH
    if not path.is_file():
        raise FileNotFoundError(f"HK pronunciation lexicon not found: {path}")
    return _load_lexicon_cached(str(path.resolve()))


def _apply_lexicon_to_plain_segment(segment: str, lexicon: HKLexicon) -> str:
    """Resolve guards, literal rules, and boundary-safe regex rules without cross-boundary corruption."""
    n = len(segment)
    if n == 0:
        return segment

    # Candidate tuples: (start, end, is_guard, replacement_text)
    candidates: list[tuple[int, int, bool, str]] = []
    first_idx = lexicon.first_char_terms
    lit_entries = lexicon.literal_entries

    # 1. Fast first-char indexed scan for literal emits and negative-control guards.
    for pos, ch in enumerate(segment):
        bucket = first_idx.get(ch)
        if bucket is None:
            continue
        for term, is_guard in bucket:
            if segment.startswith(term, pos):
                end = pos + len(term)
                if is_guard:
                    candidates.append((pos, end, True, term))
                else:
                    entry = lit_entries[term]
                    candidates.append((pos, end, False, _render_core_with_targets(term, entry)))

    # 2. Fast trigger-char indexed regex scan (only runs rules whose core anchor appears in segment).
    seen_chars = set(segment)
    active_regex: list[LexiconEntry] = list(lexicon.fallback_regex_entries)
    for ch in seen_chars:
        bucket_re = lexicon.regex_by_trigger_char.get(ch)
        if bucket_re is not None:
            active_regex.extend(bucket_re)

    for entry in active_regex:
        if entry.trigger_substring and entry.trigger_substring not in segment:
            continue
        if entry.compiled_regex is None:
            continue
        for m in entry.compiled_regex.finditer(segment):
            cs, ce = m.start("core"), m.end("core")
            if cs < ce:
                core_text = segment[cs:ce]
                candidates.append((cs, ce, False, _render_core_with_targets(core_text, entry)))

    if not candidates:
        return segment

    # Longest span wins; on equal span length, guards beat emits; earlier start breaks ties.
    candidates.sort(key=lambda item: (-(item[1] - item[0]), 0 if item[2] else 1, item[0]))

    accepted: list[tuple[int, int, str]] = []
    claimed = bytearray(n)
    for start, end, is_guard, rep in candidates:
        if any(claimed[start:end]):
            continue
        claimed[start:end] = b"\x01" * (end - start)
        if not is_guard:
            accepted.append((start, end, rep))

    return _apply_span_edits(segment, accepted)


def apply_hk_lexicon(
    text: str,
    *,
    lexicon: HKLexicon | None = None,
    lexicon_path: str | Path | None = None,
) -> str:
    """Stage 3: Apply optional HK pronunciation and kin-reduplication tags.

    Existing <|phon_start|>...<|phon_end|> spans are left completely untouched.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    if not text:
        return text

    active_lexicon = lexicon if lexicon is not None else load_hk_lexicon(lexicon_path)
    out: list[str] = []
    cursor = 0
    for m in _PHON_SPAN_RE.finditer(text):
        if m.start() > cursor:
            out.append(_apply_lexicon_to_plain_segment(text[cursor : m.start()], active_lexicon))
        out.append(m.group(0))
        cursor = m.end()
    if cursor < len(text):
        out.append(_apply_lexicon_to_plain_segment(text[cursor:], active_lexicon))
    return "".join(out)


def preprocess_hk_text(
    text: str,
    *,
    normalize_numbers: bool = True,
    normalize_punctuation: bool = True,
    ensure_terminal_punct: bool = True,
    apply_lexicon: bool = False,
    lexicon: HKLexicon | None = None,
    lexicon_path: str | Path | None = None,
) -> str:
    """Run HK Cantonese text preprocessing stages in deterministic order."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    out = text
    if normalize_numbers:
        out = normalize_hk_numbers(out)
    if normalize_punctuation:
        out = normalize_hk_punctuation(out, ensure_terminal_punct=ensure_terminal_punct)
    if apply_lexicon:
        out = apply_hk_lexicon(out, lexicon=lexicon, lexicon_path=lexicon_path)
    return out


def _visible_length(masked: str, placeholders: list[str]) -> int:
    def _rep(m: re.Match[str]) -> str:
        span = placeholders[int(m.group(1))]
        return "字" * max(1, len(re.findall(r"<\|t[1-6]\|>", span)))

    return len(re.sub(r"\ue000(\d+)\ue001", _rep, masked))


def split_long_or_multi_sentence(
    text: str,
    *,
    max_chars: int = 55,
    split_multi_sentence: bool = True,
) -> list[str]:
    """Split multi-sentence or overlong paragraphs into safe synthesis chunks.

    When `split_multi_sentence=True`, paragraphs with multiple sentence-ending marks
    (。！？!?) are split into individual sentences to avoid swallowed trailing clauses
    in long-form audiobook synthesis. Inline <|phon_start|>...<|phon_end|> spans remain atomic.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    cleaned = text.strip()
    if not cleaned:
        return []

    placeholders: list[str] = []

    def _mask(m: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"\ue000{idx}\ue001"

    def _unmask(s: str) -> str:
        return re.sub(r"\ue000(\d+)\ue001", lambda m: placeholders[int(m.group(1))], s)

    def _has_spoken_content(s: str) -> bool:
        return bool(re.search(r"[\w\ue000]", s))

    def _split_overlong(segment: str) -> list[str]:
        if _visible_length(segment, placeholders) <= max_chars:
            return [segment]
        parts = _CLAUSE_SPLIT_RE.split(segment)
        clauses: list[str] = []
        idx = 0
        while idx < len(parts):
            body = parts[idx]
            punct = parts[idx + 1] if idx + 1 < len(parts) else ""
            combined = (body + punct).strip()
            if combined and _has_spoken_content(combined):
                clauses.append(combined)
            idx += 2
        if len(clauses) <= 1:
            clauses = [segment]

        chunks: list[str] = []
        buf = ""
        for clause in clauses:
            if _visible_length(clause, placeholders) > max_chars:
                if buf:
                    chunks.append(buf)
                    buf = ""
                cur = ""
                for um in _UNIT_SPLIT_RE.finditer(clause):
                    unit = um.group(0)
                    if cur and _visible_length(cur + unit, placeholders) > max_chars:
                        chunks.append(cur.strip())
                        cur = unit
                    else:
                        cur += unit
                if cur.strip():
                    chunks.append(cur.strip())
            elif buf and _visible_length(buf + clause, placeholders) > max_chars:
                chunks.append(buf)
                buf = clause
            else:
                buf += clause
        if buf:
            chunks.append(buf)
        return chunks

    masked = _PHON_SPAN_RE.sub(_mask, cleaned)
    raw_chunks: list[str] = []
    for line in masked.splitlines():
        line_s = line.strip()
        if not line_s or not _has_spoken_content(line_s):
            continue
        if split_multi_sentence:
            parts = _SENTENCE_SPLIT_RE.split(line_s)
            sentences: list[str] = []
            idx = 0
            while idx < len(parts):
                body = parts[idx]
                punct = parts[idx + 1] if idx + 1 < len(parts) else ""
                sent = (body + punct).strip()
                if sent and _has_spoken_content(sent):
                    sentences.append(sent)
                idx += 2
            for sent in sentences:
                raw_chunks.extend(_split_overlong(sent))
        else:
            raw_chunks.extend(_split_overlong(line_s))

    return [_unmask(c) for c in raw_chunks if _has_spoken_content(c)]

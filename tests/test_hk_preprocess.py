"""Pure-CPU contract tests for HK Cantonese text preprocessing and optional pronunciation lexicon."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples import hk_preprocess as hkp  # noqa: E402
from examples import synthesize as synth  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Stage 1: HK Text Normalization (Numbers, Currency, Time, Percentages, Dates)
# ---------------------------------------------------------------------------


def test_stage1_currency_time_percentages_and_cardinals() -> None:
    cases = (
        ("呢件衫賣368蚊，好抵。", "呢件衫賣三百六十八蚊，好抵。"),
        ("盛惠$368。", "盛惠三百六十八蚊。"),
        ("今日午餐HK$12.50。", "今日午餐十二蚊五毫。"),
        ("呢張單收$12.05。", "呢張單收十二蚊零五仙。"),
        ("租金2000蚊。", "租金兩千蚊。"),
        ("預算$100萬。", "預算一百萬蚊。"),
        ("我10點15分到。", "我十點十五分到。"),
        ("朝早10:15開會。", "朝早十點十五分開會。"),
        ("下午2點30分出發。", "下午兩點三十分出發。"),
        ("凌晨10點05分到達。", "凌晨十點零五分到達。"),
        ("約咗2點半見面。", "約咗兩點半見面。"),
        ("時間係10:15:30。", "時間係十點十五分三十秒。"),
        ("加價15.5%。", "加價百分之十五點五。"),
        ("成功率100%。", "成功率百分之一百。"),
        ("跌幅-3.2%。", "跌幅百分之負三點二。"),
        ("買2個蘋果同第2本書。", "買兩個蘋果同第二本書。"),
        ("2026年2月2號出發。", "二零二六年二月二號出發。"),
        ("日期係2026-01-02。", "日期係二零二六年一月二日。"),
        ("總共有105個人。", "總共有一百零五個人。"),
    )
    for raw, expected in cases:
        got = hkp.normalize_hk_numbers(raw)
        _check(got == expected, f"normalize_hk_numbers({raw!r}) -> {got!r}, expected {expected!r}")


def test_stage1_preserves_decimals_brands_flags_and_phon_tags() -> None:
    tag = hkp.format_phon_tag("saa1 de1")
    cases = (
        "圓周率係3.14左右。",
        "量度結果係0.5同-3.14。",
        "屋企用Wi-Fi同USB-C充電。",
        "新機係iPhone 16 Pro同800V 320kW充電站。",
        "模型版本係GPT-4o同v3.1。",
        "請用 --preprocess 同 --hk-lexicon 選項。",
        "聯絡 test@example.com 或睇 https://example.com/v2.5。",
        f"去食碗{tag}牛肉麵啦！",
    )
    for raw in cases:
        got = hkp.normalize_hk_numbers(raw)
        _check(got == raw, f"expected protected span unchanged for {raw!r}, got {got!r}")


# ---------------------------------------------------------------------------
# Stage 2: Punctuation & Boundary Hygiene (GitHub Issues #4 & #5)
# ---------------------------------------------------------------------------


def test_stage2_issue4_double_dashes_and_quotes() -> None:
    cases = (
        (
            "呢個計劃——講真大家都準備咗好耐——終於可以正式啟動。",
            "呢個計劃，講真大家都準備咗好耐，終於可以正式啟動。",
        ),
        ("呢個計劃---講真好唔錯---大家都鍾意。", "呢個計劃，講真好唔錯，大家都鍾意。"),
        ("呢個計劃--講真好唔錯--大家都鍾意。", "呢個計劃，講真好唔錯，大家都鍾意。"),
        ("「——喂，你去邊？」", "「喂，你去邊？」"),
        ("「我其實想講——」", "「我其實想講。」"),
        ("「你真係走？——」", "「你真係走？」"),
        ("我係講真嘅——", "我係講真嘅。"),
        ("溫度大約5度——10度。", "溫度大約5度——10度。"),
        ("Wi-Fi 同 USB-C 唔會俾改爛。", "Wi-Fi 同 USB-C 唔會俾改爛。"),
    )
    for raw, expected in cases:
        got = hkp.normalize_hk_punctuation(raw)
        _check(got == expected, f"dash hygiene({raw!r}) -> {got!r}, expected {expected!r}")


def test_stage2_issue4_middle_dots_initials_and_decimal_preservation() -> None:
    cases = (
        ("約翰・史密斯同瑪麗．安量到3.14。", "約翰史密斯同瑪麗安量到3.14。"),
        ("約翰‧史密斯住喺香港。", "約翰史密斯住喺香港。"),
        ("圓周率係3.14左右。", "圓周率係3.14左右。"),
        ("C．S．陳先生今日嚟開會。", "C S 陳先生今日嚟開會。"),
        ("我認識C．S．陳先生。", "我認識 C S 陳先生。"),
        ("J.K.羅琳寫咗好多書。", "J K 羅琳寫咗好多書。"),
        ("三．一四係圓周率近似值。", "三．一四係圓周率近似值。"),
        ("一．項目清單。", "一．項目清單。"),
        ("新版 v.NEXT 同 node.js 正常。", "新版 v.NEXT 同 node.js 正常。"),
    )
    for raw, expected in cases:
        got = hkp.normalize_hk_punctuation(raw)
        _check(got == expected, f"middle dot hygiene({raw!r}) -> {got!r}, expected {expected!r}")


def test_stage2_issue4_ellipsis_compound_punct_and_cjk_latin_spacing() -> None:
    cases = (
        ("算啦……", "算啦。"),
        ("算啦...", "算啦。"),
        ("算啦……今日先講到呢度。", "算啦，今日先講到呢度。"),
        ("算啦...今日先講到呢度。", "算啦，今日先講到呢度。"),
        ("範圍由1...10為止。", "範圍由1...10為止。"),
        ("你做咩呀？！", "你做咩呀？"),
        ("唔係掛！？", "唔係掛？"),
        ("喺BBC睇到", "喺 BBC 睇到。"),
        ("喺BBC睇完介紹VR眼鏡嘅節目。", "喺 BBC 睇完介紹 VR 眼鏡嘅節目。"),
        ("喺 BBC 睇完介紹 VR 眼鏡嘅節目。", "喺 BBC 睇完介紹 VR 眼鏡嘅節目。"),
        ("用Wi-Fi同USB-C連接。", "用 Wi-Fi 同 USB-C 連接。"),
    )
    for raw, expected in cases:
        got = hkp.normalize_hk_punctuation(raw)
        _check(got == expected, f"punct/spacing({raw!r}) -> {got!r}, expected {expected!r}")


def test_stage2_issue5_short_title_and_multi_sentence_splitter() -> None:
    _check(hkp.normalize_hk_punctuation("第一章 剪報") == "第一章 剪報。", "short title missing terminal period")
    _check(hkp.normalize_hk_punctuation("好呀") == "好呀。", "short phrase missing terminal period")
    _check(hkp.normalize_hk_punctuation("好呀！") == "好呀！", "existing terminal punct was altered")
    _check(
        hkp.normalize_hk_punctuation("第一章 剪報\n第二章 歸途") == "第一章 剪報。\n第二章 歸途。",
        "multiline titles missing terminal periods",
    )

    para = "今日朝早落大雨，路面好塞車。去到公司已經遲咗十分鐘。好彩老細仲未返到。"
    chunks = hkp.split_long_or_multi_sentence(para, max_chars=55, split_multi_sentence=True)
    _check(
        chunks == ["今日朝早落大雨，路面好塞車。", "去到公司已經遲咗十分鐘。", "好彩老細仲未返到。"],
        f"unexpected multi-sentence split: {chunks}",
    )

    # Atomic inline phoneme tags must never be split across chunks.
    tag = hkp.format_phon_tag("lo4 cap1")
    long_line = f"呢段講解{tag}非常詳細，" + "大家一定要認真聽清楚每個細節，" * 4 + "先至唔會搞錯。"
    split_long = hkp.split_long_or_multi_sentence(long_line, max_chars=35, split_multi_sentence=True)
    _check(len(split_long) >= 3, f"expected >= 3 chunks for long sentence, got {split_long}")
    _check(any(tag in c for c in split_long), "inline phon tag was corrupted or split")
    _check("".join(split_long) == long_line, "split roundtrip mismatch")


# ---------------------------------------------------------------------------
# Stage 3: HK Pronunciation & Kin-Reduplication Lexicon (Issues #2..#11)
# ---------------------------------------------------------------------------


def test_stage3_issue3_all_10_kin_reduplication_pairs() -> None:
    expected_pairs = (
        ("哥哥", "go4 go1"),
        ("姐姐", "ze4 ze1"),
        ("姊姊", "ze4 ze1"),
        ("妹妹", "mui4 mui2"),
        ("弟弟", "dai4 dai2"),
        ("叔叔", "suk4 suk1"),
        ("姨姨", "ji4 ji1"),
        ("嫲嫲", "maa4 maa2"),
        ("姑姑", "gu4 gu1"),
        ("舅舅", "kau5 kau2"),
    )
    for term, jyutping in expected_pairs:
        got = hkp.apply_hk_lexicon(f"我約咗{term}食飯。")
        want = f"我約咗{hkp.format_phon_tag(jyutping)}食飯。"
        _check(got == want, f"kin pair {term!r}: got {got!r}, expected {want!r}")


def test_stage3_issue3_and_zero_hurt_negative_control_guards() -> None:
    kin_guards = (
        "大哥今日返嚟。",
        "大姐買咗生果。",
        "大姊好錫我哋。",
        "阿姨煮飯好好食。",
        "舅父住喺九龍。",
        "表弟讀緊中學。",
        "表哥去咗旅行。",
        "表姐啱啱放工。",
        "表妹好鍾意畫畫。",
        "姑娘幫佢量血壓。",
        "叔父嚟拜年。",
        "細妹喺屋企溫書。",
        "細佬去咗打波。",
        "大嫂整咗糖水。",
    )
    boundary_guards = (
        "我去銀行拎錢。",
        "銀行街好多人行。",
        "佢去銀行開戶口。",
        "呢套想法近年大行其道。",
        "警方展開大行動。",
        "前面有個大行人天橋。",
        "木星係太陽系大行星。",
        "佢講嘢嘅說話好有道理。",
        "呢句話語令人深思。",
        "你可以為我做一件事嗎？",
        "所以為咗穩定性我哋要測試。",
        "我每日聽有聲書。",
        "佢講故仔講得有聲有色。",
        "我早上會落樓買早餐。",
        "佢晚上會做運動。",
        "今年嘅名額已經滿咗。",
        "佢形容得繪聲繪色。",
        "條步行路線好靚。",
        "小朋友遲早會長大。",
        "我哋要相機行事。",
        "佢哋一行人去咗郊遊。",
    )
    for sentence in (*kin_guards, *boundary_guards):
        got = hkp.apply_hk_lexicon(sentence)
        _check(got == sentence, f"negative-control guard misfired on {sentence!r} -> {got!r}")

    # Guard must still hold when another lexicon word appears in the same sentence.
    mixed = hkp.apply_hk_lexicon("呢套理論近年大行其道。")
    _check("大行其道" in mixed, f"大行其道 guard broken alongside 理論: {mixed!r}")
    _check(hkp.format_phon_tag("leon6") in mixed, f"理論 not tagged alongside guard: {mixed!r}")

    # 把聲 (colloquial seng1) must not trigger on 把聲音 (which uses literary 聲音 sing1).
    voice_vol = hkp.apply_hk_lexicon("唔好把聲音開到咁大。")
    _check("seng<|t1|>" not in voice_vol, f"把聲 (seng1) misfired on 把聲音: {voice_vol!r}")
    _check(hkp.format_phon_tag("sing1") in voice_vol, f"聲音 (sing1) expected on 把聲音: {voice_vol!r}")


def test_stage3_issues_2_6_7_8_11_and_audited_hk_rules() -> None:
    issue_sentences = (
        # Issue #2
        ("件事好蹊蹺，唔好誤解。", "kai1 kiu2"),
        ("下樓前記得鳴謝大家。", "mang4 ze6"),
        # Issue #6
        ("佢出示咗證件證明自己嘅身分。", "san1 fan6"),
        ("呢單嘢同佢嘅身份冇關係。", "san1 fan6"),
        ("呢套講法嘅邏輯相當清楚。", "lo4 cap1"),
        ("佢係報館嘅編輯，負責改稿。", "pin1 cap1"),
        ("套片嘅剪輯手法好流暢。", "zin2 cap1"),
        ("佢新出嘅專輯賣得非常好。", "zyun1 cap1"),
        ("電視台今晚會播出一個特輯。", "dak6 cap1"),
        ("呢張合輯收錄咗十首歌。", "hap6 cap1"),
        ("警方正通緝一名逃逸嫌疑人。", "tung1 cap1"),
        ("警方緝拿咗多名犯案人士。", "cap1 naa4"),
        ("緝毒行動成功檢獲毒品。", "cap1 duk6"),
        # Issue #7
        ("佢係我嘅摯愛同摯友。", "zi3 oi3"),
        ("多謝嚮導帶我哋行完呢個計畫。", "gai3 waak6"),
        ("呢個賬戶嘅角度好銳利。", "zoeng3 wu6"),
        ("呢份係寫咗一行字嘅筆記。", "jat1 hong4"),
        # Issue #8
        ("大哥哥依家好溫柔，算啦。", "daai6 go4 go1"),
        ("佢眼睜睜睇住件嶄新嘅衫跌落水。", "zang1 zang1"),
        # Issue #11
        ("呢件事好似昨晚場雨似的，突然又嚟。", "ci5"),
        ("接聽電話嗰句哈囉，通常都拖得比較長。", "haa1 lo1"),
        # Audited HK pronunciation rules (including partial targets and regex rules)
        ("我哋講廣東話，佢把聲好好聽。", "waa2"),
        ("今日放工去行街，唔好以為間大行唔收。", "haang4 gaai1"),
    )
    for sentence, expected_jp in issue_sentences:
        got = hkp.apply_hk_lexicon(sentence)
        want_tag = hkp.format_phon_tag(expected_jp)
        _check(want_tag in got, f"expected {want_tag!r} in output for {sentence!r}, got {got!r}")

    # Verify partial target tagging preserves untargeted prefix characters verbatim.
    cantonese_out = hkp.apply_hk_lexicon("我講廣東話。")
    _check(
        cantonese_out == f"我講廣東{hkp.format_phon_tag('waa2')}。",
        f"unexpected partial target output: {cantonese_out!r}",
    )


def test_stage3_preserves_existing_inline_phon_tags() -> None:
    custom_tag = hkp.format_phon_tag("go1 go1")
    raw = f"手動標註{custom_tag}唔應該被改動，但係姐姐會被標註。"
    got = hkp.apply_hk_lexicon(raw)
    _check(custom_tag in got, f"existing inline tag was modified: {got!r}")
    _check(hkp.format_phon_tag("ze4 ze1") in got, f"untagged kin pair was not tagged: {got!r}")
    _check(got.count("<|phon_start|>") == 2, f"unexpected tag count: {got!r}")


def test_full_pipeline_idempotency_and_custom_lexicon(tmp_path: Path) -> None:
    samples = (
        "第一章 剪報",
        "哥哥同大哥10點15分喺BBC睇到件衫賣368蚊，仲討論邏輯同3.14……",
        "約翰・史密斯同C．S．陳先生——講真佢哋去銀行辦事——話呢套專輯好正？！",
        "大行其道嘅講法同說話完全兩回事，屋企用Wi-Fi同USB-C充電。",
        "呢件事好似昨晚場雨似的，接電話講聲哈囉就搞掂。",
    )
    for raw in samples:
        once = hkp.preprocess_hk_text(raw, apply_lexicon=True)
        twice = hkp.preprocess_hk_text(once, apply_lexicon=True)
        _check(once == twice, f"pipeline not idempotent:\n  once ={once!r}\n  twice={twice!r}")

    # Verify custom JSON lexicon (flat overrides + explicit guard).
    custom_file = tmp_path / "custom_lex.json"
    custom_file.write_text(
        json.dumps(
            {
                "guards": ["大茶餐廳"],
                "overrides": {"沙嗲": "saa1 de1", "茶餐廳": "caa4 caan1 teng1"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    got_custom = hkp.apply_hk_lexicon("去大茶餐廳食沙嗲牛肉麵。", lexicon_path=custom_file)
    _check("大茶餐廳" in got_custom, f"custom guard failed: {got_custom!r}")
    _check(hkp.format_phon_tag("saa1 de1") in got_custom, f"custom override failed: {got_custom!r}")


# ---------------------------------------------------------------------------
# CLI Integration & Backward Compatibility in examples/synthesize.py
# ---------------------------------------------------------------------------


def test_synthesize_cli_backward_compat_and_opt_in_flags(tmp_path: Path, capsys) -> None:
    # Default mode leaves raw text completely untouched.
    raw = "哥哥10點15分賣368蚊——喺BBC睇到"
    _check(synth.prepare_input_text(raw) == raw, "default prepare_input_text must be a no-op")
    _check(
        synth.prepare_chunks("第一句。第二句。", max_chars=55) == [("第一句。第二句。", "。")],
        "default prepare_chunks changed backward-compatible chunking",
    )

    # Opt-in --preprocess applies Stage 1+2 and multi-sentence splitting.
    prep_only = synth.prepare_input_text(raw, preprocess=True)
    _check("三百六十八蚊" in prep_only and "十點十五分" in prep_only, f"Stage 1 missing: {prep_only!r}")
    _check("喺 BBC 睇到。" in prep_only and "，" in prep_only, f"Stage 2 missing: {prep_only!r}")
    _check("<|phon_start|>" not in prep_only, f"--preprocess alone should not add phon tags: {prep_only!r}")

    prep_chunks = synth.prepare_chunks("今日好開心。聽日去行山。", max_chars=55, preprocess=True)
    _check(
        prep_chunks == [("今日好開心。", "。"), ("聽日去行山。", "。")],
        f"--preprocess multi-sentence split failed: {prep_chunks!r}",
    )

    # Opt-in --preprocess + --hk-lexicon applies all 3 stages.
    both = synth.prepare_input_text(raw, preprocess=True, hk_lexicon=True)
    _check(hkp.format_phon_tag("go4 go1") in both, f"Stage 3 kin tag missing: {both!r}")
    _check("三百六十八蚊" in both and "喺 BBC 睇到。" in both, f"Stage 1+2 missing with lexicon: {both!r}")

    # CLI argument parser exposes all opt-in flags cleanly and validates before model load.
    parser = synth.build_arg_parser()
    parsed = parser.parse_args(["--ref-audio", "ref.wav", "--x-vector-only", "--text", "你好", "--preprocess", "--hk-lexicon"])
    _check(parsed.preprocess is True and parsed.hk_lexicon is True, "CLI flags did not parse")

    ref = tmp_path / "ref.wav"
    ref.touch()
    missing_lex = tmp_path / "missing_lexicon.json"
    bad_lex = tmp_path / "bad_lexicon.json"
    bad_lex.write_text("{not valid json", encoding="utf-8")

    for cli_opts, expected_err in (
        (["--text", "你好", "--lexicon-path", str(missing_lex)], "--lexicon-path"),
        (["--text", "你好", "--lexicon-path", str(bad_lex)], "lexicon"),
        (["--text", "你好", "--lexicon-path", str(bad_lex), "--out", str(bad_lex)], "--out"),
    ):
        with pytest.raises(SystemExit) as err:
            synth.main(["--ref-audio", str(ref), "--x-vector-only", *cli_opts])
        _check(err.value.code == 2, f"expected exit code 2, got {err.value.code}")
        stderr = capsys.readouterr().err
        _check(expected_err in stderr, f"expected {expected_err!r} in stderr, got {stderr!r}")

    # Running examples/synthesize.py directly as a script must succeed on --help.
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "synthesize.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    _check(proc.returncode == 0, f"direct script --help failed: {proc.stderr}")
    _check("--preprocess" in proc.stdout and "--hk-lexicon" in proc.stdout and "--lexicon-path" in proc.stdout, proc.stdout)


# ---------------------------------------------------------------------------
# Lexicon Asset Integrity & Repository Hygiene
# ---------------------------------------------------------------------------


def test_official_lexicon_asset_schema_and_hygiene() -> None:
    path = hkp.DEFAULT_LEXICON_PATH
    _check(path.is_file(), f"missing official lexicon asset: {path}")
    raw_text = path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)

    _check(payload.get("license") == "Apache-2.0", f"unexpected license: {payload.get('license')!r}")
    entries = payload.get("entries", [])
    guards = payload.get("guards", [])
    counts = payload.get("counts", {})
    _check(len(entries) == counts.get("entries"), "entries count mismatch")
    _check(len(guards) == counts.get("guards"), "guards count mismatch")
    _check(counts.get("kin_reduplication") == 10, f"expected 10 kin pairs, got {counts.get('kin_reduplication')}")
    _check(len(entries) >= 390, f"unexpectedly small lexicon: {len(entries)}")

    lex = hkp.load_hk_lexicon(path)
    _check(len(lex.guard_terms) == len(guards), "duplicate guard terms found")

    # Every guard must remain untouched standalone, and every rule term must be idempotent.
    for guard in lex.guard_terms:
        _check(hkp.apply_hk_lexicon(guard, lexicon=lex) == guard, f"guard modified standalone: {guard!r}")
    for term in (*lex.literal_entries.keys(), *(r.term for r in lex.regex_entries)):
        once = hkp.apply_hk_lexicon(term, lexicon=lex)
        twice = hkp.apply_hk_lexicon(once, lexicon=lex)
        _check(once == twice, f"non-idempotent rule term {term!r}: {once!r} -> {twice!r}")

    # Verify zero typographic dashes in lexicon asset.
    for pat in ("\u2014", "\u2013", "\u2015"):
        _check(pat not in raw_text, f"forbidden dash {pat!r} found in lexicon asset")

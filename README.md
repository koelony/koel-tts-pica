<a href="https://koelony.com">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/koelony-lockup-inverse.svg">
    <img src="assets/koelony-lockup.svg" alt="Koelony" height="56">
  </picture>
</a>

# Koelony Pica (Hong Kong Cantonese TTS)

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue)](https://huggingface.co/koelony)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Buy Me a Lemon Tea](https://img.shields.io/badge/%F0%9F%8D%8B%20Buy%20Me%20a%20Lemon%20Tea-ffdd00)](https://buymeacoffee.com/joe2643)

**Pica** is a Hong Kong colloquial Cantonese text-to-speech model family fine-tuned from
[`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base). It speaks natural Hong Kong
Cantonese with English code-switching, colloquial words (`係`, `喺`, `嘅`, `咗`) and sentence-final particles (`㗎`, `咩`,
`喎`, `啦`), and 24 kHz zero-shot voice cloning from a short reference clip.

- **Pica Preview (`Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview`)**: our initial free public preview release (1.7B, 24 kHz). Built
  for colloquial Hong Kong Cantonese, Cantonese-English code-switching, and zero-shot voice cloning.
- **Zero-shot voice cloning (ICL & x-vector)**: clone any speaker from a 5 to 15 second reference clip (in-context
  learning with `ref_audio` + `ref_text` for highest similarity, or `x_vector_only_mode=True` with audio only).
- **Optional inline Jyutping override**: supports `<|phon_start|>...<|t1|>..<|t6|><|phon_end|>` pronunciation tags to
  steer polyphones or rare readings when needed.

Part of [Koelony](https://koelony.com), open-source models for Hong Kong Cantonese. Code:
[github.com/koelony](https://github.com/koelony). Weights:
[huggingface.co/koelony](https://huggingface.co/koelony).

## Available weights

| Hugging Face repo | Format | Size | Runtime / target |
|---|---|---:|---|
| [`koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview`](https://huggingface.co/koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview) | BF16 (`safetensors`, 24 kHz, incl. 12 Hz speech tokenizer) | 4.54 GB (`3.86 GB` + `682 MB`) | `qwen-tts` (CUDA / ROCm) |

SHA-256 checksums for weight integrity verification are included in [`SHA256SUMS.txt`](SHA256SUMS.txt).

## Benchmark

These results are from Koelony’s evaluation. The prompt sets, reference clips and scoring scripts for these tables are
not included in this repository.

All models are evaluated at their native sample rate using a zero-shot reference voice. Speech intelligibility (CER) is
measured with [`koelony/Qwen3-ASR-1.7B-Cantonese-HK`](https://huggingface.co/koelony/Qwen3-ASR-1.7B-Cantonese-HK)
(Cantonese forced, OpenCC `t2s` normalised).

### Hong Kong Cantonese colloquial & code-switching

| Test set | Stock `Qwen3-TTS-1.7B-Base` | `CosyVoice2-Yue` | `VoxCPM2-ZS` (2B) | **Pica Preview (1.7B)** |
|---|---:|---:|---:|---:|
| `tts-test-v1` (35 colloquial / particle / code-switch / number / name prompts, CER ↓) | 3.28% (3-ref mean) | 12.13% | 6.90% | **1.79%** (median **0.00%**) |
| `mce-test-100` (100 Cantonese-English code-switching prompts, CER ↓) | n/a | n/a | 7.22% | **1.75%** |
| Speaker cosine similarity (`tts-test-v1`, ↑) | n/a | 0.9747 | 0.9671 | **0.9909** |
| Natural end-of-speech completion (`tts-test-v1`, ↑) | 100.0% | 100.0% | 100.0% | **100.0%** |

Speaker similarity uses the speaker encoder in `Qwen3-TTS`. Its scores sit close together: unrelated Cantonese speakers
score about 0.86 to 0.94, and clips of the same speaker 0.95 to 0.99.

### Cantonese 6-tone & polyphone stress suite

We ran 314 polyphone prompts, split across two voices, with 4 samples per prompt (1,256 utterances). Scores use 292 of
them: we left out 22 prompts because the judge isn't reliable on their five readings. The judge is our own fine-tune of
`w2v-BERT 2.0`. It agreed with a human listener on 91.8% of 158 blind-tested clips.

| Metric | `VoxCPM2-ZS` (2B) | **Pica Preview (plain)** | **Pica Preview (with inline tags)** |
|---|---:|---:|---:|
| Polyphone 6-tone accuracy (`w2v-BERT`, ↑) | 71.49% | **78.68%** | **96.62%** (plain: 78.94%) † |
| Intelligibility CER on polyphone suite (↓) | 11.60% | **1.85%** | **1.93%** |
| Monosyllabic tone error (`G-w2v`, ↓) | 22.42% | **4.74%** | **4.72%** |

† From a run with 8 samples per prompt. The plain score from the same run is in brackets.

## Quick start (Python `qwen-tts`)

Install the official `qwen-tts` package and audio I/O dependency (Python 3.10+, PyTorch with CUDA or ROCm):

```sh
pip install qwen-tts soundfile
```

`qwen-tts` pins an exact `transformers` version, so use a new virtual environment. It may warn that SoX or `flash-attn` is
missing. This model runs without either one.

### 1. Voice cloning with reference audio + transcript (ICL mode, recommended)

Provide a clean 5 to 15 second reference clip (`ref.wav`) and its exact transcript (`ref_text`). Always pass
`language="auto"` and `non_streaming_mode=True`:

```python
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

tts = Qwen3TTSModel.from_pretrained(
    "koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

prompt = tts.create_voice_clone_prompt(
    ref_audio="ref.wav",
    ref_text="今日天氣咁好，不如我哋陣間出去飲杯咖啡。",
    x_vector_only_mode=False,
)

wavs, sr = tts.generate_voice_clone(
    text="呢間茶餐廳個沙爹牛肉麵真係幾好食，不過凍檸茶就甜咗少少。",
    language="auto",
    voice_clone_prompt=prompt,
    non_streaming_mode=True,
    temperature=0.9,
    top_k=50,
    top_p=1.0,
    repetition_penalty=1.05,
    subtalker_dosample=True,
    subtalker_temperature=0.38,
    subtalker_top_p=0.8,
    subtalker_top_k=15,
)

sf.write("out.wav", wavs[0], sr)  # 24 kHz WAV
```

### 2. Voice cloning with reference audio only (`x_vector_only_mode=True`)

If you do not have a transcript for the reference clip (or are cloning a non-Cantonese speaker into Cantonese), set
`x_vector_only_mode=True`:

```python
prompt = tts.create_voice_clone_prompt(
    ref_audio="ref.wav",
    ref_text=None,
    x_vector_only_mode=True,
)
```

### 3. Optional inline Jyutping pronunciation tags

For ambiguous polyphones or local terms, wrap Jyutping syllables and tone tags (`<|t1|>` to `<|t6|>`) inside
`<|phon_start|>...<|phon_end|>`:

```python
text = "不如我哋去食碗<|phon_start|>saa<|t1|> de<|t1|><|phon_end|>牛肉麵啦！"
wavs, sr = tts.generate_voice_clone(
    text=text,
    language="auto",
    voice_clone_prompt=prompt,
    non_streaming_mode=True,
)
sf.write("out_tagged.wav", wavs[0], sr)
```

## Quick start (CLI script & local download)

Get this repository and install the inference packages in a new virtual environment:

```sh
git clone https://github.com/koelony/koel-tts-pica.git
cd koel-tts-pica
pip install ".[inference]"
```

Download the pinned preview snapshot. The script checks both weight files (4.54 GB in total) against `SHA256SUMS.txt`:

```sh
./scripts/download_from_hf.sh --dest ./models/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview
```

Synthesize from the command line with your own reference clip as `ref.wav` and its exact transcript. Long text is split
at punctuation and line breaks, and the parts are joined with short pauses:

```sh
# ICL mode (reference audio + transcript)
python examples/synthesize.py \
  --model ./models/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview \
  --ref-audio ref.wav \
  --ref-text "今日天氣咁好，不如我哋陣間出去飲杯咖啡。" \
  --text "今日放工去銅鑼灣食飯，順便行下街啦！" \
  --out out.wav

# Audio-only x-vector mode
python examples/synthesize.py \
  --model ./models/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview \
  --ref-audio ref.wav \
  --x-vector-only \
  --text "呢個 Preview 版本支援香港廣東話同中英夾雜。" \
  --out out_xvec.wav
```

### Optional HK text preprocessing & pronunciation lexicon

`examples/synthesize.py` also provides zero-dependency opt-in flags backed by
[`examples/hk_preprocess.py`](examples/hk_preprocess.py) and
[`assets/hk_pronunciation_lexicon.json`](assets/hk_pronunciation_lexicon.json). Default behavior without these flags is
unchanged.

- `--preprocess`: normalizes Hong Kong spoken numbers, HKD currency (`368蚊`, `$368`), clock times (`10點15分`), and
  percentages while preserving decimals (`3.14`) and hyphenated Latin terms (`Wi-Fi`, `USB-C`); cleans prose double
  dashes, foreign-name middle dots, ellipses, compound `？！`/`！？`, CJK-Latin spacing, short punctuationless titles,
  and multi-sentence boundaries.
- `--hk-lexicon`: applies optional Hong Kong Cantonese pronunciation overrides and kin-reduplication sandhi tags
  (with negative-control boundary guards) using native `<|phon_start|>...<|phon_end|>` spans without altering existing
  inline tags.
- `--lexicon-path <custom.json>`: loads a custom JSON lexicon file (enables Stage 3 tagging automatically).

```sh
python examples/synthesize.py \
  --model ./models/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview \
  --ref-audio ref.wav \
  --ref-text "今日天氣咁好，不如我哋陣間出去飲杯咖啡。" \
  --preprocess \
  --hk-lexicon \
  --text "哥哥10點15分喺BBC睇到件衫賣368蚊，仲討論邏輯同3.14。" \
  --out out_preprocessed.wav
```

## Versions

| Version | Date | Hugging Face repo | Format | Notes |
|---|---|---|---|---|
| **Preview (`Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview`)** | 2026-12 | [`koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview`](https://huggingface.co/koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview) | BF16 (`safetensors`, 24 kHz) | Initial public preview release for Hong Kong Cantonese TTS |

## Limitations

- Evaluated specifically on Hong Kong Cantonese and Cantonese-English code-switching. Mandarin-only, English-only, or
  other languages may perform worse than the stock base model.
- Best stability is on single sentences or short segments (up to ~55 CJK characters per chunk). For multi-sentence
  paragraphs, split on punctuation first (`examples/synthesize.py` handles this automatically via `--max-chars 55`).
- Rare polyphones and uncommon literary readings may still occasionally take the more common colloquial reading unless
  guided with inline `<|phon_start|>...<|phon_end|>` Jyutping tags.
- As a preview release, long-form prosody control and hard polyphone accuracy are actively being improved for upcoming
  Pica releases.

## Responsible use

This model can imitate a real person's voice from a few seconds of audio.

- Only clone a voice when the speaker has agreed to it, and only for the use they agreed to.
- Tell listeners that the speech is synthetic.
- Don't use it for impersonation, fraud, harassment or misleading content.

To report misuse or a security problem, email [koelony@gmail.com](mailto:koelony@gmail.com).

## Development

The tests need no GPU or model weights:

```sh
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## Support

If these Cantonese models save you time or GPU budget, consider buying me a lemon tea (請飲杯檸檬茶) to help fund
future open-source Cantonese speech training runs: **[buymeacoffee.com/joe2643](https://buymeacoffee.com/joe2643)** 🍋

## Credits

- Fine-tuning, evaluation, and model export: [@joe2643](https://github.com/joe2643)
- Fine-tuning strategy and product direction: [@sennett-lau](https://github.com/sennett-lau)

Base model: [`Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) by the Qwen team
(Apache-2.0), described in the [Qwen3-TTS Technical Report](https://arxiv.org/abs/2601.15621). Pica is a modified
version: the main weights (`model.safetensors`) are fine-tuned, and `speech_tokenizer/model.safetensors` is the base
model's file, unchanged. The preview also modifies `config.json` and `tokenizer_config.json`.
Compare the [preview files](https://huggingface.co/koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview/tree/61a8c42b11799eb03f00df75d9488b2c6e899258)
with the [upstream files](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3).

## License

Apache-2.0, same as the base model.

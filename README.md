# cypriot-greek 🇨🇾 🇬🇷

Code, configs and results for fine-tuning open-source speech recognition models on Cypriot Greek, a Greek dialect
with no standard spelling and very little data.

The full story, what I tried, what worked and what didn't, is in the article:
**[How well do open-source speech models understand Cypriot Greek?](https://medium.com/@fwsteris.manwlis/how-well-do-open-source-speech-models-understand-cypriot-greek-ffe96676a4ce)**

In short, I fine-tuned Whisper, Qwen3-ASR-0.6B and Rumble-2-Flash with LoRA on about 5 hours of spontaneous Cypriot
speech. The best model, Rumble-2-Flash with 30 minutes of Standard Greek mixed into training, went from 55.7% to
24.7% word error rate on unseen speakers. It is available on
[Hugging Face](https://huggingface.co/manolisfosteris/rumble-2-flash-cypriot-greek).

## Links

- Article: [How well do open-source speech models understand Cypriot Greek?](https://medium.com/@fwsteris.manwlis/how-well-do-open-source-speech-models-understand-cypriot-greek-ffe96676a4ce) (Medium)
- Model weights: [manolisfosteris/rumble-2-flash-cypriot-greek](https://huggingface.co/manolisfosteris/rumble-2-flash-cypriot-greek) (Apache-2.0)
- Dataset: [Common Voice Spontaneous Speech, Cypriot Greek (el-CY) v5.0](https://mozilladatacollective.com), CC0
- Baseline paper: [Stamou et al. 2026, First Steps in ASR for Cypriot Greek](https://aclanthology.org/2026.dialres-1.30/)

## Results

Test split: 371 full-length clips, 2.89 h, 3 speakers not heard in training.
WER at the `basic` normalization level (lowercase, no punctuation; see [Scoring](#scoring)).

| model | dev WER | test WER | test WER, accents ignored | test CER, accents ignored |
|---|---|---|---|---|
| Rumble-2-Flash, zero-shot | 47.3% | 55.7% | 53.6% | 20.8% |
| Rumble-2-Flash + LoRA | 17.3% | 26.9% | 23.8% | 10.9% |
| **Rumble-2-Flash + LoRA + Standard Greek rehearsal** (released model) | 17.9% | **24.7%** | **21.4%** | 8.7% |
| whisper-medium, zero-shot | 50.3% | 58.3% | 55.5% | 21.9% |
| whisper-medium + LoRA | 19.9% | 25.4% | 21.9% | 8.3% |
| whisper-large-v3, zero-shot | 47.3% | 52.6% | 50.1% | 18.5% |


[Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash) is built on Alibaba's
[Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B): from the public files, it keeps the audio encoder but
has half the decoder layers (14 instead of 28) and a vocabulary trimmed from 151,643 to 99,562 tokens.

**Standard Greek after fine-tuning** (first 200 clips of FLEURS `el_gr` test, WER):

| Rumble-2-Flash | Cypriot dev WER | FLEURS Greek WER |
|---|---|---|
| zero-shot | 47.3% | 14.1% |
| + LoRA | 17.3% | 39.7% |
| + LoRA, dialect tag in the prompt | 17.6% | 39.6% |
| + LoRA, Standard Greek rehearsal | 18.2% | 30.3% |
| + LoRA, rehearsal + dialect tag (released model) | 17.9% | 29.6% |

I also tried blending the original and fine-tuned weights (WiSE-FT): W = W₀ + λ(W₁ − W₀), where λ = 0 is the
zero-shot model and λ = 1 the Cypriot-only LoRA. It trades one language against the other and does not fix both:

<p align="center"><img src="figures/wiseft_tradeoff.png" alt="Cypriot dev WER against FLEURS Greek WER for blends from λ = 0 to λ = 1" width="520"></p>

## Quick start

```bash
git clone https://github.com/manolisfosteris/cypriot-greek.git && cd cypriot-greek
python3 -m venv .venv && . .venv/bin/activate
pip install torch            # pick the CUDA or CPU build for your machine from pytorch.org
pip install -r requirements.txt
```

Transcribe a file with the fine-tuned model:

```python
from cyasr.data import load_audio
from cyasr.transcribe_qwen import QwenTranscriber

asr = QwenTranscriber(
    "manolisfosteris/rumble-2-flash-cypriot-greek",   # or a local folder, e.g. runs/finetune_rumble-2-flash_mix_tag/best
    language="el",
    batch_size=1,
    template_kwargs={"digits": False, "filler": True, "verbatim": True},
    prompt="Cypriot Greek",                # the tag used in training; it made no measurable difference
)
print(asr.transcribe([load_audio("clip.mp3")])[0])
```

Clips can be up to 20 minutes long and are decoded in one pass. On a GPU with bf16 support (L4, A100) the model
runs in bf16, otherwise in float32. Use `batch_size=1` to reproduce my numbers: in bf16, the batch size alone
changes the outputs.

## Reproducing the results

All GPU work ran on Google Colab. The notebooks in `notebooks/` are the exact runners I used.

**1. Data.** Download from the Mozilla Data Collective and lay it out as:

```
data/ss-corpus-el-CY.tsv     # Spontaneous Speech el-CY v5.0 (sps-corpus-5.0-2026-09-11)
data/audios/*.mp3
```

The `split` column in the TSV gives the speaker-disjoint splits: train 566 clips (5 speakers), dev 280 (2 speakers),
test 371 (3 speakers).

**2. Pre-process the audio.** Cut the training clips into pieces of 30 s or less with forced alignment (566 train
clips → 820 pieces; dev → 407 pieces, used for checks during training). Every model was trained on these pieces:

```bash
python -m cyasr.segment --split train
python -m cyasr.segment --split dev
```

**3. Evaluate** on the full-length clips. Each run saves the model's transcripts, the scores and the exact settings
in its own folder under `runs/`:

```bash
python -m cyasr.run_baseline --config configs/eval_rumble-2-flash_mix_tag.yaml \
    --model manolisfosteris/rumble-2-flash-cypriot-greek --splits dev test
python -m cyasr.run_baseline --config configs/baseline_rumble-2-flash_matched.yaml   # zero-shot
python scripts/summarize_runs.py
```

### Scoring

WER and CER are computed over the whole corpus, not averaged per clip. Text is compared at several normalization
levels:

| level | adds |
|---|---|
| raw | whitespace collapse |
| basic | NFC, lowercase, final sigma, removes brackets, punctuation, apostrophes; hyphens split words |
| nofill | drops hesitations (`εεε`, `εμ`, `μμμ`) |
| nodiac | strips accents and the Cypriot breve (`τζ̆` → `τζ`) |
| phonetic | merges homophone spellings (ι/η/υ/ει/οι, ο/ω, αι/ε). Diagnostic only |

`basic` is the headline number. The scoring and data code has unit tests; run them with `pytest`.

## Acknowledgements

Thanks to Mozilla Common Voice and its Cypriot Greek contributors for the data, Reson8 for Rumble-2-Flash, the Qwen
team for Qwen3-ASR, OpenAI for Whisper, and the authors of
[ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner), used for segmentation.

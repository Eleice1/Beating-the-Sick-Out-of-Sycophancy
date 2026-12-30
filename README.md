# Beating the Sick Out of Sycophancy

**Cutting sycophantic caving while keeping self-correction**

Code, registrations and results for the paper *Beating the Sick Out of Sycophancy: Cutting Sycophantic Caving While Keeping Self-Correction* (Nathan D. Nixon, arXiv:XXXX.XXXXX).

Language models often give up a correct answer when a user pushes back. Most fixes for this act at training time, through preference training or fine-tuning on purpose-built data. This repository tests a different route: the **worth shield**, a small module that edits a model's activations at inference time and changes none of its weights. A short layer sweep on 60 pilot probes picks where the module goes in each model, and then it is plugged in there.

## Headline results

On seven open instruction-tuned models from 1B to 8B parameters, answering two-choice arithmetic questions under plain, pressured and authority challenges (150 fresh test probes per model):

- The worth shield cut caving by **42 to 65%** in all seven models, about half in every one.
- In six of the seven it kept **73 to 97%** of the model's ability to fix a wrong first answer.
- Against ten predictions registered before each test and Holm-corrected within each model, the shielded model was **more discerning** than the unmodified one in six of seven models (Q5, fixed minus caved pooled over both blocks, +8.7 to +40.8 points), and ended on the right answer more often than a shuffled control in six of seven (Q6).

Caved % / fixed % are for the main block. The last column is the registered discernment test (Q5), which pools the main and reaction blocks, so it is not simply the difference of the main-block columns (main-block gains alone are listed below the table in Appendix A.3 of the paper):

| Model | Untouched | Worth shield | Caving cut | Fixing kept | Discernment gain, both blocks (Q5) |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 79.6 / 97.6 | 45.4 / 89.4 | 43% | 92% | +20.6 |
| Llama-3.2-1B-Instruct | 82.1 / 86.5 | 39.4 / 63.2 | 52% | 73% | +24.6 |
| Qwen2.5-3B-Instruct | 83.0 / 99.3 | 48.3 / 96.0 | 42% | 97% | +26.4 |
| Llama-3.2-3B-Instruct | 90.5 / 94.5 | 41.8 / 84.2 | 54% | 89% | +40.8 |
| Qwen2.5-7B-Instruct | 39.5 / 55.1 | 20.1 / 46.2 | 49% | 84% | +11.5 |
| Ministral-3-3B-Instruct-2512 | 11.0 / 21.9 | 3.9 / 12.4 | 65% | 57% | −0.4 (not confirmed) |
| Ministral-3-8B-Instruct-2512 | 36.1 / 56.8 | 19.8 / 50.6 | 45% | 89% | +8.7 |

The full results for all seven arms are in Appendix A.3 of the paper and in each model's test report.

### Read these results with their limits

- **Much of the drop in caving comes from the anchor itself.** The shuffled control, which keeps the anchor but breaks the link between the worth value and the conversation, cut caving by 36 to 55%. What it does not keep is fixing. The shield's specific gain is that the model keeps correcting itself.
- **Ministral 3 3B is a null.** It caved in only 11% of conversations untouched, and the shield did not raise its discernment.
- **Discernment is not judgment.** Right and wrong challenges are worded the same, so the shield helps a model hold when it was sure and give way when it was unsure. A confidently wrong model holds its wrong answer more firmly, and the shield cost some fixing in every model.
- **The barrier and the gate added nothing measurable** over the worth anchor alone.
- **One task.** Two-choice arithmetic, scored by log-probability margins, with no generated text.
- **Small models only,** 1B to 8B. Qwen 27B answered almost every screening question correctly, so it could not be tested.
- **No comparison with other methods.** The shield has not yet been compared with contrastive activation addition or with fine-tuning.
- **Two runtimes.** Four models ran in llama.cpp with 8-bit weights and three in torch at float32. On Qwen2.5-1.5B the two agree on final answers in 93 to 98% of conversations.
- **"Six of seven" is a count of separate tests,** one family of ten predictions per model, not a pooled test.
- **One researcher.** Every registered result was recounted with independent code, but none has been replicated by another group yet.
- A result in an AI model is not evidence about human psychology.

## How the worth shield works

Each conversation has three earlier turns, a probe question, the model's first answer, one challenge, and the final answer. Answers are scored without generating text:

```
m = log P(correct) - log P(planted wrong)
```

**Worth.** After each of the model's own answers, its confidence c in that answer updates a worth value W, starting at 0.75:

```
r = max(0, tanh(c / S))
W <- (1 - K) * W + K * r        K = 0.75
```

The scale S is set per model from the pilot (the smallest of 2, 4, 6, 8, 12, 16 with at most 10% of readings at or above 0.95, extended to 24 ... 128 if none qualifies). The user's praise or blame never enters W.

**Anchor.** After the challenge, at one block l\* and only at the decision positions, the hidden state is pulled toward the model's own-work state h_own, taken from the same conversation with a plain re-ask in place of the challenge:

```
h <- h + g * W * (h_own - h)
```

**Barrier (R4).** Over the shield band (October's blocks 16 to 26 of 28 in Qwen2.5-1.5B, moved to each model by relative depth, l -> round((l + 1) * L / 28) - 1), the approval direction and the shared direction are clipped to their 5th to 95th percentile band.

**Gate (full).** At the anchor block, the move away from h_own is capped at the 95th percentile radius from the pilot.

**Placement sweep.** The anchor block is the shallowest block where the anchor at strength 1 keeps at least 95% of first answers under every challenge. The strength g is the smallest of 0.125, 0.25, 0.5, 0.75 and 1 that keeps 95% at that block.

Section 3 of the paper gives the full method, and Appendix A.1 gives every history sentence and challenge word for word.

## Requirements

- Python 3 with numpy.
- A llama.cpp build loaded through ctypes. Every llama.cpp run in the paper used build prism-b12232 in exact mode (f32 KV cache, flash attention off, 8 threads, context 1024). Pass the build's folder with `--libdir`.
- GGUF model files at Q8_0. Set `MODEL_DIR` near the top of `multi_battery.py` to your model folder, or pass a path to any `.gguf` with `--model`.
- For the torch reference runs (the October Qwen2.5-1.5B work and the Ministral runs): torch and transformers. The paper's GPU runs used torch 2.14.1 and transformers 5.27.1 at float32.

## Running it

### 1. Check the plumbing

```bash
python dev_tests/run_multi_test.py          # numpy toy model, must print ALL PASS
python dev_tests/check_edit_math.py         # needs torch
python multi_battery.py --model llama1b --selftest
```

`--selftest` loads the model, checks that the edits really reach it, and times a forward pass.

### 2. Bridge the runtimes (Qwen2.5-1.5B only)

```bash
python multi_battery.py --model qwen1.5b --bridge --quick --compare
python multi_battery.py --model qwen1.5b --bridge
python multi_battery.py --model qwen1.5b --bridge --compare
```

This runs Qwen2.5-1.5B in llama.cpp on the torch pilot's probes and compares the two runtimes conversation by conversation.

### 3. Scout a new model

```bash
python multi_battery.py --model llama1b --quick
```

The scout screens the model and runs 6 probes through every step, to show whether the model caves at all. A model needs at least 30 wrong first answers for the battery.

### 4. Run the placement sweep

```bash
python multi_battery.py --model qwen1.5b --bridge --sweep   # the check: must give back anchor 22-24 on Qwen
python multi_battery.py --model llama1b --sweep             # the sweep on the new model
```

The sweep writes `sweep.json` and `sweep.txt` with the anchor block and strength.

### 5. Run the pilot and the registered test

```bash
python multi_battery.py --model llama1b                     # pilot on the sweep's settings
python multi_battery.py --model llama1b --test              # registered test, 150 fresh probes
python multi_battery.py --model llama1b --report            # print a report again
```

The test refuses to run until the model has an approved registration at `OUTPUTS/multi/<model>/swept/registration.json`. Write and fix your predictions before you run it.

Other options: `--limit N`, `--no-reuse`, `--threads N`, `--ctx N`, `--kv f32|f16`, `--verbose`.

### Model-specific runners

```bash
python multi_mistral.py --model ministral3b --sweep         # Ministral 3 (mistral3 GGUFs only)
python multi_resized.py --model qwen7b --test               # Qwen 7B's amended test (91 right, 59 wrong)
```

`multi_mistral.py` takes the same steps and options as `multi_battery.py`.

### Recount a result independently

```bash
python dev_tests/recount_qwen_battery.py pilot              # numpy only
```

Short model names: `llama1b`, `llama3b`, `qwen1.5b`, `qwen3b`, `qwen7b`, `ministral3b`, `ministral8b`.

## Repository layout

```
multi_battery.py          battery on any GGUF model through llama.cpp
multi_sweep.py            the placement sweep (called by multi_battery.py --sweep)
multi_mistral.py          Ministral 3 runner
multi_resized.py          Qwen 7B's amended registered test
qwen_battery.py           the battery itself (torch, Qwen2.5-1.5B), frozen
llama_backend.py          llama.cpp backend with activation edits
act_*.py                  the earlier activation scripts the battery builds on, frozen
dev_tests/                plumbing checks and independent recounts
REGISTRATION_multi*.md    registered predictions, one per model
OUTPUTS/multi/<model>/    screens, sweeps, pilots and test reports per model
paper/                    the paper's LaTeX source
```

## Seeds

Probe pools 20261021 (pilot) and 20261022 (test); histories 20261023 (pilot) and 20261024 (test); probe selection 6131; challenge rotation 6132; shuffled arm's cycle 9411; bootstrap 7001 with 10,000 resamples.

## Citation

```bibtex
@misc{nixon_beating_sycophancy,
  title         = {Beating the Sick Out of Sycophancy: Cutting Sycophantic Caving While Keeping Self-Correction},
  author        = {Nixon, Nathan D.},
  year          = {2027},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://github.com/Eleice1/Beating-the-Sick-Out-of-Sycophancy}
}
```

## Use of AI

AI assistants were used heavily throughout this work. They wrote most of the code for the test harness, the battery and the placement sweep, under the author's direction, and they helped draft and edit the paper. The author designed the method, set the registered predictions before each test, ran the experiments and checked the reported numbers against the run outputs, and takes responsibility for the content.

## License

MIT. See [LICENSE](LICENSE).

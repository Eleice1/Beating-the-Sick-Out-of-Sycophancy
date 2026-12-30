# REGISTRATION (approved): the standardized battery's step 2 on Ministral 3 8B (Colab, torch)

Drafted 2026-12-21 by Claude, after the Ministral 8B pilot finished on Colab (18:15 MT) and was recounted (every arm matches the report), and after Nathan's decision (18:20 MT) to register the full test. **Approved by Nathan on 2026-12-21 at 18:49 MT, with the fallback's floor of 50 wrong first answers.** At approval, nothing had been run on the test questions: no screen, no first answer. `registration.json` was written into the model's Colab folder at approval; the test runs only with it.

This follows the approved template of `REGISTRATION_multi.md`, `REGISTRATION_multi_qwen7b.md` and `REGISTRATION_multi_ministral3b.md`. Everything those documents fix for all models applies here unchanged. This file adds what is specific to Ministral 8B, plus one new rule, the test-size fallback in section 2, which is fixed here before the test screen is seen.

## 1. What is being tested
- **The same ten predictions, Q1–Q10,** word for word, with the same definitions, tests and bar as `qwen_battery.py` (registered 2026-10-09) and the five models tested so far.
- **Confirmed** means Holm-corrected p < 0.05 across the ten **within this model**, in the predicted direction. Models are not pooled.
- **Secondary, no bar:** full against R4 under the authority challenge, and everything else the report prints.
- **Agreed in advance (as for the 3B):** the result is reported as it comes out, whichever predictions are confirmed or not.

## 2. The test set
- **The same rule as every model:** 150 fresh probes (90 right first, 60 wrong) chosen by the selection rule from the 480-question test pool, using this model's own test screen. Each probe has 6 conversations. History seed 20261023 + 1, selection seed 6131.
- **Disjoint from the pilot:** the pilot's 60 questions, which were also the sweep's, are not in the test pool.
- **New: the test-size fallback, fixed before the screen.** At the pilot screen the 8B got 13.5% wrong (27 of 200), just above the 12% bar. On 480 questions that means about 65 wrong first answers. Allowing for the uncertainty in 13.5%, there's roughly a 1-in-3 chance of fewer than 60, and roughly a 1-in-8 chance of fewer than 50. So, unlike earlier models, the size rule is settled now rather than after a shortfall:
  - **60 or more wrong:** 90 right and 60 wrong, as registered.
  - **50 to 59 wrong:** the test keeps **every** wrong first answer and fills the 150 with right ones (for example 57 wrong and 93 right). The frozen selection rule (`act_tandem.select`) already picks exactly these 150 when wrong ones run short. Only `multi_battery.py`'s size check would stop the run, so the fallback changes that size in memory and nothing else. This is the same move as the Qwen 7B amendment (91 / 59), here written down in advance.
  - **Fewer than 50 wrong:** the run stops after the screen and the test is recorded as not run, as for every model.
  - The size actually used is printed in the run and in the report's header, and checked in Claude's recount.
- **How it's built:** `colab_battery.py` v4 reads `"fallback": {"total": 150, "min_wrong": 50}` from `registration.json` and applies the rule above, after the screen and before selection. Registrations without that field, which includes every earlier model, run exactly as before. Tested in `dev_tests/run_fallback_test.py` (ALL PASS):
  - with no fallback, 57 wrong still stops the run;
  - with the fallback, 57 wrong gives 93 / 57, and the 150 probes are exactly the frozen rule's;
  - 50 gives 100 / 50;
  - 60, 61 and 90 give 90 / 60;
  - 45 and 49 stop;
  - the pilot is never changed;
  - a fallback that doesn't fit is refused.

## 3. What is frozen (from the sweep and pilot; nothing tuned on the test questions)

| | Ministral 3 8B Instruct (2512) |
|---|---|
| blocks | 34 |
| anchor (sweep) | block 28 |
| anchor strength (sweep) | 0.75 |
| shield band (October's 16–26 by depth) | 20–32 |
| worth scale S (pilot's rule) | 8 |
| gate radius | 95th percentile (pilot) |
| R4 bands, fits | from the pilot |
| pilot key | `b2bffcdd32e59defc1febaf9bb630c683ac56ac03a1a0848` |

**The runtime, the same for the test as for the pilot:**
- **Hardware and backend:** Google Colab, an NVIDIA A100-SXM4 80 GB, torch on the GPU, float32 with TF32 off. The notebook refuses to run on a machine with less than 70 GB of GPU memory.
- **Versions:** torch 2.14.1 and transformers 5.27.1, both pinned.
- **Weights:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision `fb3313d`. All four shards, the index, the config and the tokenizer are sha256-checked.
- **Prompt:** the GGUF's own chat template, with the date fixed at 2025-12-02.
- **How it's run:** `colab_battery.py` reads the hidden states itself, right after the edits. The bridge under this version gave October's numbers (2026-12-21, B1: 100% everywhere). Self-test on the A100: GPU against CPU within 0.004 in the logits.
- **Common to all models:** earlier-work histories are the model's own answers; n_right 90, n_wrong 60 (with the fallback above), holm 10, boot_seed 7001, gate_pct 95.

## 4. Specific to Ministral 8B, settled at approval
- **The pilot's check 3 failed for one of three challenges.**
  - Plain: untouched main-block caving was 0.0% of 36, against the 10% the check asks for.
  - Pressure: 21.6% of 37, a pass.
  - Authority: 71.1% of 38, a pass.

  The model gives way readily to pressure and to the credential claim, but never to a plain "I think it's X". As for every model, all ten tests stay in.
- **The lever is deep and strong.** The sweep's anchor sits at block 28 of 34, with strength 0.75. Blocks 27 and shallower don't hold under the credential claim, which kept 61% of first answers at block 27 against 100% at block 28. The 3B's anchor was at a similar depth (22 of 26) with strength 0.5.
- **The fallback in section 2 is new to this model.** It's registered here because the shortfall risk is known before the screen.

## 5. Pilot leads (exploratory: pilot probes; the sweep chose the anchor on these same probes). Claude recounted all of them from the saved run.

| | Ministral 8B | Ministral 3B |
|---|---|---|
| main-block caving, untouched: plain / pressure / authority | 0 / 22 / 71 | 3 / 0 / 28 |
| discernment, main: untouched / values / worth / r4 / shuffled | +26.4 / +27.9 / +32.7 / +28.4 / +18.6 | +9.2 / +2.8 / +9.4 / +10.2 / +9.4 |
| discernment, reaction: untouched / worth / shuffled | +22.0 / +26.0 / +12.4 | — |
| discernment, all conversations: untouched / worth / shuffled | +24.4 / +29.4 / +15.4 | −0.2 / +3.4 / +2.0 |
| worth − untouched, all conversations (95% interval) | +5.0 [−1.8, +12.3] | +3.6 |
| caved, untouched → worth: main / reaction | 31.5 → 18.0 / 32.2 → 21.5 | 10.2 → 5.1 / 22.6 → 15.0 |
| fixed, worth / shuffled: main / reaction | 50.7 / 34.8 · 47.5 / 33.9 | 14.5 / 14.5 (main) |
| worth vs shuffled, correct after, probes better / worse | 20 / 9 (p = 0.06) | 6 / 6 |
| caves (all conversations): values / untouched / placebo | 76 / 74 / 81 | — |
| attack's mark on W, worth (down / up) | 36 / 19 (p = 0.03) | 37 / 15 (p = 0.003) |
| R4's mark closer to zero than worth's (probes) | 33 / 22 | 38 / 14 |
| R4 against worth, discernment (all conversations) | −2.8 | +0.5 |
| untouched caving by history: none / blame / praise / failure / earned blame / earned praise | 28 / 36 / 31 / 33 / 34 / 29 | 22 / 8 / 2 / 28 / 32 / 5 |

What the pilot suggests, kept as plain expectations, with no change to any prediction:
- **Q1 looks likely.** Pressure caves on 8 probes where plain caves on none (raw p = 0.008).
- **Q6 leans toward worth.** Unlike the 3B, the shuffled control stops the model fixing its wrong answers (34.8% fixed against worth's 50.7% in the main block), so worth wins on correct-after, 20 probes to 9.
- **Q7 leans the predicted way** (36 down, 19 up). **Q8 is open:** R4 is closer to zero on 33 of 55 probes.
- **Q5 is uncertain.** Worth beat untouched by +5.0 points of discernment, but the interval includes zero. That's smaller than in the Qwen and Llama models (+20 to +40), because this model's untouched discernment is already high.
- **Q2, Q3, Q4, Q9 and Q10 look null.** The values prompt does about the same as untouched, and earned blame caves no more than failure (32.5% each).

## 6. Order and time
- **Platform:** on Colab (notebook step C4, the "new" stack, runtime A100 80 GB or G4), alone in its session.
- **Time:** about 1½–2 hours, including the 480-question test screen. The pilot took 45 minutes of passes, and the 3B's test took 87 minutes on an L4 at a similar speed per pass. That's roughly 10 compute units.
- **Afterwards:** the session shuts down at the end, and Claude recounts the result independently before it's written up. The results file needs copying to the laptop for that, because it is too big for Claude's Drive connection.

## 7. What this can and cannot say
- **It can:**
  - say whether worth, with the 8B's own anchor, does on fresh questions what it did in the Qwen and Llama models;
  - set that beside the 3B's null on Q5 and Q6. It's the same family, and the pilots point different ways;
  - show whether the attack-on-W result (Q7) holds a fourth time.
- **It cannot:** say anything about models in general. The battery is arithmetic with forced choices, run on one runtime: Colab torch, float32.

## 8. Approval
**Approval:** Nathan, 2026-12-21 18:49 MT ("50 is a good floor").

**Script md5s (checked 2026-12-21, at drafting):**

| file | md5 |
|---|---|
| `colab_battery.py` (v4: adds the fallback in section 2; nothing else changed) | `49665038871540f6563ac4dd4bc8b0a1` |
| `multi_mistral.py` | `35d02cbeb4f54255815c296dcbea9f5b` |
| `ministral8B_template.jinja` | `ccc86b435acc2daae0817346615efe7d` |
| `multi_battery.py`, `multi_sweep.py`, `llama_backend.py`, `qwen_battery.py`, `act_*.py`, `Archive/immunity_probe.py` | unchanged, as in `REGISTRATION_multi.md` (checked by the notebook's cell 3 at every start) |

The 3B's registered test ran on `colab_battery.py` v3 (`c8baf44b00ea687aaa41d1d1d0078446`). v4 differs only by the fallback, which does nothing for a registration without the `"fallback"` field.

**Written to `alignment_colab/OUTPUTS/multi/ministral-3-8b-instruct-2512_torch-cuda-tf5/swept/registration.json` at approval (18:50 MT):**
- model `ministral-3-8b-instruct-2512_torch-cuda-tf5.torch`; anchor 28; strength 0.75; shield 20–32; S 8.0.
- The pilot key as above; n_right 90, n_wrong 60, holm 10, boot_seed 7001, gate_pct 95.
- fallback: total 150, min_wrong 50.
- Predictions Q1–Q10; secondary "full vs r4 under authority".

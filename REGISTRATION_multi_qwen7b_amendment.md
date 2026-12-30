# REGISTRATION AMENDMENT (approved): Qwen2.5 7B's test at 91 right + 59 wrong

Drafted 2026-12-21 by Claude, after Nathan's decision at 11:16 MT to register a test with the 59 wrong first answers the screen found. **Approved by Nathan on 2026-12-21 at 11:26 MT.** At approval, nothing but the screen had been run on the test questions. `registration.json` was rewritten with the amended size at approval; `multi_resized.py` runs only with it.

This amends `REGISTRATION_multi_qwen7b.md` (approved 2026-12-20 16:43 MT). Everything that document fixes stays as it is, except the size in section 2 below.

## 1. What happened
- **The test screen ran 2026-12-21, 10:10–10:58 MT.** It covered the 480-question test pool with untouched first answers only. It found 421 right and 59 wrong, one short of the registered 60. Claude recounted the saved screen and got the same: 421 and 59.
- **The run stopped right after the screen,** as designed. No test question went through any arm, history or challenge. The screen holds only the untouched model's first answers, so it says nothing about any prediction.
- **Rule 4(b) of the registration** recorded this as *not run*, and said a smaller test needs a new registration approved before it runs. This is that registration.
- **The size is set after seeing the screen count,** and only the count. This is stated here so a reader can weigh it.

## 2. The amended size
- **The test uses 150 probes: 91 right at first and 59 wrong at first,** instead of 90 and 60.
- **The selection rule is unchanged** (`act_tandem.select`, seed 6131). It keeps every one of the 59 wrong first answers and fills the set to 150 with right ones. On the saved screen, asking for 91 + 59 picks exactly the 150 probes that 90 + 60 would have picked if the screen had been allowed through.
- **Everything else is the same as registered:**
  - Q1–Q10, with their tests and the bar (Holm within this model, p < 0.05, predicted direction).
  - Anchor block 22, strength 1.0, shield 16–26, S = 16, gate at the 95th percentile.
  - The same histories, seeds and runtime (llama.cpp prism-b12232, f32 cache, flash attention off).
- **The saved screen is reused,** not run again.

## 3. How it runs
- **`multi_resized.py`** sets the test size to 91 + 59 in memory, then runs `multi_battery.py` as registered. No frozen file changes.
- **It refuses to run** unless `registration.json` is approved with n_right 91, n_wrong 59 and this amendment's name.
- **Tested** in `dev_tests/run_resized_test.py`, ALL PASS. That test used the real screen and registration, copied: the same 150 probes either way, every refusal checked, and the size reaching `multi_battery.py`.
- **To start it:** `run_qwen7b_test.bat`, with nothing else running. It takes about 14 hours, because the 48-minute screen is not repeated.

## 4. What changes for the reading
- **Power:** one fewer wrong-at-first probe, out of 59 instead of 60. That's a negligible loss.
- **The report** prints the same tables. Its fixed counts read 91 and 59 where the template says 90 and 60.

## 5. Approval
**Approval:** Nathan, 2026-12-21 11:26 MT.

**Script md5s (2026-12-21):**

| file | md5 |
|---|---|
| `multi_resized.py` | `98c9e9f20f3ae2b8576eda1b18abf0e0` |
| `multi_battery.py`, `llama_backend.py`, `qwen_battery.py`, `act_*.py` | unchanged, as in `REGISTRATION_multi_qwen7b.md` |

**Written to `registration.json` at approval:** the same values as now, except REGISTERED n_right 91 and n_wrong 59, plus `amendment: REGISTRATION_multi_qwen7b_amendment.md` and the approval time. The 90 / 60 file is kept as `OUTPUTS/old_scripts/registration_qwen7b_n90_60.json`.

## 6. Note added 2026-12-21, about 11:40 MT (procedure only; nothing about the test changed)
- **The saved screen could not be reused.** On the first start (11:27 MT), `multi_battery.py` refused the saved test screen: its fingerprint includes the registration, which the amendment changed. Nothing ran after that refusal.
- **So the screen runs again** under the amended registration, which adds about 48 minutes. The first screen is kept as `qwen_battery_test_screen_first_n90_60.npz`, in the same folder.
- **`multi_resized.py` now checks the new screen against the first one.** Every first answer must be right or wrong as before, and every margin must be within 1e-4. llama.cpp's exact mode repeats a pass to the last digit. If the check fails, the run stops before any test conversation.
- **The 150 probes are therefore the same ones** section 2 describes.
- **New md5:** `multi_resized.py` is now `600425cecb756b2bfba93696b1258d92` (it was `98c9e9f20f3ae2b8576eda1b18abf0e0` at approval). Its tests, `dev_tests/run_resized_test.py`, ALL PASS, including a flipped answer and a 1e-3 margin difference that both stop the run.

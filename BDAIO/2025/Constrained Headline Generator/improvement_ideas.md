# How to improve the 0.66 score

Current pipeline: sample 8 free headlines as references, generate 6 beams with banned words blocked, then pick the beam that agrees best with the references (MBR) minus its penalty.

Score per article = BERTScore F1 against the real headline − (banned words / words).

---

## 0. First, know what a gain means

- The leaderboard scores about 150 articles (30% of ~495).
- Per-article scores spread by roughly ±0.1, so the noise in the mean is about 0.1 / √150 ≈ **0.008**.
- That makes your +0.012 over the baseline real, but only just (about 1.5× the noise).
- **Rule:** treat any change below about 0.01 as "no change". Don't tune small knobs against the leaderboard.

## 1. Measure the ceiling (2 submissions, do this first)

| Submit | What it tells you |
|---|---|
| Free top beam, no ban (`generate(prompt, 1)[0]`) | Add its local average penalty back to get **F1_free**, the best meaning score the model reaches |
| `cands[0]` (first banned beam, no MBR) | How much the MBR selection step adds |

- If F1_free ≈ 0.68: avoiding banned words costs very little. Skip section 3 and go straight to section 2 (the prompt).
- If F1_free ≈ 0.75: the ban is costing a lot, so section 3 is worth doing.

## 2. Fix the prompt (probably the biggest lever)

The model was fine-tuned with some prompt format, and we guessed `"\n\nশিরোনাম:"`. A wrong format means every headline is slightly worse.

- Try 3–4 formats on the same ~20 articles and look at the outputs by eye:
  - article only, no label
  - `শিরোনাম:` before the article
  - English `Title:` / `Headline:`
  - the model's chat template, if `tokenizer.chat_template` exists
- The right format gives short, clean, newspaper-style headlines that stop on their own. A wrong one rambles, repeats the article, or adds junk.
- Also check whether a longer article slice (3000 characters instead of 2000) helps.

## 3. Give the ban more room (only if F1_free is high)

- **Raise `TOP_K`** from 40 to 100. More allowed tokens means more ways to rephrase around a banned word. The cost is a slower ban check.
- **More candidates:** `NUM_CANDS` 6 → 10–12.
- **Sampled candidates, not only beams:** add 4–6 constrained *samples*. Beams tend to be near-copies of each other, while samples add variety for MBR to choose from.

## 4. Make the MBR choice better

- **More references:** `NUM_REFS` 8 → 16. Each pseudo-reference is a noisy guess of the true headline, and averaging more guesses reduces the noise.
- **Add the free beams to the reference pool.** They're the model's most confident guesses and are often closest to the truth.
- **Score with the same BERTScore setup as the organisers.** If they use a different model, layer, or `rescale_with_baseline`, our ranking optimises a slightly wrong target. Check the competition's evaluation page and copy it exactly.

## 5. Control length

BERTScore F1 punishes headlines that are too long or too short compared to the real one.

- Print the average word count of your predictions. Bangla news headlines are usually around 6–10 words.
- If yours run long, lower `max_new_tokens`, or add a small length penalty to the MBR score.

## 6. Cheap safety nets

- **Empty prediction:** if everything fails, fall back to the first sentence of the article with banned words removed. That's better than an empty string, which scores about 0.
- **Penalty check:** we assumed the penalty counts whitespace words. One submission with a headline that deliberately contains a banned word would confirm it, but it isn't worth spending a submission on unless the score looks off.

## 7. Things that probably won't help

- Fine-tuning the model: not allowed / no labels, and too slow on a T4.
- Swapping in a different LLM: the competition fixes the model.
- Fiddling with temperature (0.7 vs 0.8) or `repetition_penalty`: the effect is smaller than the 0.008 noise.

---

## Suggested order

1. Two diagnostic submissions (section 1).
2. Prompt format check by eye (section 2), then one submission with the best format.
3. Only if F1_free is high: TOP_K 100, 12 candidates, 16 refs, free beams as refs (sections 3–4), in one submission.
4. Length check (section 5).

Each step is one run (about 1–2 h on a T4 with float16 and caching on) and one submission.

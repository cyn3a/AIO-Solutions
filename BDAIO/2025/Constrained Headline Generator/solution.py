# ============ Cell 1: install ============
!pip install -q bert-score

# ============ Cell 2: imports ============
import re
import time
import unicodedata
import pandas as pd
import torch
from bert_score import BERTScorer
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

# ============ Cell 3: load the model + quick test ============
model_name = "bdaio-org/newspaper-title-titulm3b"
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,           # half the memory, uses the T4's fast float16 cores
    device_map="auto"
)
model.config.use_cache = True            # the uploaded model has caching switched off: ~10x slower
model.generation_config.use_cache = True
print("model placed on:", set(getattr(model, "hf_device_map", {"": model.device}).values()))  # GPUs only (0, 1 or cuda) is good

input_text = "আজকের আবহাওয়ার খবর বলছে যে"
inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=30,
        temperature=0.7,
        top_p=0.95
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))


# ============ Cell 4: data, scorer, settings ============
df = pd.read_csv('test.csv')
print(len(df), "articles, columns:", df.columns.tolist())   # check these match the names below
ID_COL, TEXT_COL, BAN_COL = "id", "content", "negative_words"

scorer = BERTScorer(model_type="bert-base-multilingual-cased", device="cuda")
NUM_REFS, NUM_CANDS, TOP_K = 8, 6, 40
LABEL = "\n\nশিরোনাম:"   # "Headline:" in Bangla, put after the article

# ============ Cell 5: helpers ============
def nfc(text):
    return unicodedata.normalize("NFC", text)


def has_banned(text, banned):
    text = nfc(text)
    return any(b in text for b in banned)


def penalty(text, banned):
    words = text.split()
    return sum(has_banned(w, banned) for w in words) / max(len(words), 1)


class Ban(LogitsProcessor):
    def __init__(self, prompt_len, banned):
        self.prompt_len = prompt_len
        self.banned = banned

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, -float("inf"))
        for row in range(len(input_ids)):
            so_far = input_ids[row, self.prompt_len:].tolist()
            for t in scores[row].topk(TOP_K).indices.tolist():
                if not has_banned(tokenizer.decode(so_far + [t]), self.banned):
                    mask[row, t] = 0
            mask[row, tokenizer.eos_token_id] = 0
        return scores + mask


def generate(prompt, n, banned=None, sample=False):
    enc = tokenizer(prompt[:2000] + LABEL, return_tensors="pt").to(model.device)
    prompt_len = enc.input_ids.shape[1]
    processor = LogitsProcessorList([Ban(prompt_len, banned)] if banned else [])
    if sample:
        options = dict(do_sample=True, temperature=0.8, top_k=TOP_K)
    else:
        options = dict(do_sample=False, num_beams=n)
    with torch.no_grad():
        outputs = model.generate(**enc, **options, num_return_sequences=n, max_new_tokens=32,
                                 logits_processor=processor, repetition_penalty=1.1,
                                 stop_strings=["\n"], tokenizer=tokenizer, use_cache=True,
                                 pad_token_id=tokenizer.eos_token_id)
    texts = tokenizer.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)
    heads = [t.split("\n")[0].strip() for t in texts]
    return [h for h in heads if h]          # drop empty headlines (bert-score crashes on "")


def best_headline(content, negative):
    prompt = nfc(content)
    banned = [nfc(w) for w in re.findall(r"[^\s,\[\]'\"]+", str(negative))]
    refs = generate(prompt, NUM_REFS, sample=True)     # free: guesses of the real headline
    cands = generate(prompt, NUM_CANDS, banned)        # banned: clean options
    if not refs or not cands:                          # nothing to score
        return (cands or refs or [""])[0]
    best, best_score = "", -999
    for c in cands:
        _, _, f1 = scorer.score([c] * len(refs), refs)
        score = f1.mean().item() - penalty(c, banned)
        if score > best_score:
            best, best_score = c, score
    return best

# ============ Cell 6: check prompt and speed on 3 articles ============
start = time.time()
for content, negative in zip(df[TEXT_COL][:3], df[BAN_COL][:3]):
    print(repr(best_headline(content, negative)))
per_article = (time.time() - start) / 3
print(f"{per_article:.1f} s per article -> full run about {per_article * len(df) / 3600:.1f} h")
# Expect short Bangla headlines. If you see '' (empty), try LABEL = "\n\nশিরোনাম:\n"

# ============ Cell 7: run everything ============
start = time.time()
rows = []
for i, (id_, content, negative) in enumerate(zip(df[ID_COL], df[TEXT_COL], df[BAN_COL])):
    rows.append({"id": id_, "prediction": best_headline(content, negative)})
    if (i + 1) % 10 == 0:
        print(f"{i + 1}/{len(df)} done, {(time.time() - start) / (i + 1):.1f} s per article", flush=True)
        pd.DataFrame(rows).to_csv("submission.csv", index=False)   # partial save

pd.DataFrame(rows).to_csv("submission.csv", index=False)
print("finished", len(rows), "rows")
print(pd.read_csv("submission.csv").head())

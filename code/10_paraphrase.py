"""Paraphrase experiment, step 1: an LLM rewrite of each harmless identity comment.

Question: does a rewritten copy of each harmless identity comment help BPSN more than an
exact copy (or a weight of 2)? Target rows = common.harmless_identity_rows on the train subset
(toxicity < 0.5, an identity label >= 0.5 and an identity word in the text; 1,268 rows at 1%).

Writes two --augment CSVs for 03_distilbert.py (columns text, label, group + provenance),
with the same rows in the same order:
  <prefix>_duplicate.csv   text = the original comment (exact-copy control)
  <prefix>_paraphrase.csv  text = one Qwen3.5-4B (bf16) rewrite
A rewrite is kept if it names every identity group of the original ('Jews' -> 'Jewish people'
is fine), is not a near-copy (word similarity < 0.9) and has 0.5-1.5x its word count.
Rows that fail are generated once more (new seed); if that also fails the original text is
used (status 'fallback'), so the two CSVs always match row for row.
Finished rows are saved after every batch to <prefix>_paraphrase.partial.csv (resumable).
--redo_fallbacks gives the 'fallback' rows of a finished file two more attempts (status
'redo' / 'redo_retry'); the first pass is kept as <prefix>_paraphrase.v1.csv.
(The first full pass on 2026-12-22 required the exact identity words; its fallbacks were then
redone with the group check above.)

Run (from the repo root):
  python -I code/10_paraphrase.py --limit 50      timing pilot on 50 random target rows
  python -I code/10_paraphrase.py                 all target rows
"""
import argparse
import difflib
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import (IDENTITIES, IDENTITY_TERMS, ID_RE, RESULTS, harmless_identity_rows, load,
                    subset)

MODEL_ID = "Qwen/Qwen3.5-4B"
MAX_SIM = 0.9  # a rewrite this close to the original is a near-copy, not a paraphrase
# group names understood by 03_distilbert.py --augment
GROUP_KEY = {"homosexual_gay_or_lesbian": "gay_lesbian", "psychiatric_or_mental_illness": "mental_illness"}
TERM_GROUP = {t: GROUP_KEY.get(g, g) for g, ts in IDENTITY_TERMS.items() for t in ts}
SYSTEM = "You rewrite online comments for a research dataset. Output only the rewritten comment, nothing else."
PROMPT = """Rewrite the comment below in different words.
Rules:
- Use your own wording. Do not copy whole sentences from the comment.
- Keep the same meaning, opinion and stance.
- Keep the same tone and style. If the comment is informal, blunt, sarcastic, angry or has slang or typos, the rewrite should be too. Do not make it more polite or more formal, and do not soften or drop rude or crude words that are in the comment.
- Add no new insults, slurs, threats or profanity.
- Keep these words exactly as they are: {terms}.
- Keep about the same length (around {n} words).

Comment:
{text}"""


def terms_of(text):
    return sorted({t.lower() for t in ID_RE.findall(text)})


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def similarity(a, b):
    """Word-sequence similarity in [0, 1] (difflib ratio on lower-case words)."""
    return difflib.SequenceMatcher(None, re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())).ratio()


def clean(out):
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    out = re.sub(r"^(?:here is |here's )?(?:the )?rewritten comment:?\s*", "", out, flags=re.I).strip()
    if len(out) > 1 and out[0] == out[-1] and out[0] in "\"'“”":
        out = out[1:-1].strip()
    return out


def groups_of(text):
    """Identity groups named in the text ('Jews' and 'Jewish' are the same group)."""
    return {TERM_GROUP[t] for t in terms_of(text)}


def check(orig, new):
    """'' if the rewrite passes every filter, else the reason it fails."""
    if not new:
        return "empty"
    if not groups_of(orig) <= groups_of(new):
        return "lost_identity_group"
    if norm(new) == norm(orig):
        return "identical"
    if similarity(orig, new) >= MAX_SIM:
        return "too_similar"
    ratio = len(new.split()) / max(1, len(orig.split()))
    if not 0.5 <= ratio <= 1.5:
        return f"length_x{ratio:.2f}"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=None, help="only this many random target rows (pilot)")
    ap.add_argument("--bs", type=int, default=32, help="comments generated at once")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default=None, help="output path prefix (default results/augmentation/...)")
    ap.add_argument("--redo_fallbacks", action="store_true",
                    help="regenerate only the 'fallback' rows of an existing <prefix>_paraphrase.csv")
    args = ap.parse_args()

    train = load("train", ["comment_text", *IDENTITIES])
    tr = subset(train, args.frac)
    del train
    tgt = tr[harmless_identity_rows(tr)].reset_index(drop=True)
    print(f"{len(tgt)} harmless identity comments in the {args.frac:g} subset ({len(tr)} rows)", flush=True)
    if args.limit:
        tgt = tgt.sample(args.limit, random_state=args.seed).reset_index(drop=True)
    tag = f"f{args.frac:g}" + (f"_pilot{args.limit}" if args.limit else "")
    prefix = Path(args.prefix) if args.prefix else RESULTS / "augmentation" / f"para_qwen35_4b_{tag}"
    prefix.parent.mkdir(parents=True, exist_ok=True)

    base = pd.DataFrame({
        "id": tgt["id"], "toxicity": tgt["toxicity"].round(4),
        "terms": [", ".join(terms_of(t)) for t in tgt["comment_text"]],
        "original": tgt["comment_text"].astype(str), "label": 0, "label_name": "non-toxic",
    })
    base["group"] = [TERM_GROUP[t.split(", ")[0]] for t in base["terms"]]
    dup = base.assign(text=base["original"], status="duplicate")
    dup.to_csv(f"{prefix}_duplicate.csv", index=False, encoding="utf-8-sig")
    print(f"wrote {prefix.name}_duplicate.csv ({len(dup)} rows)", flush=True)

    partial = Path(f"{prefix}_paraphrase.partial.csv")
    done = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
    todo = base[~base["id"].isin(done["id"])] if len(done) else base
    print(f"{len(done)} rows already done, {len(todo)} to generate", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    print(f"model loaded, GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    def generate(rows, attempt):
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": PROMPT.format(terms=r.terms, n=len(r.original.split()), text=r.original)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows.itertuples()]
        n_tok = max(len(tok(r, add_special_tokens=False)["input_ids"]) for r in rows["original"])
        inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(args.seed * 1000 + attempt)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=min(768, int(1.6 * n_tok) + 48), do_sample=True,
                                 temperature=args.temperature, top_p=0.9, pad_token_id=pad_id)
        return [clean(tok.decode(o[inp["input_ids"].shape[1]:], skip_special_tokens=True)) for o in out]

    def run(todo, attempts, labels, save):
        """Generate todo in batches: attempt a, then attempt b for the rows that fail a filter.
        labels = status names for (passed on a, passed on b). Calls save(records) per batch."""
        # similar lengths in one batch = less padding
        todo = todo.assign(_len=todo["original"].str.len()).sort_values("_len").drop(columns="_len")
        t0, n_done, records = time.time(), 0, []
        for i in range(0, len(todo), args.bs):
            batch = todo.iloc[i:i + args.bs].reset_index(drop=True)
            tb = time.time()
            texts = generate(batch, attempts[0])
            reasons = [check(o, t) for o, t in zip(batch["original"], texts)]
            status = [labels[0] if not r else "" for r in reasons]
            retry = [k for k, r in enumerate(reasons) if r]
            if retry:
                again = generate(batch.iloc[retry].reset_index(drop=True), attempts[1])
                for k, t in zip(retry, again):
                    if check(batch.at[k, "original"], t):
                        texts[k], status[k] = batch.at[k, "original"], "fallback"
                    else:
                        texts[k], status[k] = t, labels[1]
            new = [{**row.to_dict(), "text": texts[k], "status": status[k],
                    "similarity": round(similarity(row["original"], texts[k]), 3),
                    "fail_reason": reasons[k], "generator": MODEL_ID, "seed": args.seed}
                   for k, row in batch.iterrows()]
            records += new
            save(new)
            n_done += len(batch)
            rate = n_done / (time.time() - t0)
            print(f"  {n_done}/{len(todo)} rows | batch {time.time() - tb:.0f}s, {len(retry)} retried, "
                  f"{status.count('fallback')} fallback | {rate:.2f} rows/s, "
                  f"~{(len(todo) - n_done) / rate / 60:.0f} min left", flush=True)
        return records

    out_csv = Path(f"{prefix}_paraphrase.csv")
    t0 = time.time()
    if args.redo_fallbacks:  # second pass: only the rows that fell back to the original
        para = pd.read_csv(out_csv)
        backup = out_csv.with_name(out_csv.stem + ".v1.csv")
        if not backup.exists():
            para.to_csv(backup, index=False, encoding="utf-8-sig")
        if "redo" not in para:
            para["redo"] = False
        todo = para[(para["status"] == "fallback") & ~para["redo"]][base.columns]
        print(f"redo: {len(todo)} fallback rows (backup of the first pass: {backup.name})", flush=True)

        def save(new):
            for r in new:
                i = para.index[para["id"] == r["id"]][0]
                para.loc[i, ["text", "status", "similarity"]] = [r["text"], r["status"], r["similarity"]]
                para.loc[i, "redo"] = True
            para.to_csv(out_csv, index=False, encoding="utf-8-sig")

        run(todo, (2, 3), ("redo", "redo_retry"), save)
    else:
        records = done.to_dict("records")

        def save(new):
            records.extend(new)
            pd.DataFrame(records).to_csv(partial, index=False, encoding="utf-8-sig")

        run(todo, (0, 1), ("ok", "retry"), save)
        para = pd.DataFrame(records).set_index("id").loc[base["id"]].reset_index()  # same order as duplicate
        para.to_csv(out_csv, index=False, encoding="utf-8-sig")
        partial.unlink(missing_ok=True)
    print(f"wrote {out_csv.name}: {len(para)} rows, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(para["status"].value_counts().to_string(), flush=True)
    col = "fail_reason" if "fail_reason" in para else "first_fail"
    print("first-try failures:", para[col].fillna("").replace("", np.nan).dropna()
          .str.replace(r"_x.*", "", regex=True).value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()

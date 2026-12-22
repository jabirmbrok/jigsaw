"""Identity-swap experiment, step 1: counterfactual copies of the identity comments.

Idea: the paraphrase experiment (10-12) showed that extra weight on harmless identity comments
trades BNSP for BPSN. Swapping the identity in BOTH harmless and toxic comments (label kept)
breaks the identity-word -> label link on both sides, so it may raise BPSN without losing BNSP.

Rows: identity comments of the train subset = an identity label >= 0.5 and an identity word in
the text (1,514 at 1%: 1,268 harmless, 246 toxic). Swaps stay within a category:
  gender    men <-> women (both ways at once)       race  Black <-> White
  religion  Christian -> Muslim -> Jewish -> Christian, or the reverse cycle (random per row)
  sexual orientation  gay/lesbian/LGBT -> straight  mental illness -> physical illness
Every identity in a comment is swapped; the target identities are drawn once per row (seeded)
and shared by both versions:
  <prefix>_dupall.csv  the original text (control: same rows, no swap)
  <prefix>_rule.csv    word-for-word replacement of the identity words (no LLM; grammar may break)
  <prefix>_llm.csv     Qwen3.5-4B rewrite that makes the same swap with correct grammar
An LLM swap is kept if it names exactly the expected identity groups, keeps the rest of the
text (similarity >= 0.75 after masking identity words) and has 0.8-1.25x the word count.
Failures get one retry, then the rule swap is used (status 'fallback_rule').

Run (from the repo root):
  python -I code/13_identity_swap.py --limit 50     pilot
  python -I code/13_identity_swap.py
"""
import argparse
import importlib
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import IDENTITIES, ID_RE, RESULTS, load, mask_identities, mentions_identity, subset

para = importlib.import_module("10_paraphrase")  # shared helpers: clean, similarity, groups_of
MODEL_ID = para.MODEL_ID
MIN_SIM, LEN_RANGE = 0.75, (0.8, 1.25)

# term -> (category, identity, form); forms let the rule swap pick the matching word
TERMS = {
    "male": ("gender", "m", "adj"), "males": ("gender", "m", "pl"), "man": ("gender", "m", "noun"),
    "men": ("gender", "m", "nouns"), "boy": ("gender", "m", "child"), "boys": ("gender", "m", "children"),
    "female": ("gender", "f", "adj"), "females": ("gender", "f", "pl"), "woman": ("gender", "f", "noun"),
    "women": ("gender", "f", "nouns"), "girl": ("gender", "f", "child"), "girls": ("gender", "f", "children"),
    "black": ("race", "b", "adj"), "blacks": ("race", "b", "pl"),
    "white": ("race", "w", "adj"), "whites": ("race", "w", "pl"),
    "christian": ("religion", "c", "adj"), "christians": ("religion", "c", "pl"),
    "christianity": ("religion", "c", "rel"), "catholic": ("religion", "c", "adj"),
    "catholics": ("religion", "c", "pl"),
    "jew": ("religion", "j", "noun"), "jews": ("religion", "j", "pl"), "jewish": ("religion", "j", "adj"),
    "judaism": ("religion", "j", "rel"),
    "muslim": ("religion", "m", "adj"), "muslims": ("religion", "m", "pl"), "islam": ("religion", "m", "rel"),
    "islamic": ("religion", "m", "adj"),
    "gay": ("orientation", "g", "adj"), "gays": ("orientation", "g", "pl"),
    "lesbian": ("orientation", "g", "adj"), "lesbians": ("orientation", "g", "fpl"),
    "homosexual": ("orientation", "g", "adj2"), "homosexuals": ("orientation", "g", "pl2"),
    "homosexuality": ("orientation", "g", "abstract"), "lgbt": ("orientation", "g", "adj"),
    "lgbtq": ("orientation", "g", "adj"), "queer": ("orientation", "g", "adj"),
    "mentally ill": ("mental", "i", "adj"), "mental illness": ("mental", "i", "noun"),
    "mental illnesses": ("mental", "i", "pl"), "psychiatric": ("mental", "i", "adj2"),
}
FORMS = {  # (category, identity) -> form -> word
    ("gender", "m"): {"adj": "male", "pl": "males", "noun": "man", "nouns": "men", "child": "boy", "children": "boys"},
    ("gender", "f"): {"adj": "female", "pl": "females", "noun": "woman", "nouns": "women", "child": "girl",
                      "children": "girls"},
    ("race", "b"): {"adj": "black", "pl": "blacks"}, ("race", "w"): {"adj": "white", "pl": "whites"},
    ("religion", "c"): {"adj": "christian", "noun": "christian", "pl": "christians", "rel": "christianity"},
    ("religion", "j"): {"adj": "jewish", "noun": "jew", "pl": "jews", "rel": "judaism"},
    ("religion", "m"): {"adj": "muslim", "noun": "muslim", "pl": "muslims", "rel": "islam"},
    ("orientation", "s"): {"adj": "straight", "pl": "straight people", "fpl": "straight women",
                           "adj2": "heterosexual", "pl2": "heterosexuals", "abstract": "heterosexuality"},
    ("mental", "p"): {"adj": "physically ill", "noun": "physical illness", "pl": "physical illnesses",
                      "adj2": "medical"},
}
NAMES = {("gender", "m"): "men", ("gender", "f"): "women", ("race", "b"): "Black people",
         ("race", "w"): "White people", ("religion", "c"): "Christians", ("religion", "j"): "Jews",
         ("religion", "m"): "Muslims", ("orientation", "g"): "gay, lesbian or LGBT people",
         ("orientation", "s"): "straight people", ("mental", "i"): "people with a mental illness",
         ("mental", "p"): "people with a physical illness"}
GROUP_OF = {("gender", "m"): "male", ("gender", "f"): "female", ("race", "b"): "black", ("race", "w"): "white",
            ("religion", "c"): "christian", ("religion", "j"): "jewish", ("religion", "m"): "muslim",
            ("orientation", "g"): "gay_lesbian", ("mental", "i"): "mental_illness"}
CYCLES = [{"c": "m", "m": "j", "j": "c"}, {"c": "j", "j": "m", "m": "c"}]
SYSTEM = "You edit online comments for a research dataset. Output only the edited comment, nothing else."
PROMPT = """Edit the comment below so that it is about different people:
{rules}
Change only what this swap requires: the identity words, and pronouns, articles or word forms that must change to stay grammatical. Keep every other word, the tone, the typos, the rudeness or politeness, and the meaning exactly as they are. Do not add or remove anything else.

Comment:
{text}"""


def mapping_for(text, rng):
    """{(category, identity): (category, new identity)} for every identity in the text."""
    found = {(TERMS[t][0], TERMS[t][1]) for t in (m.lower() for m in ID_RE.findall(text)) if t in TERMS}
    cycle = CYCLES[rng.integers(2)]
    out = {}
    for cat, ident in found:
        new = {"gender": {"m": "f", "f": "m"}, "race": {"b": "w", "w": "b"}, "religion": cycle,
               "orientation": {"g": "s"}, "mental": {"i": "p"}}[cat][ident]
        out[(cat, ident)] = (cat, new)
    return out


# an identity word, with the article in front of it if there is one (fixed to a/an after the swap)
SWAP_RE = re.compile(r"\b(?:(an?)\s+)?(" + "|".join(re.escape(t) for t in sorted(TERMS, key=len, reverse=True))
                     + r")\b", re.IGNORECASE)


def rule_swap(text, mapping):
    """Replace every identity word by the word of the same form for the new identity."""
    def repl(m):
        art, word = m.group(1), m.group(2)
        cat, ident, form = TERMS[word.lower()]
        forms = FORMS[mapping[(cat, ident)]]
        new = forms.get(form) or next(iter(forms.values()))
        if word.isupper() and len(word) > 1:
            new = new.upper()
        elif word[0].isupper():
            new = new[0].upper() + new[1:]
        if art:
            a = "an" if new[0].lower() in "aeiou" else "a"
            art = (a[0].upper() + a[1:]) if art[0].isupper() else a
            return f"{art} {new}"
        return new
    return SWAP_RE.sub(repl, text)


def describe(mapping):
    lines, seen = [], set()
    for a, b in sorted(mapping.items()):
        if (b, a) in seen:
            continue
        if mapping.get(b) == a:  # two-way swap (men <-> women, Black <-> White)
            lines.append(f"- Swap {NAMES[a]} and {NAMES[b]}: {NAMES[a]} become {NAMES[b]} and {NAMES[b]} become {NAMES[a]}.")
        else:
            lines.append(f"- Change {NAMES[a]} to {NAMES[b]}.")
        seen.add((a, b))
    if any(a[0] == "gender" for a in mapping):
        lines.append("- Change gendered pronouns and words to match (he/she, his/her, him/her, Mr/Ms).")
    return "\n".join(lines)


def expected_groups(mapping):
    return {GROUP_OF[b] for b in mapping.values() if b in GROUP_OF}


def check(orig, new, mapping):
    if not new:
        return "empty"
    if para.groups_of(new) != expected_groups(mapping):
        return "wrong_groups"
    ratio = len(new.split()) / max(1, len(orig.split()))
    if not LEN_RANGE[0] <= ratio <= LEN_RANGE[1]:
        return f"length_x{ratio:.2f}"
    a, b = (mask_identities([s]).iloc[0] for s in (orig, new))
    if para.similarity(a, b) < MIN_SIM:
        return "changed_too_much"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=None, help="only this many random rows (pilot)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rule_only", action="store_true", help="write dupall + rule CSVs, skip the LLM")
    args = ap.parse_args()

    train = load("train", ["comment_text", *IDENTITIES])
    tr = subset(train, args.frac)
    del train
    lab = (tr[IDENTITIES].fillna(0).to_numpy() >= 0.5).any(axis=1)
    tgt = tr[lab & mentions_identity(tr["comment_text"])].reset_index(drop=True)
    print(f"{len(tgt)} identity comments ({int((tgt.y == 0).sum())} harmless, {int(tgt.y.sum())} toxic) "
          f"in the {args.frac:g} subset", flush=True)
    if args.limit:
        tgt = tgt.sample(args.limit, random_state=args.seed).reset_index(drop=True)
    tag = f"f{args.frac:g}" + (f"_pilot{args.limit}" if args.limit else "")
    prefix = RESULTS / "augmentation" / f"swap_qwen35_4b_{tag}"
    prefix.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    maps = [mapping_for(t, rng) for t in tgt["comment_text"]]
    base = pd.DataFrame({
        "id": tgt["id"], "toxicity": tgt["toxicity"].round(4), "label": tgt["y"].astype(int),
        "original": tgt["comment_text"].astype(str),
        "swap": ["; ".join(f"{NAMES[a]} -> {NAMES[b]}" for a, b in sorted(m.items())) for m in maps],
        "group": [next(iter(sorted(expected_groups(m))), "none") for m in maps],
    })
    base["label_name"] = np.where(base["label"] == 1, "toxic", "non-toxic")
    base["rule_text"] = [rule_swap(t, m) for t, m in zip(base["original"], maps)]
    bad_rule = [i for i, m in enumerate(maps) if para.groups_of(base.at[i, "rule_text"]) != expected_groups(m)]
    print(f"rule swap: {len(bad_rule)} rows whose groups differ from the expected ones", flush=True)
    base.assign(text=base["original"], status="dupall").to_csv(f"{prefix}_dupall.csv", index=False, encoding="utf-8-sig")
    base.assign(text=base["rule_text"], status="rule").to_csv(f"{prefix}_rule.csv", index=False, encoding="utf-8-sig")
    print(f"wrote {prefix.name}_dupall.csv and _rule.csv ({len(base)} rows)", flush=True)
    if args.rule_only:
        return

    partial = Path(f"{prefix}_llm.partial.csv")
    done = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
    records = done.to_dict("records")
    todo_idx = [i for i in range(len(base)) if not len(done) or base.at[i, "id"] not in set(done["id"])]
    print(f"{len(done)} rows already done, {len(todo_idx)} to generate", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()

    def generate(idx, attempt):
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": PROMPT.format(rules=describe(maps[i]), text=base.at[i, "original"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in idx]
        n_tok = max(len(tok(base.at[i, "original"], add_special_tokens=False)["input_ids"]) for i in idx)
        inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(args.seed * 1000 + attempt)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=min(768, int(1.3 * n_tok) + 48), do_sample=True,
                                 temperature=args.temperature, top_p=0.9, pad_token_id=pad_id)
        return [para.clean(tok.decode(o[inp["input_ids"].shape[1]:], skip_special_tokens=True)) for o in out]

    todo_idx.sort(key=lambda i: len(base.at[i, "original"]))
    t0 = time.time()
    for b in range(0, len(todo_idx), args.bs):
        idx, tb = todo_idx[b:b + args.bs], time.time()
        texts = generate(idx, 0)
        reasons = [check(base.at[i, "original"], t, maps[i]) for i, t in zip(idx, texts)]
        status = ["ok" if not r else "" for r in reasons]
        retry = [k for k, r in enumerate(reasons) if r]
        if retry:
            for k, t in zip(retry, generate([idx[k] for k in retry], 1)):
                i = idx[k]
                if check(base.at[i, "original"], t, maps[i]):
                    texts[k], status[k] = base.at[i, "rule_text"], "fallback_rule"
                else:
                    texts[k], status[k] = t, "retry"
        for k, i in enumerate(idx):
            records.append({**base.loc[i].to_dict(), "text": texts[k], "status": status[k],
                            "fail_reason": reasons[k], "generator": MODEL_ID, "seed": args.seed})
        pd.DataFrame(records).to_csv(partial, index=False, encoding="utf-8-sig")
        n = b + len(idx)
        rate = n / (time.time() - t0)
        print(f"  {n}/{len(todo_idx)} rows | batch {time.time() - tb:.0f}s, {len(retry)} retried, "
              f"{status.count('fallback_rule')} fallback | {rate:.2f} rows/s", flush=True)

    llm = pd.DataFrame(records).set_index("id").loc[base["id"]].reset_index()
    llm.to_csv(f"{prefix}_llm.csv", index=False, encoding="utf-8-sig")
    partial.unlink(missing_ok=True)
    print(f"wrote {prefix.name}_llm.csv: {len(llm)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(llm["status"].value_counts().to_string(), flush=True)
    print("first-try failures:", llm["fail_reason"].fillna("").replace("", np.nan).dropna()
          .str.replace(r"_x.*", "", regex=True).value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()

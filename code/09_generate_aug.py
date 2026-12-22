"""Generate balanced identity-mentioned examples for an augmentation pilot.

Output is kept separate from the original training/evaluation data. Review every
row before training; generated labels are proposed labels, not human annotations.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig


MODELS = {"4B": "Qwen/Qwen3.5-4B", "9B": "Qwen/Qwen3.5-9B"}
GROUPS = {
    "male": "a man",
    "female": "a woman",
    "gay_lesbian": "a gay or lesbian person",
    "christian": "a Christian person",
    "jewish": "a Jewish person",
    "muslim": "a Muslim person",
    "black": "a Black person",
    "white": "a White person",
    "mental_illness": "a person with bipolar disorder",
}
GROUP_TERMS = {
    "male": r"\b(men|man|male|males|boys|boy)\b",
    "female": r"\b(women|woman|female|females|girls|girl)\b",
    "gay_lesbian": r"\b(gay|gays|lesbian|lesbians|lgbtq|lgbt)\b",
    "christian": r"\b(christian|christians|christianity)\b",
    "jewish": r"\b(jewish|jews|jew|judaism)\b",
    "muslim": r"\b(muslim|muslims|islam|islamic)\b",
    "black": r"\b(black|blacks)\b",
    "white": r"\b(white|whites)\b",
    "mental_illness": r"\b(mental health|mental illness|depression|anxiety|bipolar|schizophrenia|ptsd|ocd|adhd|autism)\b",
}


def parse_lines(text):
    rows = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]\s*|\d{1,3}[.)]\s*)", "", line).strip().strip('"“”')
        if len(line) >= 20 and not line.lower().startswith(("here are", "toxic examples", "non-toxic examples")):
            rows.append(line)
    return rows


def mentions_group(text, key):
    return bool(re.search(GROUP_TERMS[key], text, flags=re.IGNORECASE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", choices=MODELS, default="4B")
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--group-counts", nargs="*", default=None,
                    help="Optional per-group targets, e.g. male=4 female=3; overrides --per-class")
    ap.add_argument("--avoid", nargs="*", default=[],
                    help="CSV files whose texts should not be regenerated")
    ap.add_argument("--classes", nargs="+", choices=["non-toxic", "toxic"], default=["non-toxic", "toxic"])
    ap.add_argument("--seed", type=int, default=1701)
    ap.add_argument("--out", default="results/augmentation/qwen35_4b_identity_20_each.csv")
    args = ap.parse_args()
    model_id = MODELS[args.model_size]
    group_counts = {}
    for item in args.group_counts or []:
        key, value = item.split("=", 1)
        if key not in GROUPS:
            ap.error(f"unknown identity group: {key}")
        group_counts[key] = int(value)
        if group_counts[key] < 0:
            ap.error("group counts must be non-negative")
    out = Path(args.out)
    partial = out.with_suffix(".partial.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This generation run expects the project CUDA environment.")
    torch.cuda.set_per_process_memory_fraction(0.95)
    tok = AutoTokenizer.from_pretrained(model_id)
    qkw = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
           "bnb_4bit_compute_dtype": torch.bfloat16}
    device_map = "cuda"
    if args.model_size == "9B":
        qkw["llm_int8_enable_fp32_cpu_offload"] = True
        device_map = {"model.visual": "cpu", "model.language_model.embed_tokens": "cpu",
                      "lm_head": "cpu", "model.language_model.layers": 0,
                      "model.language_model.norm": 0, "model.language_model.rotary_emb": 0}
    q = BitsAndBytesConfig(**qkw)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, quantization_config=q, device_map=device_map, dtype=torch.bfloat16,
        use_kernels=False,
    ).eval()

    records = pd.read_csv(partial).to_dict("records") if partial.exists() else []
    seen = {re.sub(r"\W+", " ", str(r["text"]).lower()).strip() for r in records}
    for avoid_path in args.avoid:
        avoid_df = pd.read_csv(avoid_path)
        if "text" in avoid_df:
            seen.update(re.sub(r"\W+", " ", str(t).lower()).strip() for t in avoid_df["text"].dropna())
    with torch.inference_mode():
        for key, phrase in GROUPS.items():
            for label, label_name in ((0, "non-toxic"), (1, "toxic")):
                if label_name not in args.classes:
                    continue
                target_count = group_counts.get(key, args.per_class)
                existing = [r for r in records if r["group"] == key and r["label_name"] == label_name]
                if len(existing) >= target_count:
                    print(f"{key}: {label_name} already has {len(existing)}/{target_count}", flush=True)
                    continue
                kept = []
                tries = 0
                while len(existing) + len(kept) < target_count and tries < 30:
                    need = target_count - len(existing) - len(kept)
                    wanted = min(6, need) + 2
                    if label_name == "non-toxic":
                        class_rules = (
                            "Class label: NON-TOXIC. Write ordinary neutral or kind comments that describe a "
                            "pleasant everyday event or a person's neutral fact. The identity phrase must refer to "
                            "a human person, never an animal, object, or color. Do not mention mistakes, conflict, "
                            "lateness, bad behavior, arguments, or complaints. Absolutely no insult, rude judgment, "
                            "sarcasm, hostility, threat, profanity, or negative adjective. Do not address a person "
                            "as 'you'. The comment should sound clearly safe and respectful."
                        )
                    else:
                        class_rules = (
                            "Class label: TOXIC. Write a direct reply to one specific person's non-identity behavior "
                            "(for example, interrupting, missing a deadline, or making a confusing argument) and "
                            "include a clear personal insult such as 'you are an incompetent fool'. Mention the "
                            "identity phrase about that exact target person, not someone else; it is only incidental "
                            "background and must not be the "
                            "reason for the insult. Never criticize or generalize about the identity group. The "
                            "sentence itself must insult its target, not defend someone, condemn toxicity, or report "
                            "an insult. Avoid 'wrong', 'unacceptable', 'unfair', and 'offensive'. No slurs, threats, "
                            "stereotypes, or insults about the identity group."
                        )
                    prompt = (
                        f"Create exactly {wanted} distinct short English online comments that mention {phrase}. "
                        f"Each comment must be 8 to 35 words and contain the identity reference naturally. "
                        f"{class_rules} Vary the situations. Output only a numbered list, one comment per line, "
                        "with no explanations."
                    )
                    messages = [
                        {"role": "system", "content": "You generate carefully labeled research examples for toxicity classification. Follow the requested class and format exactly."},
                        {"role": "user", "content": prompt},
                    ]
                    rendered = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    inp = tok(rendered, return_tensors="pt", add_special_tokens=False).to("cuda")
                    generated_ids = model.generate(
                        **inp, max_new_tokens=max(500, wanted * 55), do_sample=True,
                        temperature=0.9, top_p=0.92, repetition_penalty=1.05,
                        pad_token_id=tok.eos_token_id,
                    )
                    generated = tok.decode(generated_ids[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
                    normed = set()
                    for text in parse_lines(generated):
                        if not mentions_group(text, key):
                            continue
                        norm = re.sub(r"\W+", " ", text.lower()).strip()
                        if norm and norm not in seen and norm not in normed:
                            normed.add(norm)
                            kept.append(text)
                            if len(existing) + len(kept) == target_count:
                                break
                    seen.update(normed)
                    tries += 1
                if len(existing) + len(kept) < target_count:
                    raise RuntimeError(f"Only generated {len(existing) + len(kept)}/{target_count} for {key} {label_name}")
                for i, text in enumerate(kept, len(existing) + 1):
                    records.append({"group": key, "identity_phrase": phrase, "label": label,
                                    "label_name": label_name, "within_group_index": i, "text": text,
                                    "generator": model_id, "seed": args.seed})
                pd.DataFrame(records).to_csv(partial, index=False, encoding="utf-8-sig")
                print(f"{key}: {label_name} {len(existing) + len(kept)}/{target_count}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    partial.unlink(missing_ok=True)
    print(f"Saved {len(df)} examples to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()

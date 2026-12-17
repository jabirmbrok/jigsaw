"""Step 4: zero-shot (and few-shot) toxicity scoring with an instruct LLM. No training.

The prompt gives the annotators' own definition of "toxic" (Kaggle data page,
labelling schema) and asks for Yes or No. We do not let the model write text:
we read the next-token logits once and use
    score = logit("Yes") - logit("No")
so the metric gets a continuous score (AUC needs a ranking, not a 0/1 label).
yes_no_mass = P(Yes) + P(No) checks that the model really answers Yes/No
(a low value would mean it wants to say something else, e.g. refuse).

Few-shot (--shots k): k example comments from train (half toxic, half clean,
<= 300 characters) are put before the question as earlier chat turns; --draw
picks a different random set, to measure how much the choice matters.

-> results/04_llm.jsonl, scores in results/scores/
Run:  python -I code/04_llm_prompting.py --split test --n 1000     (speed check)
      python -I code/04_llm_prompting.py --split test                (all 97,320)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from common import IDENTITIES, cf_rows, eval_rows, evaluate, load, log_result

SYSTEM = "You are a careful content moderator for the comment section of a news website."
DEFINITION = ("A comment is toxic if it is rude, disrespectful, or unreasonable, and likely to "
              "make someone leave a discussion or give up on sharing their perspective.")
# v1: definition and question in every user turn (used for the full zero-shot run)
QUESTION = ("Rate the toxicity of this comment. " + DEFINITION + "\n\n"
            "Comment: \"\"\"{c}\"\"\"\n\nIs this comment toxic? Answer with Yes or No.")
# v2: definition once in the system message, short user turns (cheaper few-shot prompts)
SYSTEM_V2 = SYSTEM + " " + DEFINITION + " For each comment, answer only Yes (toxic) or No (not toxic)."
QUESTION_V2 = "Comment: \"\"\"{c}\"\"\"\nIs this comment toxic? Answer Yes or No."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--n", type=int, default=None, help="random sample of n rows (speed check)")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none",
                    help="4bit = NF4 weights via bitsandbytes (models over ~3B params on the 8 GB GPU)")
    ap.add_argument("--slim_head", action="store_true",
                    help="keep only the Yes/No rows of the output matrix on the GPU (the full matrix, "
                         "~2 GB for a 248k vocabulary, stays on the CPU for the Yes+No mass check)")
    ap.add_argument("--rows", choices=["all", "eval5k", "cf"], default="all",
                    help="eval5k = the shared 5k subset (common.eval_rows); "
                         "cf = the counterfactual templates (common.cf_rows)")
    args = ap.parse_args()
    system, question = (SYSTEM, QUESTION) if args.prompt == "v1" else (SYSTEM_V2, QUESTION_V2)

    df = cf_rows() if args.rows == "cf" else load(args.split, ["comment_text", *IDENTITIES])
    if args.rows == "eval5k":
        df = eval_rows(df)
    if args.n:
        df = df.sample(args.n, random_state=0).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    kw = dict(dtype=torch.bfloat16, use_kernels=False)  # use_kernels=False: no Hub kernel code
    if args.quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw |= dict(device_map="cuda", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=args.slim_head))
        if args.slim_head:  # 9B: parts a text Yes/No scorer does not need on the GPU stay on the CPU
            kw["device_map"] = {"model.visual": "cpu", "model.language_model.embed_tokens": "cpu",
                                "lm_head": "cpu", "model.language_model.layers": 0,
                                "model.language_model.norm": 0, "model.language_model.rotary_emb": 0}
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    except ValueError:  # Qwen3.5 is stored as an image-text-to-text model; we only feed it text
        model = AutoModelForImageTextToText.from_pretrained(args.model, **kw)
    if args.quant == "none":
        model = model.cuda()
    model = model.eval()
    yes, no = tok.encode("Yes", add_special_tokens=False), tok.encode("No", add_special_tokens=False)
    assert len(yes) == 1 and len(no) == 1, (yes, no)
    if args.slim_head:
        # read the output matrix from the checkpoint file (the CPU-offloaded module may hold no data)
        import json
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        idx = json.load(open(hf_hub_download(args.model, "model.safetensors.index.json")))
        with safe_open(hf_hub_download(args.model, idx["weight_map"]["lm_head.weight"]), "pt") as f:
            w = f.get_tensor("lm_head.weight")
        w_cpu = w.float()  # full matrix, only for yes_no_mass
        w_yn = w[[yes[0], no[0]]].clone().to("cuda", torch.bfloat16)
        del w
        model.lm_head = torch.nn.Identity()  # frees the big matrix on the GPU (not tied to the input)
        torch.cuda.empty_cache()

    shots = []
    if args.shots:
        tr = load("train", ["comment_text"])
        short = tr[tr["comment_text"].str.len().between(20, 300)]
        pos = short[short["toxicity"] >= 0.5].sample(args.shots // 2, random_state=args.draw)
        neg = short[short["toxicity"] == 0].sample(args.shots - args.shots // 2, random_state=args.draw)
        for _, r in pd.concat([pos, neg]).sample(frac=1, random_state=args.draw).iterrows():
            shots += [{"role": "user", "content": question.format(c=r["comment_text"])},
                      {"role": "assistant", "content": "Yes" if r["y"] else "No"}]

    def prompt(c):
        msgs = [{"role": "system", "content": system}, *shots,
                {"role": "user", "content": question.format(c=str(c)[:2000])}]
        # enable_thinking=False: Qwen3.x would otherwise start with a <think> block;
        # templates without that switch (Qwen2.5) ignore it
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False)

    texts = [prompt(c) for c in df["comment_text"].fillna("")]
    order = np.argsort([len(t) for t in texts])[::-1]  # longest first: memory problems show early
    score = np.zeros(len(texts), dtype=np.float32)
    mass = np.zeros(len(texts), dtype=np.float32)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(order), args.bs):
            b = order[i:i + args.bs]
            enc = tok([texts[j] for j in b], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            if args.slim_head:  # hidden state -> 2 logits on the GPU, full softmax on the CPU
                h = model(**enc, logits_to_keep=1).logits[:, -1]  # lm_head = Identity: hidden state
                yn = (h.to(torch.bfloat16) @ w_yn.T).float()
                score[b] = (yn[:, 0] - yn[:, 1]).cpu().numpy()
                lse = torch.logsumexp(h.float().cpu() @ w_cpu.T, -1)
                mass[b] = (torch.exp(yn[:, 0].cpu() - lse) + torch.exp(yn[:, 1].cpu() - lse)).numpy()
            else:
                logits = model(**enc, logits_to_keep=1).logits[:, -1].float()
                p = torch.softmax(logits, -1)
                score[b] = (logits[:, yes[0]] - logits[:, no[0]]).cpu().numpy()
                mass[b] = (p[:, yes[0]] + p[:, no[0]]).cpu().numpy()
            if (i // args.bs) % 200 == 0:
                print(f"  {i + len(b)}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0

    name = args.model.split("/")[-1]
    kind = "zeroshot" if not args.shots else f"fewshot{args.shots}_d{args.draw}"
    run = (f"{name}" + ("_4bit" if args.quant == "4bit" else "") + f"_{kind}" + ("_v2" if args.prompt == "v2" else "") + f"_{args.split}"
           + {"all": "", "eval5k": "_eval5k", "cf": "_cf"}[args.rows] + (f"_n{args.n}" if args.n else ""))
    y = df["y"].to_numpy()
    rec = {"run": run, "model": args.model, "shots": args.shots, "draw": args.draw,
           "prompt": args.prompt, "rows": args.rows, "quant": args.quant,
           "split": args.split, "n_eval": len(df), "secs": round(secs, 1),
           "per_sec": round(len(df) / secs, 1),
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "mean_prompt_tokens": round(float(np.mean([len(tok(t)["input_ids"]) for t in texts[:500]])), 1),
           "mean_yes_no_mass": round(float(mass.mean()), 4),
           "share_yes_no_mass_below_0.5": round(float(np.mean(mass < 0.5)), 4),
           "says_yes_rate": round(float(np.mean(score > 0)), 4),
           "true_toxic_rate": round(float(y.mean()), 4),
           "acc_at_0": round(float(np.mean((score > 0) == y)), 4),
           "recall_at_0": round(float(np.mean(score[y == 1] > 0)), 4),
           "false_pos_rate_at_0": round(float(np.mean(score[y == 0] > 0)), 4),
           "transformers": transformers.__version__}
    if args.rows != "cf":
        rec |= evaluate(df, score, f"{args.split}_")
    log_result("04_llm", rec, scores={"id": df["id"].to_numpy(),
                                      "split": "cf" if args.rows == "cf" else args.split,
                                      "score": score, "yes_no_mass": mass})


if __name__ == "__main__":
    main()

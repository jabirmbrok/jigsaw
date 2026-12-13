"""Step 3: a pretrained encoder with LoRA (or full fine-tuning, or head only) on the toxic label.

Backbones (--model): distilbert (DistilBERT-base-uncased, 66M, default) or deberta
(DeBERTa-v3-base, 184M). Each backbone logs to its own file (03_distilbert.jsonl,
03_deberta.jsonl) and its run names start with its alias.

Modes (--mode)
  lora  LoRA adapters of rank r on the attention q and v matrices + a trainable head
  full  every weight is trained (full fine-tuning)
  head  encoder frozen, only the classification head is trained (linear-probe style)
The head is the model's own: DistilBERT pre_classifier (768x768) + classifier,
DeBERTa pooler (768x768) + classifier. LoRA goes on the attention query and value matrices.

Loss: binary cross-entropy on the hard label (toxicity >= 0.5), or with --soft on
the annotator fraction itself (soft label). Same train subsets, dev and test as
the baselines, scored with common.evaluate.
Bias mitigation (--mitigate, SQ1): 'mask' replaces identity words with "person" in
train, dev, test and the templates; 'reweight' trains with common.bpsn_weights.
Every run also scores the counterfactual templates (common.cf_rows, split 'cf').
-> results/03_distilbert.jsonl, dev/test/cf scores in results/scores/

Run:  python -I code/03_distilbert.py --mode lora --r 8 --fracs 0.01 0.1
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import (IDENTITIES, bpsn_weights, cf_rows, evaluate, load, log_result,
                    mask_identities, subset)

BACKBONES = {  # alias: (Hugging Face id, LoRA target modules, head modules)
    "distilbert": ("distilbert/distilbert-base-uncased", ["q_lin", "v_lin"], ["pre_classifier", "classifier"]),
    "deberta": ("microsoft/deberta-v3-base", ["query_proj", "value_proj"], ["pooler", "classifier"]),
}


def batches(lengths, bs, rng):
    """Shuffled batches of similar length (less padding = faster)."""
    order = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(order), bs * 100):
        chunk = order[i:i + bs * 100]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out += [chunk[j:j + bs] for j in range(0, len(chunk), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def build(args):
    hf_id, targets, head = BACKBONES[args.model]
    # use_kernels=False: transformers 5 would otherwise fetch kernel code from the Hub
    # dtype=float32: the DeBERTa checkpoint is stored in fp16 and AdamW overflows in fp16
    model = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=1, use_kernels=False,
                                                               dtype=torch.float32)
    n_base = sum(p.numel() for p in model.parameters())
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.1,
                         target_modules=targets, modules_to_save=head, task_type="SEQ_CLS")
        model = get_peft_model(model, cfg)
    elif args.mode == "head":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(tuple(head))
    return model, n_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(BACKBONES), default="distilbert")
    ap.add_argument("--mode", choices=["lora", "full", "head"], default="lora")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.01, 0.1])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1,
                    help="split each batch into this many micro-batches (same result, less GPU memory)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--soft", action="store_true", help="train on the annotator fraction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mitigate", choices=["none", "mask", "reweight"], default="none")
    ap.add_argument("--limit_eval", type=int, default=None, help="smoke test: score fewer rows")
    args = ap.parse_args()
    lr = args.lr or {"lora": 5e-4, "full": 3e-5, "head": 1e-3}[args.mode]
    # Stop at the card's 8 GB: otherwise Windows quietly spills GPU memory into system RAM.
    torch.cuda.set_per_process_memory_fraction(0.95)

    tok = AutoTokenizer.from_pretrained(BACKBONES[args.model][0])
    cols = ["comment_text", *IDENTITIES]
    train = load("train", ["comment_text"])
    dev, test = load("dev", cols), load("test", cols)
    if args.limit_eval:
        dev, test = dev.iloc[:args.limit_eval], test.iloc[:args.limit_eval]
    cf = cf_rows()
    if args.mitigate == "mask":
        for d in (dev, test, cf):
            d["comment_text"] = mask_identities(d["comment_text"]).to_numpy()

    def encode(texts, chunk=100_000):
        """Token ids as int32 arrays (lists of Python ints need ~10x the memory at 100%)."""
        texts = texts.fillna("").tolist()
        out = []
        for i in range(0, len(texts), chunk):
            enc = tok(texts[i:i + chunk], truncation=True, max_length=args.max_len,
                      return_attention_mask=False)["input_ids"]
            out += [np.asarray(x, dtype=np.int32) for x in enc]
        return out

    def pad(seqs):
        x = np.full((len(seqs), max(len(s) for s in seqs)), tok.pad_token_id, dtype=np.int64)
        m = np.zeros_like(x)
        for i, s in enumerate(seqs):
            x[i, :len(s)], m[i, :len(s)] = s, 1
        return torch.from_numpy(x).cuda(), torch.from_numpy(m).cuda()

    def predict(model, ids, max_tokens=16384):
        """Batches of similar length, sized by a token budget (short comments -> big batches)."""
        model.eval()
        lens = np.array([len(x) for x in ids])
        order = np.argsort(lens)
        out = np.zeros(len(ids), dtype=np.float32)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            i = 0
            while i < len(order):
                n = max(1, max_tokens // int(lens[order[min(i + 1023, len(order) - 1)]]))
                b = order[i:i + min(n, 1024)]
                x, m = pad([ids[j] for j in b])
                out[b] = model(input_ids=x, attention_mask=m).logits.squeeze(-1).float().cpu().numpy()
                i += len(b)
        model.train()
        return out

    t0 = time.time()
    ids_dev, ids_te, ids_cf = encode(dev["comment_text"]), encode(test["comment_text"]), encode(cf["comment_text"])
    print(f"encoded dev+test in {time.time() - t0:.0f}s", flush=True)

    for frac in args.fracs:
        tr = subset(train, frac)
        weights = (bpsn_weights(tr["comment_text"], tr["y"]) if args.mitigate == "reweight"
                   else np.ones(len(tr), dtype=np.float32))
        if args.mitigate == "mask":
            tr = tr.assign(comment_text=mask_identities(tr["comment_text"]).to_numpy())
        ids_tr = encode(tr["comment_text"])
        lengths = np.array([len(x) for x in ids_tr])
        target = (tr["toxicity"] if args.soft else tr["y"]).to_numpy(np.float32)

        torch.manual_seed(args.seed)
        model, n_base = build(args)
        model.cuda().train()
        params = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in params)
        n_lora = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        rng = np.random.default_rng(args.seed)
        plan = [batches(lengths, args.bs, rng) for _ in range(args.epochs)]
        steps = sum(len(p) for p in plan)
        sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

        torch.cuda.reset_peak_memory_stats()
        t1, losses = time.time(), []
        for ep, epoch_batches in enumerate(plan):
            for step, b in enumerate(epoch_batches):
                loss = 0.0
                for mb in np.array_split(b, min(args.accum, len(b))):  # no empty micro-batch
                    x, m = pad([ids_tr[j] for j in mb])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lo = model(input_ids=x, attention_mask=m).logits
                    part = F.binary_cross_entropy_with_logits(lo.squeeze(-1).float(),
                                                              torch.from_numpy(target[mb]).cuda(),
                                                              weight=torch.from_numpy(weights[mb]).cuda())
                    (part * len(mb) / len(b)).backward()
                    loss += part.detach() * len(mb) / len(b)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
                losses.append(loss.item())
                if step % 1000 == 0:
                    print(f"  frac {frac} epoch {ep} step {step}/{len(epoch_batches)} "
                          f"loss {np.mean(losses[-1000:]):.4f} {time.time() - t1:.0f}s", flush=True)
        t_train = time.time() - t1

        t2 = time.time()
        s_dev, s_te, s_cf = predict(model, ids_dev), predict(model, ids_te), predict(model, ids_cf)
        t_eval = time.time() - t2
        k = min(20_000, len(tr))  # training-set score, to see the train-dev gap
        tr_eval = tr.iloc[:k]
        s_tr = predict(model, ids_tr[:k])
        name = args.mode + (f"_r{args.r}" if args.mode == "lora" else "") + ("_soft" if args.soft else "")
        mit = "" if args.mitigate == "none" else f"_{args.mitigate}"
        rec = {"run": f"{args.model}_{name}_f{frac:g}_s{args.seed}{mit}", "model": args.model,
               "mode": args.mode, "r": args.r if args.mode == "lora" else None, "soft": args.soft,
               "seed": args.seed, "mitigate": args.mitigate,
               "frac": frac, "n_train": len(tr), "epochs": args.epochs, "lr": lr, "bs": args.bs, "accum": args.accum,
               "max_len": args.max_len, "truncated_share": round(float(np.mean(lengths >= args.max_len)), 4),
               "n_base_params": n_base, "n_trainable": n_trainable, "n_lora_params": n_lora,
               "train_secs": round(t_train, 1), "train_per_sec": round(steps * args.bs / t_train, 1),
               "eval_secs": round(t_eval, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "final_train_loss": round(float(np.mean(losses[-500:])), 4),
               "train_auc": round(float(roc_auc_score(tr_eval["y"], s_tr)), 5)}
        rec |= evaluate(dev, s_dev, "dev_") | evaluate(test, s_te, "test_")
        if args.limit_eval:
            rec["run"] += "_SMOKE"
        log_result(f"03_{args.model}", rec,
                   scores={"id": pd.concat([dev["id"], test["id"], cf["id"]]).to_numpy(),
                           "split": ["dev"] * len(dev) + ["test"] * len(test) + ["cf"] * len(cf),
                           "score": np.concatenate([s_dev, s_te, s_cf])})
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

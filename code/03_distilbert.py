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
--aux adds 7 auxiliary outputs (toxicity fraction + the 6 subtype fractions, see AUX_COLS)
trained with BCE on the annotator fractions; only the main output is scored.
--targets all puts LoRA on every linear layer of the encoder, not only on q and v.
Bias mitigation (--mitigate, SQ1): 'mask' replaces identity words with "person" in
train, dev, test and the templates; 'reweight' trains with common.bpsn_weights;
'idweight' uses the identity label columns (Kaggle-kernel weights, see id_weights);
'harmlessid' doubles only the harmless identity comments (common.harmless_identity_rows).
--augment FILE appends generated rows; --aug_tag names them in the run name (default 'aug').
--score_extra FILE also scores the 'original' and 'text' columns of a CSV (paraphrase check).
--suffix adds a tag to the run name (the paraphrase experiment uses _px; see 11_paraphrase_runs.sh).
Every run also scores the counterfactual templates (common.cf_rows, split 'cf').
Teacher-student (knowledge distillation, SQ3):
  --save_train_scores  after training, also score every train comment (the teacher's
                       soft labels) -> results/teacher/<run>_train.parquet (id, logit)
  --teacher FILE       train on the teacher's probability sigmoid(logit) instead of the label
  --keep_true F        ... but keep the true label for the nested subset frac F (the rows a
                       teacher trained on F saw): semi-supervised self-training with F labels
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

from common import (EVAL_IDENTITIES, IDENTITIES, RESULTS, bpsn_weights, cf_rows, evaluate,
                    harmless_identity_rows, load, log_result, mask_identities, subset)

BACKBONES = {  # alias: (Hugging Face id, LoRA target modules, head modules)
    "distilbert": ("distilbert/distilbert-base-uncased", ["q_lin", "v_lin"], ["pre_classifier", "classifier"]),
    "deberta": ("microsoft/deberta-v3-base", ["query_proj", "value_proj"], ["pooler", "classifier"]),
}
# --targets all: every linear layer inside the encoder blocks (regex on module names)
ALL_LINEAR = {
    "distilbert": r".*transformer\.layer\.\d+\..*(q_lin|k_lin|v_lin|out_lin|lin1|lin2)$",
    "deberta": r".*encoder\.layer\.\d+\..*(query_proj|key_proj|value_proj|dense)$",
}
AUX_COLS = ["toxicity", "severe_toxicity", "obscene", "identity_attack", "insult", "threat",
            "sexual_explicit"]


def id_weights(df):
    """Kaggle-kernel style weights from the identity label columns (>= 0.5, missing = no):
    background negative 1, background positive 2, identity negative 3, identity positive 3.
    Identity comments count in the Subgroup and BPSN/BNSP AUCs, so they get more weight.
    Mean weight = 1."""
    m = (df[EVAL_IDENTITIES].fillna(0).to_numpy() >= 0.5).any(axis=1)
    y = df["y"].to_numpy().astype(bool)
    w = 1.0 + 2 * m + (y & ~m)
    return (w / w.mean()).astype(np.float32)


def harmless_id_weights(df):
    """Weight 2 for the harmless identity comments, 1 for every other row; mean weight = 1."""
    w = 1.0 + harmless_identity_rows(df)
    return (w / w.mean()).astype(np.float32)


def batches(lengths, bs, rng):
    """Shuffled batches of similar length (less padding = faster)."""
    order = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(order), bs * 100):
        chunk = order[i:i + bs * 100]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out += [chunk[j:j + bs] for j in range(0, len(chunk), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def ram_guard(limit, every=15):
    """Stop the run cleanly (KeyboardInterrupt in the main thread) when system RAM use stays
    above limit percent for two checks in a row, before Windows runs out of memory."""
    if not limit:
        return
    import _thread, os, threading
    import psutil

    def watch():
        high = 0
        while True:
            time.sleep(every)
            pct = psutil.virtual_memory().percent
            high = high + 1 if pct > limit else 0
            if high >= 2:
                print(f"RAM GUARD: system RAM {pct:.0f}% > {limit:.0f}%, stopping the run", flush=True)
                _thread.interrupt_main()
                time.sleep(60)
                os._exit(3)  # main thread did not stop within a minute

    threading.Thread(target=watch, daemon=True).start()


def build(args):
    hf_id, targets, head = BACKBONES[args.model]
    # use_kernels=False: transformers 5 would otherwise fetch kernel code from the Hub
    # dtype=float32: the DeBERTa checkpoint is stored in fp16 and AdamW overflows in fp16
    n_out = 1 + len(AUX_COLS) if args.aux else 1
    model = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=n_out, use_kernels=False,
                                                               dtype=torch.float32)
    n_base = sum(p.numel() for p in model.parameters())
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model
        if args.targets == "all":
            targets = ALL_LINEAR[args.model]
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
    ap.add_argument("--augment", default=None,
                    help="CSV of generated labeled comments; append these rows to each selected train subset")
    ap.add_argument("--aug_tag", default="aug",
                    help="name of the --augment rows in the run name: _<tag><n rows>")
    ap.add_argument("--score_extra", default=None,
                    help="CSV with 'original' and 'text' columns; score both after training")
    ap.add_argument("--suffix", default="",
                    help="appended to the run name, e.g. _px, so reruns do not overwrite earlier score files")
    ap.add_argument("--soft", action="store_true", help="train on the annotator fraction")
    ap.add_argument("--aux", action="store_true", help="add the 7 auxiliary fraction outputs")
    ap.add_argument("--aux_w", type=float, default=1.0, help="weight of the mean auxiliary loss")
    ap.add_argument("--targets", choices=["qv", "all"], default="qv",
                    help="LoRA on the attention q and v matrices, or on every encoder linear layer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mitigate", choices=["none", "mask", "reweight", "idweight", "harmlessid"],
                    default="none")
    ap.add_argument("--max_ram", type=float, default=90.0,
                    help="stop the run when system RAM use stays above this percent (0 = off)")
    ap.add_argument("--keep_awake", action="store_true",
                    help="on Windows, prevent system sleep for the duration of this training process")
    ap.add_argument("--save_train_scores", action="store_true",
                    help="score the whole train set after training (teacher for distillation)")
    ap.add_argument("--teacher", default=None, help="parquet of teacher logits (id, logit)")
    ap.add_argument("--teacher_tag", default="kd", help="short name of the teacher for the run name")
    ap.add_argument("--keep_true", type=float, default=0.0,
                    help="with --teacher: keep the true label on the nested subset of this fraction")
    ap.add_argument("--limit_eval", type=int, default=None, help="smoke test: score fewer rows")
    args = ap.parse_args()
    if args.keep_awake and sys.platform == "win32":
        import atexit
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        set_state = kernel32.SetThreadExecutionState
        set_state.argtypes = [ctypes.c_uint]
        set_state.restype = ctypes.c_uint
        if not set_state(0x80000002):  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
            raise ctypes.WinError(ctypes.get_last_error())
        atexit.register(set_state, 0x80000000)  # restore normal execution state
        print("system sleep prevented until this run exits", flush=True)
    ram_guard(args.max_ram)
    lr = args.lr or {"lora": 5e-4, "full": 3e-5, "head": 1e-3}[args.mode]
    # Stop at the card's 8 GB: otherwise Windows quietly spills GPU memory into system RAM.
    torch.cuda.set_per_process_memory_fraction(0.95)

    tok = AutoTokenizer.from_pretrained(BACKBONES[args.model][0])
    cols = ["comment_text", *IDENTITIES]
    train = load("train", ["comment_text"]
                 + (AUX_COLS if args.aux else []) + (EVAL_IDENTITIES if args.mitigate == "idweight" else [])
                 + (IDENTITIES if args.mitigate == "harmlessid" else []))
    dev, test = load("dev", cols), load("test", cols)
    train_len_ref = range(len(train))  # len() of the full train set, after train is deleted
    if args.limit_eval:
        dev, test = dev.iloc[:args.limit_eval], test.iloc[:args.limit_eval]
    cf = cf_rows()
    if args.mitigate == "mask":
        for d in (dev, test, cf):
            d["comment_text"] = mask_identities(d["comment_text"]).to_numpy()

    def encode(texts, chunk=100_000):
        """Token ids as int32 arrays (lists of Python ints need ~10x the memory at 100%)."""
        out = []
        for i in range(0, len(texts), chunk):  # one chunk of Python strings at a time
            enc = tok(texts.iloc[i:i + chunk].fillna("").tolist(), truncation=True,
                      max_length=args.max_len, return_attention_mask=False)["input_ids"]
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
                out[b] = model(input_ids=x, attention_mask=m).logits[:, 0].float().cpu().numpy()
                i += len(b)
        model.train()
        return out

    t0 = time.time()
    ids_dev, ids_te, ids_cf = encode(dev["comment_text"]), encode(test["comment_text"]), encode(cf["comment_text"])
    print(f"encoded dev+test in {time.time() - t0:.0f}s", flush=True)

    dev, test, cf = (d.drop(columns="comment_text") for d in (dev, test, cf))  # tokens are enough now
    for k, frac in enumerate(args.fracs):
        tr = subset(train, frac)
        n_aug = 0
        if args.augment:
            aug = pd.read_csv(args.augment)
            required = {"text", "label", "group"}
            if not required.issubset(aug.columns):
                raise ValueError(f"augmentation CSV must include {sorted(required)}")
            n_aug = len(aug)
            aug_rows = pd.DataFrame({
                "id": -1_000_000_000 - np.arange(n_aug, dtype=np.int64),
                "comment_text": aug["text"].fillna("").astype(str),
                "toxicity": aug["label"].astype(np.float32),
                "y": aug["label"].astype(np.int8),
                "subset_rank": len(train) + np.arange(n_aug, dtype=np.int64),
            })
            # Synthetic examples only have a validated main toxicity label.
            # Keep them in the main task while masking their unavailable subtype losses.
            for col in AUX_COLS:
                aug_rows[col] = np.nan
            aug_identity = {
                "male": "male", "female": "female", "gay_lesbian": "homosexual_gay_or_lesbian",
                "christian": "christian", "jewish": "jewish", "muslim": "muslim",
                "black": "black", "white": "white", "mental_illness": "psychiatric_or_mental_illness",
            }
            for col in EVAL_IDENTITIES:
                aug_rows[col] = aug["group"].map(lambda g: float(aug_identity.get(g) == col)).astype(np.float32)
            if args.mitigate == "idweight":
                for col in EVAL_IDENTITIES:
                    if col not in aug_rows:
                        aug_rows[col] = 0.0
            tr = pd.concat([tr, aug_rows], ignore_index=True, sort=False)
        if args.save_train_scores:
            ids_all = encode(train["comment_text"])
            all_ids = train["id"].to_numpy()
        if k == len(args.fracs) - 1:
            del train  # last subset: the full table is not needed any more
        weights = (bpsn_weights(tr["comment_text"], tr["y"]) if args.mitigate == "reweight"
                   else id_weights(tr) if args.mitigate == "idweight"
                   else harmless_id_weights(tr) if args.mitigate == "harmlessid"
                   else np.ones(len(tr), dtype=np.float32))
        if args.mitigate == "harmlessid":
            print(f"harmlessid: {int((weights > weights.min()).sum())} rows weighted 2x", flush=True)
        aux_valid = tr[AUX_COLS].notna().all(axis=1).to_numpy(np.float32) if args.aux else None
        aux = tr[AUX_COLS].fillna(0).to_numpy(np.float32) if args.aux else None
        if args.mitigate == "mask":
            tr = tr.assign(comment_text=mask_identities(tr["comment_text"]).to_numpy())
        ids_tr = encode(tr["comment_text"])
        tr = tr.drop(columns="comment_text")
        lengths = np.array([len(x) for x in ids_tr])
        target = (tr["toxicity"] if args.soft else tr["y"]).to_numpy(np.float32)
        if args.teacher:  # teacher probability; true label only on the nested subset keep_true
            t = pd.read_parquet(args.teacher).set_index("id")["logit"]
            p_t = 1 / (1 + np.exp(-t.reindex(tr["id"]).to_numpy(np.float64)))
            assert not np.isnan(p_t).any(), "teacher has no score for some train rows"
            keep = (tr["subset_rank"] < args.keep_true * len(train_len_ref)).to_numpy() if args.keep_true else \
                np.zeros(len(tr), bool)
            target = np.where(keep, tr["y"].to_numpy(np.float32), p_t).astype(np.float32)
            print(f"teacher targets: {len(tr)} rows, true label kept on {keep.sum()}, "
                  f"mean target {target.mean():.4f} (true toxic share {tr['y'].mean():.4f})", flush=True)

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
                    lo = lo.float()
                    part = F.binary_cross_entropy_with_logits(lo[:, 0], torch.from_numpy(target[mb]).cuda(),
                                                              weight=torch.from_numpy(weights[mb]).cuda())
                    if args.aux:  # mean BCE over the 7 fraction outputs, same sample weights
                        a = F.binary_cross_entropy_with_logits(lo[:, 1:], torch.from_numpy(aux[mb]).cuda(),
                                                               reduction="none").mean(1)
                        valid = torch.from_numpy(aux_valid[mb]).cuda()
                        aw = torch.from_numpy(weights[mb]).cuda() * valid
                        aux_loss = (a * aw).sum() / aw.sum().clamp_min(1.0)
                        part = part + args.aux_w * aux_loss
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
        name = (args.mode + (f"_r{args.r}" if args.mode == "lora" else "")
                + (f"_{args.teacher_tag}" + (f"_keep{args.keep_true:g}" if args.keep_true else "")
                   if args.teacher else "")
                + ("_all" if args.mode == "lora" and args.targets == "all" else "")
                + ("_soft" if args.soft else "") + ("_aux" if args.aux else "")
                + (f"_{args.aug_tag}{n_aug}" if n_aug else "")
                + (f"_lr{args.lr:g}" if args.lr else ""))
        mit = "" if args.mitigate == "none" else f"_{args.mitigate}"
        rec = {"run": f"{args.model}_{name}_f{frac:g}_s{args.seed}{mit}{args.suffix}", "model": args.model,
               "mode": args.mode, "r": args.r if args.mode == "lora" else None, "soft": args.soft,
               "aux": args.aux, "aux_w": args.aux_w if args.aux else None,
               "targets": args.targets if args.mode == "lora" else None,
               "seed": args.seed, "mitigate": args.mitigate,
               "augmentation": Path(args.augment).name if args.augment else None, "n_augmented": n_aug,
               "teacher": args.teacher and Path(args.teacher).name, "keep_true": args.keep_true,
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
        if args.score_extra:  # e.g. originals vs their paraphrases, scored by this model
            ex = pd.read_csv(args.score_extra)
            out = ex[[c for c in ("id", "status") if c in ex]].copy()
            for col in ("original", "text"):
                out[f"{col}_logit"] = predict(model, encode(ex[col].astype(str)))
            # not in results/scores/: 06_counterfactual.py reads every file there as a run
            path = RESULTS / "paraphrase" / f"{rec['run']}_extra_{Path(args.score_extra).stem}.parquet"
            path.parent.mkdir(exist_ok=True)
            out.to_parquet(path, index=False)
            print(f"scored {len(ex)} extra rows -> {path.name}; mean logit original "
                  f"{out['original_logit'].mean():.3f}, text {out['text_logit'].mean():.3f}", flush=True)
        if args.save_train_scores:  # the teacher's logits on every train comment
            t3 = time.time()
            s_all = predict(model, ids_all)
            out = Path(__file__).resolve().parents[1] / "results" / "teacher"
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"id": all_ids, "logit": s_all}).to_parquet(out / f"{rec['run']}_train.parquet")
            print(f"saved teacher scores for {len(s_all)} train rows in {time.time() - t3:.0f}s", flush=True)
            del ids_all
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Train a LoRA adapter on the accepted knowledge QA (plain PyTorch + PEFT).

Data: data/generated/know_qa.jsonl, accepted items of chunks whose know_level is
1..--max-level (nested levels). Format: user = question, assistant = answer, with
the Qwen3 chat template in non-thinking mode. The loss is computed only on the
answer tokens (+ the end-of-turn token).

--augment: also trains on the rewordings in one or more paraphrase files, all EXCEPT
the first one of each item (that one is held out for evaluation).

After training it saves the adapter and prints, for a few training questions, the
answer of the base model (adapter disabled) and of the tuned model.

Usage (from experiments/, venv active, llama-server stopped so the GPU is free):
    python scripts/train_lora.py --base models/base/Qwen3-0.6B --max-level 3 \
        --out adapters/ww2/knowledge/smoke_0.6b_L3
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
END = "<|im_end|>"


def load_pairs(path, max_level):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not (1 <= r["know_level"] <= max_level):
                continue
            for it in r["items"]:
                if it.get("accepted"):
                    pairs.append((it["pregunta"].strip(), it["respuesta"].strip()))
    return pairs


def load_aug(paths, max_level):
    """Rewordings for augmentation: every reformulation EXCEPT the first one of each
    item (the first is reserved for the held-out evaluation)."""
    aug = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not (1 <= r["know_level"] <= max_level):
                    continue
                held = r["reformulaciones"][0].strip()
                for w in r["reformulaciones"][1:]:
                    if w.strip() != held:
                        aug.append((w.strip(), r["respuesta"].strip()))
    return aug


def prompt_text(tok, question):
    return tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def encode(tok, pairs, max_len):
    data, skipped = [], 0
    for q, a in pairs:
        p = tok(prompt_text(tok, q), add_special_tokens=False)["input_ids"]
        r = tok(a + END, add_special_tokens=False)["input_ids"]
        if len(p) + len(r) > max_len:
            skipped += 1
            continue
        data.append((p + r, [-100] * len(p) + r))
    return data, skipped


def batches(data, bs, pad_id, rng):
    idx = list(range(len(data)))
    rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [data[j] for j in idx[i:i + bs]]
        m = max(len(x[0]) for x in chunk)
        ids = torch.tensor([x[0] + [pad_id] * (m - len(x[0])) for x in chunk])
        lab = torch.tensor([x[1] + [-100] * (m - len(x[1])) for x in chunk])
        att = torch.tensor([[1] * len(x[0]) + [0] * (m - len(x[0])) for x in chunk])
        yield ids, att, lab


@torch.no_grad()
def answer(model, tok, question, device, max_new=80):
    enc = tok(prompt_text(tok, question), add_special_tokens=False, return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                         eos_token_id=tok.convert_tokens_to_ids(END),
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/base/Qwen3-0.6B")
    ap.add_argument("--data", default="data/generated/know_qa.jsonl")
    ap.add_argument("--max-level", type=int, default=3)
    ap.add_argument("--augment", nargs="+", default=None,
                    help="one or more paraphrase files (e.g. data/eval/paraphrases_verified.jsonl): "
                         "adds all rewordings except the first of each item")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=0, help="0 = 2 x rank")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=4)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"device={device} dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(args.base)
    pairs = load_pairs(args.data, args.max_level)
    n_orig = len(pairs)
    if args.augment:
        pairs = pairs + load_aug(args.augment, args.max_level)
        print(f"original pairs: {n_orig} | augmented with rewordings: {len(pairs) - n_orig}")
    data, skipped = encode(tok, pairs, args.max_len)
    n_resp = sum(sum(1 for t in x[1] if t != -100) for x in data)
    print(f"examples: {len(data)} (skipped {skipped} too long) | answer tokens: {n_resp}")
    print("--- first example, as the model sees it ---")
    print(tok.decode(data[0][0]))
    print("--- (loss only on the part after the assistant tag) ---")

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype).to(device)
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha or 2 * args.rank,
                     lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    steps = args.epochs * ((len(data) + args.batch_size - 1) // args.batch_size)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0, step, last = time.time(), 0, 0.0
    model.train()
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for ids, att, lab in batches(data, args.batch_size, pad, rng):
            ids, att, lab = ids.to(device), att.to(device), lab.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot += loss.item()
            n += 1
            step += 1
        last = tot / max(1, n)
        print(f"epoch {ep}/{args.epochs}  mean loss {last:.4f}  "
              f"({time.time() - t0:.0f} s elapsed)", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e6
    (out / "train_config.json").write_text(json.dumps({
        **vars(args), "n_examples": len(data), "n_original_pairs": n_orig,
        "answer_tokens": n_resp, "final_epoch_loss": last,
        "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    print(f"\nAdapter saved to {out} ({size:.1f} MB)")

    model.eval()
    print("\n=== training questions: expected vs base vs tuned (greedy) ===")
    for q, a in rng.sample(pairs, min(args.n_samples, len(pairs))):
        with model.disable_adapter():
            base_a = answer(model, tok, q, device)
        tuned_a = answer(model, tok, q, device)
        print(f"\nQ: {q}\n  expected: {a}\n  base:     {base_a}\n  tuned:    {tuned_a}")


if __name__ == "__main__":
    main()

"""Evaluate base or base+adapter with automatic scoring (no teacher needed).

Sets (dataset items are split by know_level: L1-3 = levels 1..3, L4 = level 4):
  orig_L1-3 / orig_L4   original training question      (memorisation)
  para_L1-3 / para_L4   first held-out reworded question (generalisation to rewording)
  general               general-knowledge controls        (damage to general competence)
  ww2_general           general WW2 controls              (damage to general WW2 knowledge)
For an adapter trained up to level 3, the L4 sets are facts it never saw.
An answer is correct if it contains the item's "clave" (alternatives separated by "|"),
compared without punctuation/case and on whole words. Greedy decoding.

Usage (from experiments/, venv active, GPU free):
    python scripts/eval_adapter.py --name base
    python scripts/eval_adapter.py --adapter adapters/ww2/knowledge/smoke_0.6b_L3_e6 --name e6
Output: data/eval/results/<name>.json (every answer) + summary table on screen.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

END = "<|im_end|>"


def norm(s):
    s = re.sub(r"[^\w\s]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


STOP = {"el", "la", "los", "las", "de", "del", "un", "una", "en", "a"}
MONTHS = {"enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
          "septiembre", "setiembre", "octubre", "noviembre", "diciembre"}


def core(clave, question):
    """Reduce the clave to its informative core (question=None: use it as written).
    - dates (a month name appears): the whole date, minus filler words at the edges;
    - otherwise, if it has numbers: the span from the first to the last number;
    - otherwise: drop filler words and words already in the question at the edges."""
    if question is None:
        return norm(clave)
    q = set(norm(question).split())
    toks = norm(clave).split()
    full = " ".join(toks)
    if any(t in MONTHS for t in toks):
        while toks and toks[0] in STOP:
            toks.pop(0)
        while toks and toks[-1] in STOP:
            toks.pop()
        return " ".join(toks) or full
    digit = [i for i, t in enumerate(toks) if any(ch.isdigit() for ch in t)]
    if digit:
        return " ".join(toks[digit[0]:digit[-1] + 1])
    while toks and (toks[0] in STOP or toks[0] in q):
        toks.pop(0)
    while toks and (toks[-1] in STOP or toks[-1] in q):
        toks.pop()
    return " ".join(toks) or full


def correct(answer, clave, question=None):
    """question given -> trim the clave (dataset items); None -> use clave as written."""
    a = f" {norm(answer)} "
    for alt in clave.split("|"):
        c = core(alt, question)
        if c and f" {c} " in a:
            return True
    return False


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/base/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None, help="omit to evaluate the base model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--paraphrases", nargs="+", default=["data/eval/paraphrases_verified.jsonl"])
    ap.add_argument("--sample-l4", type=int, default=400,
                    help="max level-4 items to evaluate (random, seed 0); 0 = all")
    ap.add_argument("--controls", default="data/eval/controls.jsonl")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    tasks = []  # (set, id, question, clave, trim_clave)
    items = [r for p in args.paraphrases for r in load_jsonl(p)]
    old = [r for r in items if r["know_level"] <= 3]
    new = [r for r in items if r["know_level"] > 3]
    if args.sample_l4 and len(new) > args.sample_l4:
        new = random.Random(0).sample(new, args.sample_l4)
    for grp, rows in (("L1-3", old), ("L4", new)):
        for r in rows:
            tasks.append((f"orig_{grp}", r["id"], r["pregunta"], r["clave"], True))
            tasks.append((f"para_{grp}", r["id"], r["reformulaciones"][0], r["clave"], True))
    for r in load_jsonl(args.controls):
        tasks.append((r["group"], r["id"], r["pregunta"], r["clave"], False))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = tok.convert_tokens_to_ids(END)

    prompts = [tok.apply_chat_template([{"role": "user", "content": t[2]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for t in tasks]
    answers = []
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i:i + args.batch_size], add_special_tokens=False,
                      return_tensors="pt", padding=True).to(device)
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 eos_token_id=eos, pad_token_id=pad)
            for row in out:
                answers.append(tok.decode(row[enc["input_ids"].shape[1]:],
                                          skip_special_tokens=True).strip())
            print(f"  generated {min(i + args.batch_size, len(prompts))}/{len(prompts)}",
                  flush=True)

    results, score = [], defaultdict(list)
    for (s, id_, q, clave, trim), a in zip(tasks, answers):
        ok = correct(a, clave, q if trim else None)
        score[s].append(ok)
        results.append({"set": s, "id": id_, "pregunta": q, "clave": clave,
                        "respuesta_modelo": a, "ok": ok})
    out_path = Path("data/eval/results") / f"{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"name": args.name, "adapter": args.adapter,
                                    "results": results}, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    print(f"\n=== {args.name} ===")
    for s in ["orig_L1-3", "para_L1-3", "orig_L4", "para_L4", "general", "ww2_general"]:
        if s in score:
            n, k = len(score[s]), sum(score[s])
            print(f"{s:<12} {k:>4}/{n:<4} {100 * k / n:5.1f} %")
    bad = [r for r in results if r["set"] == "general" and not r["ok"]]
    print(f"\ngeneral controls failed ({len(bad)}):")
    for r in bad[:12]:
        print(f"  {r['pregunta']} -> {r['respuesta_modelo'][:70]!r} (clave: {r['clave']})")
    print(f"\nAnswers saved in {out_path}")


if __name__ == "__main__":
    main()

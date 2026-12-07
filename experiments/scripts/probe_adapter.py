"""Compare base vs adapter on a list of questions (one per line in a text file)."""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

END = "<|im_end|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/base/Qwen3-0.6B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--max-new", type=int, default=80)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    qs = [l.strip() for l in open(args.questions, encoding="utf-8") if l.strip()]

    @torch.no_grad()
    def ask(q):
        text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, add_special_tokens=False, return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                             eos_token_id=tok.convert_tokens_to_ids(END),
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    for q in qs:
        with model.disable_adapter():
            b = ask(q)
        print(f"\nQ: {q}\n  base:  {b}\n  tuned: {ask(q)}")


if __name__ == "__main__":
    main()

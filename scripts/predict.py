import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import read_jsonl, write_jsonl, prompt_messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", default="data/test.jsonl")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", help="Omit for base model")
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-input-tokens", type=int, default=1024)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, device_map="auto")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    def rows():
        for row in read_jsonl(a.test, a.limit):
            text = tokenizer.apply_chat_template(prompt_messages(row), tokenize=False, add_generation_prompt=True)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) > a.max_input_tokens:
                head = min(256, a.max_input_tokens // 2)
                ids = ids[:head] + ids[-(a.max_input_tokens-head):]
            inputs = {"input_ids": torch.tensor([ids], device=model.device),
                      "attention_mask": torch.ones((1, len(ids)), dtype=torch.long, device=model.device)}
            with torch.inference_mode():
                out = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens, pad_token_id=tokenizer.eos_token_id)
            yield {"id": row["id"], "prediction": tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)}
    write_jsonl(a.output, rows())


if __name__ == "__main__":
    main()

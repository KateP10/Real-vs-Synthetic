"""LoRA SFT with identical real validation for both conditions."""
import argparse
import csv
import math
from pathlib import Path

from common import read_jsonl, prompt_messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--val", default="data/val.jsonl")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--max-length", type=int, default=1024)
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, TrainerCallback, set_seed
    from peft import LoraConfig, get_peft_model

    set_seed(a.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for training")
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))

    def encode(rows):
        out = []
        for row in rows:
            prefix = tokenizer.apply_chat_template(prompt_messages(row), tokenize=False, add_generation_prompt=True)
            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            response_ids = tokenizer(row["response"].strip() + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
            prompt_budget = a.max_length - min(128, len(response_ids))
            if len(prefix_ids) > prompt_budget:
                head = min(256, prompt_budget // 2)
                prefix_ids = prefix_ids[:head] + prefix_ids[-(prompt_budget-head):]
            prefix_len = len(prefix_ids)
            ids = prefix_ids + response_ids[:a.max_length-prefix_len]
            out.append({"input_ids": ids, "labels": [-100] * prefix_len + ids[prefix_len:]})
        return out

    train = encode(read_jsonl(a.data, a.limit))
    val = encode(read_jsonl(a.val, a.limit))
    print(f"Encoded train={len(train)} val={len(val)}", flush=True)
    if not train or not val:
        raise SystemExit("No usable train or validation examples")

    def collate(batch):
        n = max(len(x["input_ids"]) for x in batch)
        return {"input_ids": torch.tensor([x["input_ids"] + [tokenizer.pad_token_id] * (n-len(x["input_ids"])) for x in batch]),
                "attention_mask": torch.tensor([[1]*len(x["input_ids"]) + [0]*(n-len(x["input_ids"])) for x in batch]),
                "labels": torch.tensor([x["labels"] + [-100]*(n-len(x["labels"])) for x in batch])}

    steps_per_epoch = math.ceil(len(train) / (a.batch_size * a.grad_accum))
    half_epoch = max(1, steps_per_epoch // 2)
    output = Path(a.output); output.mkdir(parents=True, exist_ok=True)

    class CsvLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            with (output / "loss.csv").open("a", newline="") as f:
                writer = csv.writer(f)
                if f.tell() == 0: writer.writerow(["step", "epoch", "train_loss", "val_loss"])
                writer.writerow([state.global_step, state.epoch, logs.get("loss", ""), logs.get("eval_loss", "")])

    kwargs = dict(output_dir=str(output), per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=1,
                  gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, learning_rate=a.lr,
                  eval_strategy="steps", eval_steps=half_epoch, save_strategy="steps", save_steps=half_epoch,
                  logging_strategy="steps", logging_steps=max(1, half_epoch // 5), save_total_limit=2,
                  load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
                  bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
                  gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                  seed=a.seed, data_seed=a.seed, report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=TrainingArguments(**kwargs), train_dataset=train, eval_dataset=val,
                      data_collator=collate, callbacks=[CsvLog()])
    trainer.train()
    trainer.save_model(output / "best_adapter")
    tokenizer.save_pretrained(output / "best_adapter")
    print(trainer.evaluate())


if __name__ == "__main__":
    main()

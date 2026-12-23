"""LoRA-tune Qwen3-4B-Instruct on the prepared sessions and write a Q4_K_M GGUF: python train.py DATA.jsonl OUT_DIR [--smoke]

Loss counts only on what the 30B wrote (its messages and tool calls), never on the prompt or tool output.
"""
from unsloth import FastLanguageModel   # has to come before transformers
import json, random, shutil, sys, time
from pathlib import Path
import torch
from transformers import Trainer, TrainingArguments

data, out, smoke = sys.argv[1], Path(sys.argv[2]), "--smoke" in sys.argv
MAX = 8192
out.mkdir(parents=True, exist_ok=True)
model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-4B-Instruct-2507", max_seq_length=MAX, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=0,
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def encode(row):
    ids, labels = [], []
    for text, train in row["parts"]:
        t = tok(text, add_special_tokens=False)["input_ids"]; ids += t; labels += t if train else [-100] * len(t)
    return dict(input_ids=ids, labels=labels)


rows = [json.loads(ln) for ln in open(data)]
random.Random(0).shuffle(rows)
enc = [encode(r) for r in rows]
keep = [e for e in enc if len(e["input_ids"]) <= MAX]
held, train = keep[:24], keep[24:]
print(f"{len(rows)} sessions, {len(enc) - len(keep)} too long, {len(train)} to train on, {len(held)} held out; "
      f"{sum(len(e['input_ids']) for e in train):,} tokens, {sum(x != -100 for e in train for x in e['labels']):,} of them trained on", flush=True)
print("trained-on text of one session:\n" + tok.decode([x for x in train[0]["labels"] if x != -100])[:1500], flush=True)


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch); pad = lambda x, v: x + [v] * (n - len(x))
    return dict(input_ids=torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]), labels=torch.tensor([pad(b["labels"], -100) for b in batch]),
                attention_mask=torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]))


args = TrainingArguments(str(out / "ckpt"), per_device_train_batch_size=1, gradient_accumulation_steps=4, per_device_eval_batch_size=1, num_train_epochs=3,
                         max_steps=2 if smoke else -1, learning_rate=1e-4, warmup_steps=10, lr_scheduler_type="cosine", weight_decay=0.01, optim="adamw_8bit",
                         fp16=True, logging_steps=10, eval_strategy="no" if smoke else "epoch", save_strategy="no" if smoke else "epoch",
                         load_best_model_at_end=not smoke, metric_for_best_model="eval_loss", greater_is_better=False, prediction_loss_only=True,
                         remove_unused_columns=False, report_to="none", seed=0)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=held, data_collator=collate)
t0 = time.time()
if not smoke: print("before:", trainer.evaluate(), flush=True)
trainer.train()
print(f"trained in {(time.time() - t0) / 60:.0f} min", flush=True)
if not smoke:
    print("kept checkpoint:", trainer.state.best_model_checkpoint, trainer.state.best_metric, flush=True)
    (out / "log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
model.save_pretrained(str(out / "lora")); tok.save_pretrained(str(out / "lora"))
work = Path("/tmp/gguf"); shutil.rmtree(work, ignore_errors=True)
model.save_pretrained_gguf(str(work), tok, quantization_method="q4_k_m")
found = [p for d in Path("/tmp").glob("gguf*") for p in d.rglob("*.gguf") if "Q4_K_M" in p.name.upper()] or [p for p in Path(".").rglob("*.gguf") if "Q4_K_M" in p.name.upper()]
print("gguf:", found, flush=True)
shutil.move(str(found[0]), str(out / "model.gguf"))

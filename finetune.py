"""
finetune.py
QLoRA fine-tuning of Phi-3.5 Mini on automotive dataset
Includes DLT log → DTC extraction training
"""

import os
import torch
import wandb
import math
from datetime import datetime
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    EarlyStoppingCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
    PeftModel
)
from trl import SFTTrainer


# ─────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────

BASE_MODEL     = os.getenv(
    "BASE_MODEL",
    "microsoft/Phi-3.5-mini-instruct"
)
DATASET_DIR    = "./dataset"
OUTPUT_DIR     = "./output/finetuned"
FINAL_MODEL    = "./output/final_model"
WANDB_PROJECT  = os.getenv("WANDB_PROJECT", "automotive-slm")

MAX_SEQ_LENGTH    = 2048
BATCH_SIZE        = 2
GRAD_ACCUMULATION = 8
EPOCHS            = 3
LEARNING_RATE     = 2e-4
WARMUP_RATIO      = 0.03
WEIGHT_DECAY      = 0.001

LORA_R         = 32
LORA_ALPHA     = 64
LORA_DROPOUT   = 0.05
LORA_TARGETS   = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]


# ─────────────────────────────────────────────────
# FUNCTIONS
# ─────────────────────────────────────────────────

def load_model_and_tokenizer():
    print(f"📥 Loading: {BASE_MODEL}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
    model.config.use_cache = False

    total = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {total/1e9:.1f}B")

    return model, tokenizer


def apply_lora(model):
    print(f"\n🔧 Applying QLoRA (rank={LORA_R})")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        target_modules=LORA_TARGETS,
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    total = sum(p.numel() for p in model.parameters())

    print(f"   Trainable: {trainable:,} "
          f"({100*trainable/total:.3f}%)")

    return model


def train(model, tokenizer):
    print(f"\n📊 Loading dataset from {DATASET_DIR}")
    dataset = load_from_disk(DATASET_DIR)
    print(f"   Train : {len(dataset['train'])}")
    print(f"   Val   : {len(dataset['validation'])}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit",
        fp16=True,
        gradient_checkpointing=True,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=10,
        report_to="wandb",
        run_name=f"automotive-{datetime.now().strftime('%Y%m%d')}",
        dataloader_num_workers=4,
        group_by_length=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=True,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=3
        )]
    )

    print(f"\n🚀 Training started...")
    result = trainer.train()

    trainer.save_model(OUTPUT_DIR)

    print(f"\n✅ Training complete!")
    print(f"   Loss    : {result.training_loss:.4f}")
    print(f"   Time    : {result.metrics['train_runtime']:.0f}s")

    eval_result = trainer.evaluate(dataset["test"])
    perplexity  = math.exp(eval_result["eval_loss"])
    print(f"\n📊 Test Results:")
    print(f"   Eval Loss  : {eval_result['eval_loss']:.4f}")
    print(f"   Perplexity : {perplexity:.2f}")

    return trainer


def merge_model():
    print(f"\n🔀 Merging LoRA weights...")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    peft_model  = PeftModel.from_pretrained(
        base_model, OUTPUT_DIR
    )
    merged      = peft_model.merge_and_unload()

    os.makedirs(FINAL_MODEL, exist_ok=True)
    merged.save_pretrained(
        FINAL_MODEL, safe_serialization=True
    )
    tokenizer.save_pretrained(FINAL_MODEL)

    size = sum(
        os.path.getsize(os.path.join(FINAL_MODEL, f))
        for f in os.listdir(FINAL_MODEL)
        if os.path.isfile(os.path.join(FINAL_MODEL, f))
    ) / (1024**3)

    print(f"✅ Merged model saved: {FINAL_MODEL}")
    print(f"   Size: {size:.1f}GB")


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  AUTOMOTIVE SLM FINE-TUNING")
    print(f"  Model: {BASE_MODEL}")
    print("  Focus: DLT log → DTC extraction + diagnostics")
    print("=" * 50)

    wandb.init(
        project=WANDB_PROJECT,
        name=f"automotive-{datetime.now().strftime('%Y%m%d-%H%M')}"
    )

    model, tokenizer = load_model_and_tokenizer()
    model = apply_lora(model)
    train(model, tokenizer)
    merge_model()

    wandb.finish()

    print("\n✅ Fine-tuning pipeline complete!")
    print(f"   Final model: {FINAL_MODEL}")
    print(f"   Next steps:")
    print(f"     1. Convert: bash convert_to_gguf.sh")
    print(f"     2. Import:  ollama create autodiag -f Modelfile")
    print(f"     3. Run:     python simulate_real.py --model autodiag")


if __name__ == "__main__":
    main()

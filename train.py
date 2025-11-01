import os
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,  #Tokenizing Model
    AutoModelForQuestionAnswering, #Model for QA
    TrainingArguments, 
    Trainer,
    default_data_collator,
)
import torch
import multiprocessing

# --- Configuration ---
MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
LOCAL_DATA_FILE = os.path.join("data", "train.json")
OUTPUT_DIR = "./my-legal-model"

# --- Load Dataset ---
def load_and_prepare_dataset(data_path, tokenizer):
    print(f"📂 Loading local dataset from: {data_path}")

    raw_dataset = load_dataset("json", data_files=data_path, field="data")
    train_test_split = raw_dataset["train"].train_test_split(test_size=0.05, seed=42)
    dataset = DatasetDict({
        "train": train_test_split["train"],
        "validation": train_test_split["test"]
    })
    print("✅ Dataset loaded successfully")

    # --- Preprocessing function (nested so it can use the tokenizer) ---

    #DATASET CLEANING/PREPROCESSING/ PRE-TRAINING PHASE
    def preprocess_function(examples):
        contexts = []
        questions = []
        answers = []

        for entry in examples["paragraphs"]:
            for para in entry:
                context = para["context"]
                for qa in para["qas"]:
                    questions.append(qa["question"].strip())
                    contexts.append(context)

                    # ✅ Handle multiple answer formats safely
                    if qa.get("answers") and len(qa["answers"]) > 0:
                        ans0 = qa["answers"][0]
                        # text may be a list or a string
                        txt = ans0.get("text", "")
                        if isinstance(txt, list):
                            txt0 = txt[0] if len(txt) > 0 else ""
                        else:
                            txt0 = txt or ""

                        # answer_start may be a list or an int
                        start = ans0.get("answer_start", None)
                        if isinstance(start, list):
                            start0 = start[0] if len(start) > 0 else None
                        else:
                            start0 = start

                        if txt0 and start0 is not None:
                            answers.append({"text": [txt0], "answer_start": [start0]})
                        else:
                            # treat as unanswerable if start missing or text empty
                            answers.append({"text": [], "answer_start": []})
                    else:
                        answers.append({"text": [], "answer_start": []})

        # Tokenize context-question pairs
        tokenized = tokenizer(
            questions,
            contexts,
            truncation="only_second",
            max_length=512,
            stride=128,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        sample_mapping = tokenized.pop("overflow_to_sample_mapping")
        offset_mapping = tokenized.pop("offset_mapping")

        start_positions, end_positions = [], []

        for i, offsets in enumerate(offset_mapping):
            input_ids = tokenized["input_ids"][i]
            cls_index = input_ids.index(tokenizer.cls_token_id)
            sequence_ids = tokenized.sequence_ids(i)
            sample_index = sample_mapping[i]
            answer = answers[sample_index]

            if len(answer["text"]) == 0:
                start_positions.append(cls_index)
                end_positions.append(cls_index)
            else:
                start_char = answer["answer_start"][0]
                end_char = start_char + len(answer["text"][0])

                token_start_index = 0
                while sequence_ids[token_start_index] != 1:
                    token_start_index += 1
                token_end_index = len(input_ids) - 1
                while sequence_ids[token_end_index] != 1:
                    token_end_index -= 1

                if not (offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char):
                    start_positions.append(cls_index)
                    end_positions.append(cls_index)
                else:
                    while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                        token_start_index += 1
                    start_positions.append(token_start_index - 1)

                    while offsets[token_end_index][1] >= end_char:
                        token_end_index -= 1
                    end_positions.append(token_end_index + 1)

        tokenized["start_positions"] = start_positions
        tokenized["end_positions"] = end_positions
        return tokenized


    print("� Tokenizing dataset... please wait")

    # Use all available CPU cores safely (but be prepared to fall back)
    num_proc = min(4, multiprocessing.cpu_count())

    try:
        tokenized_datasets = dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=dataset["train"].column_names,
            num_proc=num_proc,
            desc="Tokenizing CUAD data",
        )
        print("✅ Tokenization complete (multiprocessing)")
        return tokenized_datasets
    except (RuntimeError, MemoryError, OSError) as e:
        # Common failure mode: subprocess died due to memory allocation or fork issues.
        print(f"[WARN] Multiprocessing tokenization failed: {e!r}")
        print("[INFO] Retrying tokenization in single-process mode (safe fallback)...")

        # Retry without multiprocessing and with a smaller batch size to reduce memory pressure.
        tokenized_datasets = dataset.map(
            preprocess_function,
            batched=True,
            batch_size=64,
            remove_columns=dataset["train"].column_names,
            num_proc=None,
            desc="Tokenizing CUAD data (single-process)",
        )
        print("✅ Tokenization complete (single-process)")
        return tokenized_datasets

# --- Training ---

#ACTUAL FINE TUNING
def main():
    if not os.path.exists(LOCAL_DATA_FILE):
        print("[❌] 'data/train.json' not found.")
        return

    print(f"🚀 Loading base model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

    tokenized_datasets = load_and_prepare_dataset(LOCAL_DATA_FILE, tokenizer)
    train_dataset = tokenized_datasets["train"]
    eval_dataset = tokenized_datasets["validation"]

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="steps",
        eval_steps=200,
        logging_steps=200,
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=1,
        weight_decay=0.01,
        save_total_limit=1,
        push_to_hub=False,
        fp16=torch.cuda.is_available(),  # ✅ enable FP16 if GPU supports it
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )

    print("🏁 Starting fine-tuning...")
    trainer.train()

    print("💾 Saving model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("✅ Model saved at:", OUTPUT_DIR)

if __name__ == "__main__":
    main()

"""Shared model loading and inference utilities."""

import gc
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch

from tqdm.auto import tqdm
from transformers import (
    AutoProcessor,
    Gemma3ForConditionalGeneration
)

from src.answers import extract_answer, parse_answer


MODEL_IDS = {
    "gemma": "google/gemma-3-4b-it",
    "mamaylm": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
}

MODEL_REVISIONS = {
    "gemma": "093f9f388b31de276ce2de164bdc2081324b9767",
    "mamaylm": "d412311be458242624cf1206c0679fa2fd0defdb"
}

MODEL_DTYPE = torch.float32
ATTENTION_IMPLEMENTATION = "eager"
DEVICE_MAP = "balanced"

MAX_MEMORY = {
    0: "12GiB",
    1: "12GiB"
}


def synchronize_gpus():
    """Synchronize all CUDA devices."""

    for device_id in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device_id)


def clear_gpu_memory():
    """Release unused objects and CUDA cache."""

    gc.collect()
    torch.cuda.empty_cache()


def get_gpu_memory():
    """Report current and peak GPU memory usage."""

    rows = []

    for device_id in range(torch.cuda.device_count()):

        free_memory, total_memory = (
            torch.cuda.mem_get_info(device_id)
        )

        rows.append({
            "device": device_id,
            "name": torch.cuda.get_device_name(device_id),
            "total_gib": total_memory / 1024**3,
            "free_gib": free_memory / 1024**3,
            "allocated_gib": (
                torch.cuda.memory_allocated(device_id)
                / 1024**3
            ),
            "reserved_gib": (
                torch.cuda.memory_reserved(device_id)
                / 1024**3
            ),
            "peak_allocated_gib": (
                torch.cuda.max_memory_allocated(device_id)
                / 1024**3
            )
        })

    return pd.DataFrame(rows).round(3)


def verify_gpu_availability():
    """Prevent loading a model into occupied GPU memory."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if torch.cuda.device_count() < 2:
        raise RuntimeError("Two CUDA devices are required.")

    clear_gpu_memory()

    for device_id in range(torch.cuda.device_count()):

        allocated_gib = (
            torch.cuda.memory_allocated(device_id)
            / 1024**3
        )

        if allocated_gib >= 1.0:
            raise RuntimeError(
                f"GPU {device_id} already contains "
                f"{allocated_gib:.2f} GiB of allocated memory."
            )


def load_model(model_key, hf_token):
    """Load a pinned Gemma-based checkpoint."""

    if model_key not in MODEL_IDS:
        raise ValueError(f"Unknown model: {model_key}")

    verify_gpu_availability()

    for device_id in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device_id)

    model_id = MODEL_IDS[model_key]
    revision = MODEL_REVISIONS[model_key]

    print("Loading model:", model_id)
    print("Revision:", revision)
    print("Precision:", MODEL_DTYPE)

    start_time = time.perf_counter()

    common_kwargs = {
        "revision": revision,
        "token": hf_token,
        "trust_remote_code": False
    }

    processor = AutoProcessor.from_pretrained(
        model_id,
        **common_kwargs
    )

    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_id,
        dtype=MODEL_DTYPE,
        device_map=DEVICE_MAP,
        max_memory=MAX_MEMORY,
        attn_implementation=ATTENTION_IMPLEMENTATION,
        low_cpu_mem_usage=True,
        **common_kwargs
    )

    model.eval()
    model.requires_grad_(False)

    synchronize_gpus()

    device_map = getattr(model, "hf_device_map", {})

    if not device_map:
        raise RuntimeError("Model device map is unavailable.")

    if any(
        str(device) in {"cpu", "disk", "meta"}
        for device in device_map.values()
    ):
        raise RuntimeError("Unexpected model offloading.")

    metadata = {
        "model_key": model_key,
        "model_id": model_id,
        "revision": revision,
        "architecture": model.__class__.__name__,
        "dtype": str(model.dtype),
        "parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "input_device": str(
            model.get_input_embeddings().weight.device
        ),
        "loading_seconds": round(
            time.perf_counter() - start_time, 3
        ),
        "device_map": {
            key: str(value)
            for key, value in device_map.items()
        }
    }

    print("Model loaded successfully.")

    return model, processor, metadata


def prepare_model_inputs(model, processor, prompt):
    """Apply the compatible Gemma chat format."""

    tokenizer = getattr(
        processor, "tokenizer", processor
    )

    if getattr(processor, "chat_template", None):

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

    else:

        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        if getattr(tokenizer, "chat_template", None):

            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                use_default_system_prompt=False
            )

        else:

            formatted_prompt = (
                f"{tokenizer.bos_token}"
                f"<start_of_turn>user\n"
                f"{prompt.strip()}<end_of_turn>\n"
                f"<start_of_turn>model\n"
            )

        inputs = tokenizer(
            formatted_prompt,
            add_special_tokens=False,
            return_tensors="pt"
        )

    input_device = (
        model.get_input_embeddings().weight.device
    )

    return inputs.to(input_device)


@torch.inference_mode()
def verify_finite_logits(model, processor, prompt):
    """Check numerical stability on a single prompt."""

    inputs = prepare_model_inputs(
        model, processor, prompt
    )

    outputs = model(
        **inputs,
        use_cache=False
    )

    finite = torch.isfinite(
        outputs.logits[:, -1, :]
    ).all().item()

    if not finite:
        raise RuntimeError("Non-finite model logits detected.")

    return bool(finite)


@torch.inference_mode()
def generate_answer(
    model,
    processor,
    prompt,
    generation_config
):
    """Generate a response and extract its final answer."""

    config = generation_config.copy()

    inputs = prepare_model_inputs(
        model, processor, prompt
    )

    input_tokens = inputs["input_ids"].shape[-1]

    synchronize_gpus()
    start_time = time.perf_counter()

    generated_ids = model.generate(
        **inputs,
        **config,
        use_cache=True,
        return_dict_in_generate=False
    )

    synchronize_gpus()

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    new_token_ids = generated_ids[
        0, input_tokens:
    ]

    generated_tokens = len(new_token_ids)

    raw_output = processor.decode(
        new_token_ids.detach().cpu().tolist(),
        skip_special_tokens=True
    ).strip()

    eos_ids = model.generation_config.eos_token_id

    if eos_ids is None:
        eos_ids = []
    elif isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    ended_with_eos = (
        generated_tokens > 0
        and new_token_ids[-1].item() in eos_ids
    )

    hit_token_limit = (
        generated_tokens >= config["max_new_tokens"]
        and not ended_with_eos
    )

    return {
        "raw_output": raw_output,
        "extracted_answer": extract_answer(raw_output),
        "prediction": parse_answer(raw_output),
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "latency_seconds": round(elapsed_seconds, 4),
        "tokens_per_second": (
            round(generated_tokens / elapsed_seconds, 2)
            if elapsed_seconds > 0
            else 0.0
        ),
        "ended_with_eos": bool(ended_with_eos),
        "hit_token_limit": bool(hit_token_limit)
    }


def atomic_write_json(path, content):
    """Write a JSON artifact atomically."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    temporary_path.replace(path)


def run_inference(
    model_key,
    experiment_id,
    prompt_records,
    generation_config,
    private_dir,
    hf_token,
    run_metadata,
    checkpoint_every=1
):
    """Execute prompt-based inference with verified checkpoints."""

    if list(prompt_records.columns) != ["id", "prompt"]:
        raise ValueError(
            "Expected exactly two columns: id and prompt."
        )

    if prompt_records.empty:
        raise ValueError("Prompt records must not be empty.")

    if not prompt_records["id"].is_unique:
        raise ValueError("Duplicate inference identifiers.")

    if checkpoint_every < 1:
        raise ValueError("Invalid checkpoint interval.")

    if not prompt_records["prompt"].map(
        lambda value: isinstance(value, str)
        and bool(value.strip())
    ).all():
        raise ValueError("Invalid inference prompt.")

    expected_ids = prompt_records["id"].tolist()

    prompt_fingerprint = hashlib.sha256(
        prompt_records.to_json(
            orient="records",
            force_ascii=False
        ).encode("utf-8")
    ).hexdigest()

    run_config = {
        "experiment_id": experiment_id,
        "model_key": model_key,
        "model_id": MODEL_IDS[model_key],
        "model_revision": MODEL_REVISIONS[model_key],
        "generation_config": generation_config.copy(),
        "dtype": str(MODEL_DTYPE),
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "device_map": DEVICE_MAP,
        "max_memory": {
            str(key): value
            for key, value in MAX_MEMORY.items()
        },
        "prompt_sha256": prompt_fingerprint,
        "expected_samples": len(prompt_records),
        "metadata": run_metadata
    }

    run_config = json.loads(json.dumps(run_config))

    checkpoint_path = (
        Path(private_dir)
        / experiment_id
        / "inference_checkpoint.json"
    )

    if checkpoint_path.exists():

        with open(
            checkpoint_path,
            encoding="utf-8"
        ) as file:
            checkpoint = json.load(file)

        if checkpoint["run_config"] != run_config:
            raise ValueError(
                "Checkpoint configuration mismatch."
            )

        records = checkpoint["records"]

        print(
            f"Resuming {experiment_id}: "
            f"{len(records)}/{len(expected_ids)}"
        )

    else:

        records = []

        checkpoint = {
            "run_config": run_config,
            "model_metadata": None,
            "generation_defaults": None,
            "records": records
        }

    completed_ids = [
        record["id"]
        for record in records
    ]

    if completed_ids != expected_ids[:len(records)]:
        raise ValueError("Checkpoint identifier mismatch.")

    if len(records) == len(expected_ids):

        print("Experiment already completed.")

        return pd.DataFrame(records), checkpoint

    model = None
    processor = None

    try:

        model, processor, metadata = load_model(
            model_key,
            hf_token
        )

        checkpoint["model_metadata"] = metadata

        checkpoint["generation_defaults"] = json.loads(
            model.generation_config.to_json_string()
        )

        atomic_write_json(
            checkpoint_path,
            checkpoint
        )

        remaining = prompt_records.iloc[len(records):]

        parsed_count = sum(
            record["prediction"] is not None
            for record in records
        )

        progress_bar = tqdm(
            remaining.itertuples(index=False),
            total=len(expected_ids),
            initial=len(records),
            desc=experiment_id
        )

        for row in progress_bar:

            generation = generate_answer(
                model=model,
                processor=processor,
                prompt=row.prompt,
                generation_config=generation_config
            )

            records.append({
                "id": row.id,
                **generation
            })

            parsed_count += int(
                generation["prediction"] is not None
            )

            if len(records) % checkpoint_every == 0:

                atomic_write_json(
                    checkpoint_path,
                    checkpoint
                )

            progress_bar.set_postfix({
                "parsed": parsed_count,
                "last_latency": generation[
                    "latency_seconds"
                ]
            })

    finally:

        try:
            atomic_write_json(
                checkpoint_path,
                checkpoint
            )
        finally:
            del model
            del processor
            clear_gpu_memory()

    predictions = pd.DataFrame(records)

    assert len(predictions) == len(expected_ids)

    assert predictions["id"].tolist() == expected_ids

    assert predictions["id"].is_unique

    return predictions, checkpoint


def summarize_inference_performance(predictions):
    """Calculate generation speed and token statistics."""

    total_seconds = float(
        predictions["latency_seconds"].sum()
    )

    total_generated_tokens = int(
        predictions["generated_tokens"].sum()
    )

    return {
        "total_samples": len(predictions),
        "total_input_tokens": int(
            predictions["input_tokens"].sum()
        ),
        "total_generated_tokens": total_generated_tokens,
        "mean_input_tokens": float(
            predictions["input_tokens"].mean()
        ),
        "mean_generated_tokens": float(
            predictions["generated_tokens"].mean()
        ),
        "max_generated_tokens": int(
            predictions["generated_tokens"].max()
        ),
        "total_generation_seconds": total_seconds,
        "total_generation_minutes": total_seconds / 60,
        "mean_latency_seconds": float(
            predictions["latency_seconds"].mean()
        ),
        "median_latency_seconds": float(
            predictions["latency_seconds"].median()
        ),
        "p95_latency_seconds": float(
            predictions["latency_seconds"].quantile(0.95)
        ),
        "aggregate_tokens_per_second": (
            total_generated_tokens / total_seconds
            if total_seconds > 0
            else 0.0
        ),
        "token_limit_hits": int(
            predictions["hit_token_limit"].sum()
        ),
        "eos_completions": int(
            predictions["ended_with_eos"].sum()
        )
    }
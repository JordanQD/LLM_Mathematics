"""在完整 valid.jsonl 上复现基座、最终 LoRA Raw 与 XML repair 自评。

两个模型严格共享同一批 prompt、顺序和 Raw 解码参数。正式基座对比只使用
Raw；随后对微调 Raw 的副本执行确定性 XML repair，并把工程指标单列写入
results.json，绝不覆盖或冒充模型原始输出。
"""

from __future__ import annotations

import gc
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine

from repair_svg import repair_svg_document
from reward import evaluate_svg


PROJECT_ROOT = Path(__file__).resolve().parent
BASE_MODEL_DIR = PROJECT_ROOT / "gemma-3-270m"
ADAPTER_DIR = PROJECT_ROOT / "adapter"
VALID_DATASET = PROJECT_ROOT / "valid.jsonl"
RESULTS_PATH = PROJECT_ROOT / "results.json"

MODEL_NAME = "google/gemma-3-270m"
SEED = 42
MAX_INPUT_LENGTH = 2048
MAX_NEW_TOKENS = 2048
BATCH_SIZE = 17
TEMPERATURE = 0.0
TOP_P = 1.0
REPETITION_PENALTY = 1.0


def load_requests(path: Path) -> list[dict[str, Any]]:
    """读取完整验证集，并从输入中移除参考 assistant SVG。"""

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = list(record.get("messages") or [])
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError(f"{path}:{line_number} 缺少末尾 assistant 参考答案")
        reference_svg = str(messages.pop().get("content", ""))
        prompt = next(
            (str(message.get("content", "")) for message in reversed(messages) if message.get("role") == "user"),
            "",
        )
        if not prompt:
            raise ValueError(f"{path}:{line_number} 缺少 user prompt")
        rows.append(
            {
                "id": len(rows),
                "messages": messages,
                "prompt": prompt,
                "reference_svg": reference_svg,
            }
        )
    if not rows:
        raise ValueError(f"验证集为空：{path}")
    return rows


def resolve_device() -> str:
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def run_model(requests: list[dict[str, Any]], adapter: Path | None) -> list[dict[str, Any]]:
    """使用 ms-swift 的 Gemma 模板执行固定 Raw 解码。"""

    if BATCH_SIZE <= 0:
        raise ValueError("BATCH_SIZE 必须大于 0")
    device = resolve_device()
    dtype = torch.bfloat16 if device in {"xpu", "cuda"} else torch.float32
    engine = TransformersEngine(
        str(BASE_MODEL_DIR),
        adapters=[str(adapter)] if adapter else None,
        torch_dtype=dtype,
        device_map={"": device},
        template_type="gemma3_text",
        use_hf=True,
        max_batch_size=BATCH_SIZE,
    )
    if hasattr(engine.template, "max_length"):
        engine.template.max_length = MAX_INPUT_LENGTH
    config = RequestConfig(
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        seed=SEED,
        stop=[],
        stream=False,
        return_details=True,
    )
    outputs: list[dict[str, Any]] = []
    for batch_start in range(0, len(requests), BATCH_SIZE):
        batch = requests[batch_start:batch_start + BATCH_SIZE]
        responses = engine.infer(
            [InferRequest(messages=row["messages"]) for row in batch],
            request_config=config,
            use_tqdm=False,
        )
        for request, response in zip(batch, responses):
            choice = response.choices[0]
            text = str(choice.message.content).strip()
            evaluation = evaluate_svg(request["prompt"], text)
            outputs.append(
                {
                    "id": request["id"],
                    "prompt": request["prompt"],
                    "reference_svg": request["reference_svg"],
                    "output": text,
                    "generated_tokens": int(response.usage.completion_tokens),
                    "finish_reason": choice.finish_reason or "unknown",
                    "hit_max_new_tokens": (choice.finish_reason == "length"),
                    "reward": evaluation,
                }
            )
        print(f"已完成 {len(outputs)}/{len(requests)} 条", flush=True)
    del engine
    gc.collect()
    if device == "xpu":
        torch.xpu.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    component_values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for name, value in row["reward"]["scores"].items():
            component_values[name].append(float(value))
    return {
        "mean_reward": round(statistics.fmean(float(row["reward"]["score"]) for row in rows), 3),
        "valid_svg_count": sum(bool(row["reward"]["is_valid"]) for row in rows),
        "total_count": len(rows),
        "hit_max_new_tokens_count": sum(bool(row["hit_max_new_tokens"]) for row in rows),
        "mean_generated_tokens": round(statistics.fmean(int(row["generated_tokens"]) for row in rows), 3),
        "reward_components": {
            name: round(statistics.fmean(values), 3)
            for name, values in sorted(component_values.items())
        },
    }


def build_results(
    requests: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    finetuned_rows: list[dict[str, Any]],
    dataset_sha256: str,
    repaired_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base = summarize(base_rows)
    finetuned = summarize(finetuned_rows)
    component_names = sorted(set(base["reward_components"]) | set(finetuned["reward_components"]))
    results = {
        "evaluation_dataset": {
            "path": "valid.jsonl",
            "source": "https://github.com/roboticcam/logo-detailed-prompt",
            "sha256": dataset_sha256,
            "num_samples": len(requests),
            "full_validation_set": True,
        },
        "decoding": {
            "framework": "ms-swift",
            "template": "gemma3_text",
            "do_sample": False,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
            "max_input_length": MAX_INPUT_LENGTH,
            "max_new_tokens": MAX_NEW_TOKENS,
            "seed": SEED,
            "stop_sequences": [],
            "xml_repair": False,
            "generation_mode": "raw",
        },
        "reward": {
            "file": "reward.py",
            "version": "1.0.0",
            "raw_outputs_only": True,
        },
        "base_model": {"name": MODEL_NAME, **base},
        "finetuned_model": {"base_model": MODEL_NAME, "adapter": "adapter/", **finetuned},
        "delta": {
            "mean_reward": round(finetuned["mean_reward"] - base["mean_reward"], 3),
            "valid_svg_count": finetuned["valid_svg_count"] - base["valid_svg_count"],
            "reward_components": {
                name: round(
                    finetuned["reward_components"].get(name, 0.0)
                    - base["reward_components"].get(name, 0.0),
                    3,
                )
                for name in component_names
            },
        },
        "samples": [
            {
                "id": request["id"],
                "prompt": request["prompt"],
                "base": base_row,
                "finetuned": finetuned_row,
            }
            for request, base_row, finetuned_row in zip(requests, base_rows, finetuned_rows)
        ],
    }
    if repaired_rows is not None:
        repaired = summarize(repaired_rows)
        results["engineering_postprocess"] = {
            "name": "checkpoint-351 deterministic XML repair",
            "source": "finetuned_model Raw outputs",
            "method": "repair_svg.py",
            "modified_count": sum(bool(row.get("repair_applied")) for row in repaired_rows),
            **repaired,
            "token_counts_inherited_from_raw": True,
            "counts_as_model_capability": False,
            "note": "工程后处理结果，不属于正式基座 vs 微调 Raw 核心指标。",
        }
    return results


def repair_finetuned_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """保留 Raw 字段，只对输出副本执行确定性 XML 结构修复。"""

    repaired_rows: list[dict[str, Any]] = []
    for row in rows:
        raw_output = str(row["output"])
        repair = repair_svg_document(raw_output)
        repaired_output = repair.svg or raw_output
        repaired_rows.append(
            {
                **row,
                "raw_output": raw_output,
                "output": repaired_output,
                "repair_applied": repair.applied,
                "reward": evaluate_svg(str(row["prompt"]), repaired_output),
            }
        )
    return repaired_rows


def main() -> None:
    for path, label in (
        (BASE_MODEL_DIR, "Gemma 3 270M 基座目录"),
        (ADAPTER_DIR, "LoRA adapter 目录"),
        (VALID_DATASET, "完整 valid.jsonl"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"缺少{label}：{path}")
    requests = load_requests(VALID_DATASET)
    base_rows = run_model(requests, adapter=None)
    finetuned_rows = run_model(requests, adapter=ADAPTER_DIR)
    repaired_rows = repair_finetuned_rows(finetuned_rows)
    dataset_hash = hashlib.sha256(VALID_DATASET.read_bytes()).hexdigest()
    results = build_results(requests, base_rows, finetuned_rows, dataset_hash, repaired_rows)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                key: results[key]
                for key in ("base_model", "finetuned_model", "delta", "engineering_postprocess")
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

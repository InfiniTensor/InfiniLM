"""Evaluate language-model perplexity with InfiniLM.

PPL is defined as exp(mean negative log likelihood) over the evaluation corpus.
This implementation uses fixed, non-overlapping token windows and teacher forcing.
"""

import argparse
import ctypes
import math
from pathlib import Path

import numpy as np
from infinilm import _core as infinicore
from infinilm.cache import PagedKVCacheConfig, StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors import AutoInfinilmProcessor
from tqdm import tqdm

_DEVICE_MAP = {
    "cpu": "cpu",
    "cuda": "cuda",
    "nvidia": "cuda",
    "metax": "metax",
    "moore": "musa",
    "iluvatar": "iluvatar",
    "cambricon": "mlu",
    "ascend": "npu",
    "hygon": "hygon",
}


def _resolve_device(name: str):
    try:
        backend = _DEVICE_MAP[name.lower()]
    except KeyError:
        supported = ", ".join(sorted(_DEVICE_MAP))
        raise ValueError(
            f"unsupported device {name!r}; expected one of: {supported}"
        ) from None
    return infinicore.device(backend, 0)


def _bf16_to_f32(tensor) -> np.ndarray:
    """Convert a CPU bfloat16 InfiniCore tensor to float32 NumPy."""
    cpu = tensor.to(infinicore.device("cpu", 0))
    raw = np.empty(cpu.shape, dtype=np.uint16)
    if raw.nbytes:
        ctypes.memmove(raw.ctypes.data, cpu.data_ptr(), raw.nbytes)
    bits = raw.astype(np.uint32) << 16
    return bits.view(np.float32)


def _tensor_to_numpy(tensor) -> np.ndarray:
    if tensor.dtype == infinicore.bfloat16:
        return _bf16_to_f32(tensor)
    return np.asarray(tensor.to_numpy(), dtype=np.float32)


def _window_nll(logits: np.ndarray, targets: np.ndarray) -> float:
    """Return negative log likelihood of targets given causal logits."""
    max_logits = np.max(logits, axis=-1, keepdims=True)
    shifted = np.exp(logits - max_logits)
    log_z = max_logits + np.log(np.sum(shifted, axis=-1, keepdims=True))
    target_logits = np.take_along_axis(logits, targets[:, None], axis=-1).squeeze(-1)
    return float(np.sum(log_z.squeeze(-1) - target_logits))


def _load_text(args: argparse.Namespace) -> str:
    if args.text_file:
        return Path(args.text_file).read_text(encoding="utf-8")
    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=args.split)
    return chr(10).join(row["text"] for row in dataset)


def _token_windows(token_ids, size: int, limit: int):
    windows = [token_ids[i : i + size] for i in range(0, len(token_ids), size)]
    windows = [window for window in windows if len(window) >= 2]
    if limit:
        windows = windows[:limit]
    return windows


def evaluate(args: argparse.Namespace):
    processor = AutoInfinilmProcessor.from_pretrained(args.model_path)
    tokenizer = processor.get_tokenizer()

    text = _load_text(args)
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) < 2:
        raise ValueError("evaluation text must tokenize to at least 2 tokens")

    windows = _token_windows(token_ids, args.chunk, args.limit)
    if not windows:
        raise ValueError("no evaluation windows; decrease --chunk or --limit")

    device = _resolve_device(args.device)
    max_seq_len = max(2, max(len(window) for window in windows))
    if args.enable_paged_attn:
        block_size = args.block_size
        num_blocks = (max_seq_len + block_size - 1) // block_size
        cache = PagedKVCacheConfig(
            num_blocks=num_blocks,
            block_size=block_size,
            max_batch_size=1,
        )
        attention_backend = "paged-attn"
    else:
        cache = StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_seq_len)
        attention_backend = "default"
    model = InferEngine(
        args.model_path,
        device=device,
        distributed_config=DistConfig(args.tp),
        cache_config=cache,
        attention_backend=attention_backend,
        moe_ep_backend=args.moe_ep_backend,
        moe_ep_size=args.ep,
    )
    load_model_state_dict_by_file(model, args.model_path, dtype=model.dtype)

    total_nll = 0.0
    total_tokens = 0
    for window in tqdm(windows, desc="Evaluating PPL"):
        seq_len = len(window)
        input_ids = infinicore.from_list([window], dtype=infinicore.int64)
        position_ids = infinicore.from_list(
            [list(range(seq_len))], dtype=infinicore.int64
        )
        past_lengths = infinicore.from_list([0], dtype=infinicore.int32)
        total_lengths = infinicore.from_list([seq_len], dtype=infinicore.int32)
        cu_seqlens = infinicore.from_list([0, seq_len], dtype=infinicore.int32)
        input_offsets = infinicore.from_list([0, seq_len], dtype=infinicore.int32)

        block_tables = None
        slot_mapping = None
        if args.enable_paged_attn:
            block_size = args.block_size
            num_blocks = (seq_len + block_size - 1) // block_size
            block_tables = infinicore.from_list(
                [list(range(num_blocks))], dtype=infinicore.int32
            )
            slot_mapping = infinicore.from_list(
                [block * block_size + offset
                 for block in range(num_blocks)
                 for offset in range(block_size)
                 if block * block_size + offset < seq_len],
                dtype=infinicore.int64,
            )

        output = model.forward_raw(
            input_ids,
            position_ids=position_ids,
            past_kv_lengths=past_lengths,
            total_kv_lengths=total_lengths,
            input_offsets=input_offsets,
            cu_seqlens=cu_seqlens,
            block_tables=block_tables,
            slot_mapping=slot_mapping,
            sample_all_positions=True,
        )

        logits = _tensor_to_numpy(output["logits"])[0, :-1, :]
        targets = np.asarray(window[1:], dtype=np.int64)
        total_nll += _window_nll(logits, targets)
        total_tokens += len(targets)

    ppl = math.exp(total_nll / total_tokens)
    print(f"model: {args.model_path}")
    print(f"device: {args.device}")
    print(f"tokens: {total_tokens}")
    print(f"windows: {len(windows)}")
    print(f"nll: {total_nll:.4f}")
    print(f"Perplexity: {ppl:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="nvidia")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates all windows")
    parser.add_argument("--text-file", default=None, help="optional local corpus file")
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--ep", type=int, default=1, help="expert parallel size")
    parser.add_argument(
        "--moe-ep-backend",
        default="disabled",
        choices=[
            "disabled",
            "default",
            "alltoall",
            "deepep_low_latency",
            "deepep_high_throughput",
        ],
    )
    parser.add_argument(
        "--enable-paged-attn", action="store_true", help="use paged KV cache"
    )
    parser.add_argument("--block-size", type=int, default=256)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())

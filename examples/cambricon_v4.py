"""Fixed-length TP8 inference for THEAD W8A8 on eight MLUs.

Use a paged Cambricon build with the V4 TMO provider in the environment.
This example owns its entire cache. Verification changes batch width and can
change greedy results through BF16 rounding. EOS is ignored to fix the output length.
"""

import argparse
import os
import time
from pathlib import Path


def mtp_profile(max_new_tokens):
    """Choose the verification layout before graph capture for a fixed budget."""
    return "recurrent" if max_new_tokens < 2048 else "hybrid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mtp", action="store_true")
    mode.add_argument(
        "--lookup",
        action="store_true",
        help="Verify history-based candidates without loading MTP weights",
    )
    mode.add_argument(
        "--auto-lookup",
        action="store_true",
        help="Use history only for budgets of at least 2048 tokens, without MTP",
    )
    mode.add_argument(
        "--mtp-lookup",
        action="store_true",
        help="Extend MTP with up to two history tokens and verify at most four rows per request",
    )
    mode.add_argument(
        "--mtp-recurrent",
        action="store_true",
        help="Reuse the MTP layer for a second proposal with three-row verification",
    )
    mode.add_argument(
        "--mtp-auto",
        action="store_true",
        help="Select recurrent MTP below 2048 output tokens and history extension for longer generation",
    )
    args = parser.parse_args()
    if not 1 <= len(args.prompt) <= 16 or args.max_new_tokens <= 0:
        parser.error("Expected 1 to 16 prompts and a positive generation length")

    if args.mtp_auto:
        args.mtp_recurrent = mtp_profile(args.max_new_tokens) == "recurrent"
        args.mtp_lookup = not args.mtp_recurrent
    use_mtp = args.mtp or args.mtp_lookup or args.mtp_recurrent
    verify = use_mtp or args.lookup or args.auto_lookup
    sizes = (1, 2, 4, 8, 16, 32) if verify else (1, 2, 4, 8, 16)
    if args.mtp_recurrent:
        sizes = tuple(range(3, 49, 3))
        proposal = "recurrent"
    elif args.mtp_lookup:
        sizes = (1, 2, 4, 6, 8, 10, 12, 14, 16, 24, 32, 40, 48, 56, 64)
        proposal = "hybrid"
    elif args.mtp:
        proposal = "mtp"
    elif args.auto_lookup:
        proposal = "auto"
    else:
        proposal = "lookup"
    if args.mtp_recurrent:
        os.environ.update(INFINILM_DSV4_RECURRENT="1", INFINILM_DSV4_PREFILL_MHC="1")
    else:
        os.environ.pop("INFINILM_DSV4_RECURRENT", None)
        os.environ.pop("INFINILM_DSV4_PREFILL_MHC", None)
    os.environ.update(
        INFINILM_GRAPH_BATCH_SIZES=",".join(map(str, sizes)),
        INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST="34",
        INFINILM_MAX_NUM_BATCHED_TOKENS="8192",
        INFINILM_DSV4_FULL_PAGED="1",
        INFINILM_DSV4_FUSED_MHC="1",
        INFINILM_DSV4_TMO_INDEXER="1",
        INFINILM_DSV4_MTP=str(int(use_mtp)),
    )
    from infinilm import configure_checkpoint

    configure_checkpoint(args.model)
    from infinilm.llm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams
    from infinilm.models.deepseek_v4.greedy import generate
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    model = LLM(
        model_path=str(args.model),
        device="mlu",
        tensor_parallel_size=8,
        moe_ep_backend="local_allreduce",
        moe_ep_size=8,
        cache_type="paged",
        max_batch_size=max(sizes),
        max_tokens=args.max_new_tokens,
        num_blocks=544,
        block_size=256,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        enable_graph=True,
        enable_prefix_caching=False,
        attn_backend="paged-attn",
    )
    try:
        prompts = [model.engine.tokenize(p) for p in args.prompt]
        length = max(map(len, prompts))
        if min(map(len, prompts)) < 2 or length + args.max_new_tokens > 8192:
            parser.error(
                "Each prompt needs at least two tokens and a total length <=8192"
            )
        start = time.monotonic()
        if verify:
            ids, stats = generate(
                model.engine.model_runner.model_engine,
                prompts,
                args.max_new_tokens,
                graph_sizes=sizes,
                mode=proposal,
            )
        else:
            result = model.generate(
                prompts=args.prompt,
                use_tqdm=False,
                sampling_params=SamplingParams(
                    max_tokens=args.max_new_tokens,
                    temperature=0.0,
                    top_k=1,
                    top_p=1.0,
                    ignore_eos=True,
                ),
            )
            ids = [list(r.outputs[0].token_ids) for r in result]
            stats = {}
        texts = tokenizer.decode_batch(ids, skip_special_tokens=False)
        elapsed = time.monotonic() - start
        if len(ids) != len(prompts) or any(
            len(seq) != args.max_new_tokens for seq in ids
        ):
            raise RuntimeError("Unexpected output length")
        for text in texts:
            print(text)
        print(
            dict(
                seconds=elapsed,
                output_tokens_per_second=sum(map(len, ids)) / elapsed,
                **stats,
            )
        )
    finally:
        model.close()


if __name__ == "__main__":
    main()

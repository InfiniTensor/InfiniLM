"""Run against a V2 Hygon server with the HCU sampling provider enabled."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor

import requests


def check(base_url):
    prompt = "What is a useful way to prepare for a technical interview?"
    common = dict(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=24,
        ignore_eos=True,
        top_k=32,
        top_p=0.93,
        temperature=0.85,
        logprobs=True,
        top_logprobs=32,
        seed=772,
        return_token_ids=True,
        return_meta_info=True,
        return_sampling_mask=True,
        sampling_logprobs_mode="selected",
    )

    def call(body, endpoint="/v1/chat/completions", status=200):
        response = requests.post(base_url + endpoint, json=body, timeout=360)
        assert response.status_code == status, response.text[:600]
        return response

    def chat(**kwargs):
        data = call(common | kwargs).json()
        choice = data["choices"][0]
        ids = choice["response_token_ids"]
        meta = choice["meta_info"]
        content = choice["logprobs"]["content"]
        assert (
            len(ids) == len(content) == meta["output_token_sampling_mask_length"] == 24
        )
        assert [entry[1] for entry in meta["output_token_logprobs"]] == ids
        for i, row in enumerate(content):
            mask = meta["output_token_sampling_mask"][i]
            assert ids[i] in mask and len(mask) == len(set(mask))
            assert len(row["top_logprobs"]) == 32
            assert math.isfinite(row["logprob"]) and row["logprob"] <= 1e-5
            assert row["logprob"] == meta["output_token_logprobs"][i][0]
            if ids[i] == meta["output_top_logprobs"][i][0][1]:
                assert row["logprob"] == row["top_logprobs"][0]["logprob"]
            # Compare against this forward's own scores. A different batch
            # geometry can change BF16 logits even with the same seed.
            top = {idx: lp for lp, idx, _ in meta["output_top_logprobs"][i]}
            log_z = math.log(sum(math.exp(top[t]) for t in mask))
            behavior = meta["output_token_sampling_logprobs"][i]
            if isinstance(behavior, list):
                assert len(mask) == len(behavior)
                assert all(
                    abs(top[t] - log_z - p) < 2e-5 for t, p in zip(mask, behavior)
                )
            else:
                assert abs(row["logprob"] - log_z - behavior) < 2e-5
        return choice

    single = chat()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(chat, **options)
            for options in [
                {},
                {"seed": 811},
                {"temperature": 0},
                {"sampling_logprobs_mode": "support"},
            ]
        ]
        _, other, greedy, _ = [f.result() for f in futures]
    ids = single["response_token_ids"]
    assert chat()["response_token_ids"] == ids
    assert other["response_token_ids"] != ids
    assert all(p == 0 for p in greedy["meta_info"]["output_token_sampling_logprobs"])
    assert all(
        greedy["response_token_ids"][i] == t[0][1]
        for i, t in enumerate(greedy["meta_info"]["output_top_logprobs"])
    )
    raw = call(
        dict(
            input_ids=single["prompt_token_ids"],
            sampling_params=dict(temperature=0, max_new_tokens=24, ignore_eos=True),
            return_logprob=True,
            top_logprobs_num=3,
        ),
        "/generate",
    ).json()
    assert raw["output_ids"] == greedy["response_token_ids"]
    assert len(raw["meta_info"]["output_token_logprobs"]) == 24
    no_score = call(
        dict(
            input_ids=single["prompt_token_ids"],
            sampling_params=dict(temperature=0, max_new_tokens=24, ignore_eos=True),
        ),
        "/generate",
    ).json()
    assert no_score["output_ids"] == raw["output_ids"]
    stream = call(
        common
        | dict(
            stream=True,
            return_meta_info=False,
            return_sampling_mask=False,
            return_token_ids=False,
            sampling_logprobs_mode=None,
        )
    )
    chunks = [
        json.loads(line[6:])["choices"][0]
        for line in stream.text.splitlines()
        if line.startswith("data: {")
    ]
    assert [c["logprobs"]["content"][0] for c in chunks] == single["logprobs"][
        "content"
    ]
    for bad in (
        {"top_logprobs": -1},
        {"top_logprobs": 257},
        {"seed": True},
        {"return_meta_info": False},
        {"top_k": -1},
    ):
        call(common | bad, status=400)
    print(
        "PASS: seeded replay, mixed concurrent batch, greedy parity, masks, native, SSE, validation"
    )
    print("Sample:", single["message"]["content"])
    print("First token logprob:", single["logprobs"]["content"][0]["logprob"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    check(parser.parse_args().base_url)

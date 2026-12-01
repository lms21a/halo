"""Check that the SFT recorder actually saw the requested single-GPU packed point."""


def recording_problems(record, steps, tokens_per_step, config_sha256):
    expected = {
        "world_size": 1,
        "data_parallel_size": 1,
        "num_steps": steps,
        "config_sha256": config_sha256,
        "tokens_per_step_list": [tokens_per_step] * steps,
    }
    problems = [key for key, value in expected.items() if record.get(key) != value]
    for field in ("batch_digests", "layout_digests"):
        ranks = record.get(field, {})
        if set(ranks) != {"0"} or len(ranks["0"]) != steps or not all(ranks["0"]):
            problems.append(field)
    if len(record.get("losses", [])) != steps:
        problems.append("losses")
    return problems

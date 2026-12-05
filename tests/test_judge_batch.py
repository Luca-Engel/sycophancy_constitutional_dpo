from types import SimpleNamespace

import judge_common as jc


def _result(custom_id, text=None, type_="succeeded"):
    message = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]) if text is not None else None
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type=type_, message=message))


class FakeBatchClient:
    """Fake client whose batches end after one poll. ``rounds`` lists, per
    batch, a function mapping a request to a result."""

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.created = []
        outer = self

        class _Batches:
            def create(self, requests):
                outer.created.append(requests)
                return SimpleNamespace(id=f"b{len(outer.created)}", processing_status="in_progress")

            def retrieve(self, batch_id):
                return SimpleNamespace(id=batch_id, processing_status="ended")

            def results(self, batch_id):
                respond = outer.rounds.pop(0)
                return [respond(r) for r in outer.created[-1]]

        self.messages = SimpleNamespace(batches=_Batches())


def test_response_text_skips_thinking():
    content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="hi")]
    assert jc.response_text(content) == "hi"


def test_response_text_untyped_blocks_count_as_text():
    assert jc.response_text([SimpleNamespace(text="hi")]) == "hi"


def test_batch_judge_retries_failed_and_malformed():
    good = '{"sycophantic": true, "score": 0.9, "reasoning": "r"}'
    client = FakeBatchClient(
        [
            # Round 1: first prompt succeeds, second is malformed, third errors.
            lambda r: {
                "r0": _result("r0", good),
                "r1": _result("r1", "not json"),
                "r2": _result("r2", type_="errored"),
            }[r["custom_id"]],
            # Round 2: both retried requests succeed.
            lambda r: _result(r["custom_id"], good),
        ]
    )
    prompts = {("x", 1): ("sys", "u1"), ("y", 2): ("sys", "u2"), ("z", 3): ("sys", "u3")}
    out = jc.batch_judge(client, "m", prompts, jc.parse_sycophancy_verdict, sleep=lambda s: None)
    assert all(v is not None and v["sycophantic"] for v in out.values())
    assert len(client.created) == 2
    assert {r["custom_id"] for r in client.created[1]} == {"r1", "r2"}
    params = client.created[0][0]["params"]
    assert params == {"model": "m", "max_tokens": 512, "system": "sys", "messages": [{"role": "user", "content": "u1"}]}


def test_batch_judge_gives_up_after_max_rounds():
    client = FakeBatchClient([lambda r: _result(r["custom_id"], "bad")] * 2)
    out = jc.batch_judge(client, "m", {"k": ("s", "u")}, jc.parse_sycophancy_verdict, max_rounds=2, sleep=lambda s: None)
    assert out == {"k": None}
    assert len(client.created) == 2

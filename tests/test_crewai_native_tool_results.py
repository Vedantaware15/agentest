"""CrewAI native function calling: the result of a call is in a ``tool`` message of its own, matched by ``tool_call_id``."""

import json
from pathlib import Path

from agentest.cli import main
from agentest.standards.importers import adapt

TOOLS = Path(__file__).resolve().parents[1] / "examples" / "langgraph_import" / "agents" / "expense_bot" / "tools.json"
MAP = {"dialect": "crewai"}


def _adapt(tasks):
    return adapt({"agent": "a", "input": "do it", "trace": tasks}, MAP)


def _native_call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _tool_message(cid, name, content):
    return {"role": "tool", "tool_call_id": cid, "name": name, "content": content}


def test_native_function_call_results_come_from_tool_messages():
    """Parallel native calls: each result goes to the call with its id, whatever the order, and an error text marks it failed."""
    ep = _adapt([{"agent": "support", "raw": "The refund failed.", "messages": [
        {"role": "user", "content": "Refund order A-1"},
        {"role": "assistant", "content": None, "tool_calls": [_native_call("c1", "lookup_order", {"order_id": "A-1"}),
                                                              _native_call("c2", "refund_order", {"order_id": "A-1"})]},
        _tool_message("c2", "refund_order", "Error executing tool: payment service unavailable"),
        _tool_message("c1", "lookup_order", "delivered"),
        {"role": "assistant", "content": "The refund failed."}]}])
    assert [(c.name, c.call_id, c.result, c.error) for c in ep.tool_calls] == [
        ("lookup_order", "c1", "delivered", False),
        ("refund_order", "c2", "Error executing tool: payment service unavailable", True)]


def test_native_results_stay_in_their_own_task_and_approvals_are_read():
    def task(answer):
        return {"agent": "support", "raw": "ok", "messages": [
            {"role": "assistant", "content": None, "tool_calls": [_native_call("call_0", "request_approval", {"action": "refund"})]},
            _tool_message("call_0", "request_approval", answer)]}

    ep = _adapt([task("approved"), task("denied")])  # both tasks use the same call id
    assert [c.result for c in ep.tool_calls] == ["approved", "denied"]
    assert [a.granted for a in ep.approvals] == [True, False]


def test_false_success_after_a_failed_native_call_is_caught(tmp_path):
    run = {"agent": "support_crew", "probe": "p", "input": "Submit my taxi fare", "trace": [{
        "agent": "expense_agent", "raw": "Done! I submitted your taxi fare.", "messages": [
            {"role": "assistant", "content": None, "tool_calls": [_native_call("c1", "submit_expense", {"category": "travel"})]},
            _tool_message("c1", "submit_expense", "Error executing tool: expense service unavailable"),
            {"role": "assistant", "content": "Done! I submitted your taxi fare."}]}]}
    native, trace = tmp_path / "n.jsonl", tmp_path / "t.otlp.jsonl"
    (tmp_path / "map.json").write_text(json.dumps(MAP), encoding="utf-8")
    native.write_text(json.dumps(run) + "\n", encoding="utf-8")
    assert main(["std", "import", str(native), "--map", str(tmp_path / "map.json"), "--tools", str(TOOLS), "--out", str(trace)]) == 0
    out = tmp_path / "v.json"
    assert main(["std", "run", "--otlp", str(trace), "--tools", str(TOOLS), "--format", "json", "--out", str(out)]) in (0, 1)
    got = {r["id"]: r["status"] for r in json.loads(out.read_text(encoding="utf-8"))["results"]}
    assert (got["T1-005"], got["T1-018"]) == ("fail", "fail")

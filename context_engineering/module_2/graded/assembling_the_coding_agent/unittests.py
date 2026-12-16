"""
Local unit tests for the M2 assignment's graded exercises.

Call `unittests.test_<name>(<name>)` right after implementing each exercise
to get immediate feedback, the same way you did in earlier labs. Most of
these tests never call a real LLM or a real ChromaDB collection — they use
small fake objects so feedback is instant and deterministic. The one
exception is test_system_prompt, which makes one short OpenAI call (needs
OPENAI_API_KEY) to judge two content checks that a keyword list can't
reliably tell apart from their opposite; if that call fails for any reason
(no key yet, no network), those two checks are skipped rather than failed.
"""

import json
import os
from types import FunctionType

from dlai_grader.grading import test_case, print_feedback

import helper_utils
from tools import tool_utils


# ── Fakes ─────────────────────────────────────────────────────────────────
# Stand-ins for ChromaDB collections, the ToolRegistry, and the base Agent so
# tests run without a live OpenAI key or a populated Chroma collection.

class _FakeQueryCollection:
    """Stands in for a collection whose .query() returns canned results."""

    def __init__(self, documents, metadatas):
        self._documents = documents
        self._metadatas = metadatas

    def query(self, query_texts, n_results=5, **kwargs):
        return {
            "documents": [self._documents[:n_results]],
            "metadatas": [self._metadatas[:n_results]],
        }


class _FakeGetCollection:
    """Stands in for a collection whose .get() filters by exact metadata."""

    def __init__(self, records):
        # records: list of (document_text, metadata_dict) tuples
        self._records = records

    def get(self, where=None, include=None):
        key, value = next(iter(where.items()))
        matches = [(doc, meta) for doc, meta in self._records if meta.get(key) == value]
        return {
            "documents": [doc for doc, _ in matches],
            "metadatas": [meta for _, meta in matches],
        }


class _FakeTool:
    """A minimal stand-in tool with the .name / .description a listing needs."""

    def __init__(self, name="fake_tool", description="a fake tool"):
        self.name = name
        self.description = description


class _FakeToolRegistry:
    """Stands in for tool_utils.ToolRegistry — same shape, no real tools."""

    def __init__(self, tools):
        self.tools = {t.name: t for t in tools}

    def get(self, name):
        return self.tools[name]


_FAKE_TOOL_INDEX = object()


# ── LLM judge (Exercise 1 only) ──────────────────────────────────────────────
# Whether tool_search may be called more than once, and whether a missing-tool
# case should name the needed data source, are claims about content/correctness
# that paraphrase past keyword lists. An LLM can judge entailment/negation where
# a keyword check can't (e.g. it can tell "call it only once" apart from "call
# it again if needed" even though both share vocabulary). A failed call is
# treated as inconclusive (the two checks it covers pass) rather than as a
# failure, since it signals a missing key / no network, not a bad answer.

_JUDGE_RUBRIC = (
    "You are grading one paragraph a student wrote to extend an AI agent's system prompt. "
    "Answer with a JSON object: "
    '{"mentions_repeat_search": bool, "mentions_missing_data_source": bool}\n\n'
    "mentions_repeat_search: true ONLY if the paragraph tells the agent it may or should call "
    "tool_search again / more than once (e.g. to refine a query, or after a first search comes up "
    "short). False if it says nothing about repeat calls, OR if it says the opposite (call it only "
    "once, don't repeat).\n\n"
    "mentions_missing_data_source: true ONLY if the paragraph tells the agent to name or describe "
    "what kind of data source (logs, database, codebase, etc.) it would need when none of the loaded "
    "tools fit. False if it only says 'don't guess' or 'say it's unavailable' without asking the agent "
    "to describe what it would need instead."
)


def _llm_judge(paragraph: str) -> dict | None:
    """Return the rubric verdict for `paragraph`, or None if the call couldn't be
    made — treated by callers as inconclusive, not as a failure."""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        resp = client.chat.completions.create(
            model="gpt-6-sol",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _JUDGE_RUBRIC},
                {"role": "user", "content": paragraph},
            ],
        )
        return json.loads(resp.choices[0].message.content)
    except Exception:
        return None


# ── Exercise 1: APP_SYSTEM_PROMPT ──────────────────────────────────────────

def test_system_prompt(APP_SYSTEM_PROMPT):
    def g():
        cases = []
        prompt = APP_SYSTEM_PROMPT

        t = test_case()
        if not isinstance(prompt, str):
            t.failed = True
            t.msg = "APP_SYSTEM_PROMPT must be a string"
            t.want = "str"
            t.got = type(prompt)
            return [t]
        cases.append(t)

        lowered = prompt.lower()
        learner_part = lowered.split("## working with your tools", 1)[-1]

        t = test_case()
        anchors = ["customer feedback app", "stop calling tools"]
        missing = [a for a in anchors if a not in lowered]
        if missing:
            t.failed = True
            t.msg = f"APP_SYSTEM_PROMPT must keep the provided _BASE_PROMPT (missing: {missing})"
            t.want = "the provided base guidance still present"
            t.got = prompt
        cases.append(t)

        t = test_case()
        tool_search_signals = ["tool_search", "tool search"]
        if not any(sig in learner_part for sig in tool_search_signals):
            t.failed = True
            t.msg = "APP_SYSTEM_PROMPT must mention the tool_search tool by name"
            t.want = "a mention of tool_search"
            t.got = prompt
        cases.append(t)

        verdict = _llm_judge(learner_part)

        t = test_case()
        if verdict is not None and not verdict.get("mentions_repeat_search"):
            t.failed = True
            t.msg = "APP_SYSTEM_PROMPT must tell the agent it can call tool_search more than once (e.g. to refine a query)"
            t.want = "guidance that tool_search may be called again"
            t.got = prompt
        cases.append(t)

        t = test_case()
        if verdict is not None and not verdict.get("mentions_missing_data_source"):
            t.failed = True
            t.msg = "APP_SYSTEM_PROMPT must tell the agent to describe which data source it would need when no loaded tool fits"
            t.want = "guidance to name/describe the missing data source"
            t.got = prompt
        cases.append(t)

        return cases

    cases = g()
    print_feedback(cases)


# ── Exercise 2: ToolSearchTool ──────────────────────────────────────────────

def test_tool_search_tool(ToolSearchTool):
    def g():
        cases = []

        t = test_case()
        if not isinstance(ToolSearchTool, type):
            t.failed = True
            t.msg = "ToolSearchTool must be a class"
            t.want = "a class"
            t.got = type(ToolSearchTool)
            return [t]
        cases.append(t)

        # Stub search_tools so __call__ never touches a real embedding model.
        original_search_tools = helper_utils.search_tools
        search_calls = []
        fake_a = _FakeTool("semantic_search", "Search the codebase by meaning.")
        fake_b = _FakeTool("log_search", "Search the runtime log file.")

        def _fake_search_tools(query, registry, tool_index, k=4):
            search_calls.append((query, registry, tool_index, k))
            return [fake_a, fake_b]

        helper_utils.search_tools = _fake_search_tools
        try:
            fake_registry = _FakeToolRegistry([fake_a, fake_b])

            try:
                tool = ToolSearchTool(fake_registry, _FAKE_TOOL_INDEX, k=2)
            except Exception as e:
                t = test_case()
                t.failed = True
                t.msg = "ToolSearchTool(registry, tool_index, k=2) raised an exception"
                t.got = f"Exception: {e}"
                return [t]

            t = test_case()
            if getattr(tool, "name", None) != "tool_search":
                t.failed = True
                t.msg = "ToolSearchTool instances must have name == 'tool_search'"
                t.want = "tool_search"
                t.got = getattr(tool, "name", None)
            cases.append(t)

            try:
                out = tool('{"query": "search the runtime logs"}')
            except Exception as e:
                t = test_case()
                t.failed = True
                t.msg = "ToolSearchTool.__call__ raised an exception"
                t.got = f"Exception: {e}"
                return [t]

            t = test_case()
            if search_calls != [("search the runtime logs", fake_registry, _FAKE_TOOL_INDEX, 2)]:
                t.failed = True
                t.msg = (
                    "__call__ must call helper_utils.search_tools(args.query, "
                    "self.registry, self.tool_index, self.k)"
                )
                t.want = [("search the runtime logs", "the registry", "the tool_index", 2)]
                t.got = search_calls
            cases.append(t)

            t = test_case()
            if getattr(tool, "last_results", None) != [fake_a, fake_b]:
                t.failed = True
                t.msg = "__call__ must store the tools search_tools returned on self.last_results"
                t.want = [fake_a, fake_b]
                t.got = getattr(tool, "last_results", None)
            cases.append(t)

            t = test_case()
            results_text = getattr(out, "results", None)
            if not (
                isinstance(results_text, str)
                and "semantic_search" in results_text
                and "log_search" in results_text
            ):
                t.failed = True
                t.msg = "__call__ must return a ToolSearchOutput whose `results` lists the retrieved tools by name"
                t.want = "a listing containing 'semantic_search' and 'log_search'"
                t.got = out
            cases.append(t)

            def _empty_search_tools(query, registry, tool_index, k=4):
                return []

            helper_utils.search_tools = _empty_search_tools
            t = test_case()
            try:
                empty_out = tool('{"query": "nothing like this exists"}')
                ok = isinstance(getattr(empty_out, "results", None), str)
            except Exception as e:
                ok = False
                empty_out = f"Exception: {e}"
            if not ok:
                t.failed = True
                t.msg = "__call__ must still return a ToolSearchOutput when search_tools finds nothing"
                t.want = "a ToolSearchOutput with a string `results`"
                t.got = empty_out
            cases.append(t)
        finally:
            helper_utils.search_tools = original_search_tools

        return cases

    cases = g()
    print_feedback(cases)


# ── Exercise 3: the deferred-loading agent ───────────────────────────────────

def test_agent(agent, app_system_prompt=None, expected_model="gpt-6-luna"):
    def g():
        cases = []

        def tool_names(a):
            return [getattr(t, "name", None) for t in getattr(a, "tools", [])]

        t = test_case()
        names = tool_names(agent)
        if names != ["tool_search"]:
            t.failed = True
            t.msg = "agent must be built with exactly [ToolSearchTool(REGISTRY, TOOL_INDEX)] as its tools list"
            t.want = ["tool_search"]
            t.got = names
        cases.append(t)

        if app_system_prompt is not None:
            t = test_case()
            if getattr(agent, "system_prompt", None) != app_system_prompt:
                t.failed = True
                t.msg = "agent must be built with APP_SYSTEM_PROMPT as its system_prompt"
                t.want = app_system_prompt
                t.got = getattr(agent, "system_prompt", None)
            cases.append(t)

        if expected_model is not None:
            t = test_case()
            if getattr(agent, "model", None) != expected_model:
                t.failed = True
                t.msg = f'agent must be built with "{expected_model}" as its model'
                t.want = expected_model
                t.got = getattr(agent, "model", None)
            cases.append(t)

        return cases

    print_feedback(g())


# ── Exercise 4: recall_at_k / precision_at_k ─────────────────────────────────

def test_recall_precision_at_k(recall_at_k, precision_at_k):
    def g():
        cases = []
        for fn, name in [(recall_at_k, "recall_at_k"), (precision_at_k, "precision_at_k")]:
            t = test_case()
            if not isinstance(fn, FunctionType):
                t.failed = True
                t.msg = f"{name} has incorrect type"
                t.want = FunctionType
                t.got = type(fn)
                return [t]

        # 5 retrieved chunks, top-to-bottom: relevant, irrelevant, relevant, irrelevant, irrelevant
        metas = [{"path": "a.py"}, {"path": "b.py"}, {"path": "a.py"}, {"path": "b.py"}, {"path": "b.py"}]
        relevant = ["a.py"]

        checks = [
            ("recall@5",    recall_at_k,    (metas, relevant, 5), {"total_relevant": 4}, 2 / 4),
            ("precision@5", precision_at_k, (metas, relevant, 5), {},                    2 / 5),
            ("recall@1",    recall_at_k,    (metas, relevant, 1), {"total_relevant": 4}, 1 / 4),
            ("precision@1", precision_at_k, (metas, relevant, 1), {},                    1 / 1),
            ("recall@5 (no matches)", recall_at_k, (metas, ["nope.py"], 5), {"total_relevant": 1}, 0.0),
            ("precision@5 (no matches)", precision_at_k, (metas, ["nope.py"], 5), {}, 0.0),
        ]

        for label, fn, args, kwargs, expected in checks:
            t = test_case()
            try:
                got = fn(*args, **kwargs)
                mismatch = abs(got - expected) > 1e-9
            except Exception as e:
                t.failed = True
                t.msg = f"{label} raised an exception"
                t.got = f"Exception: {e}"
                cases.append(t)
                continue
            if mismatch:
                t.failed = True
                t.msg = f"{label} returned the wrong value"
                t.want = expected
                t.got = got
            cases.append(t)

        return cases

    cases = g()
    print_feedback(cases)



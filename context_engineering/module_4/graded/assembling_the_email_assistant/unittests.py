"""
Local unit tests for the M4 assignment's graded exercises.
"""

import copy
import json
import re

from dlai_grader.grading import test_case, print_feedback
from openai import OpenAI
from openai.types.responses import ResponseFunctionToolCall

import console_output
from base_agent import agent_hooks, base_agent
from tools import tool_utils


# ── LLM judge (Exercises 1 and 3) ───────────────────────────────────────────

def _llm_judge(rubric, text):
    """Returns the rubric verdict as a dict, or None if the call couldn't be made."""
    try:
        response = OpenAI().chat.completions.create(
            model="gpt-6-sol",
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": rubric}, {"role": "user", "content": text}],
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return None


def _rubric_cases(verdict, text, checks, msg):
    """One test case per rubric key; none (with a note) when the judge couldn't run.
    The text is shown in full only on the first failed check, so the feedback
    doesn't repeat it for every point."""
    if verdict is None:
        print("Skipping the content checks: the OpenAI call could not be made.")
        return []
    cases = []
    text_shown = False
    for key, want in checks:
        t = test_case()
        if not verdict.get(key):
            t.failed = True
            t.msg = msg
            t.want = want
            t.got = "the same text as above" if text_shown else text
            text_shown = True
        cases.append(t)
    return cases


# ── Exercise 1: ToolSearchTool ──────────────────────────────────────────────

_DESCRIPTION_RUBRIC = (
    "You are grading the description a student wrote for an agent tool called tool_search, which loads "
    "tools from a registry: tools that act on emails, and tools that search the user's documents. Answer with a JSON object: "
    '{"what_it_does": bool, "starting_point": bool, "how_to_call": bool, "example": str, "call_again": bool}\n\n'
    "what_it_does: true ONLY if it says the tool finds and loads the tools the agent needs, such as the tools "
    "that act on emails. Mentioning the document search tools too is fine, but not required.\n"
    "starting_point: true ONLY if it tells the agent it starts without the tools to process emails "
    "(for example, that it can fetch and read emails but has no tools to act on them yet).\n"
    "how_to_call: true ONLY if it tells the agent to call it with a short description of the action it needs.\n"
    "example: copy, word for word, one example of such a description that appears in the text (for instance "
    "'archive an email'). Use an empty string if the text gives no example. Never write an example yourself.\n"
    "call_again: true ONLY if it tells the agent it can call tool_search again, or more than once. "
    "False if it says nothing about repeat calls, or says to call it only once."
)

_DESCRIPTION_CHECKS = [
    ("what_it_does", "a description that says the tool finds and loads the tools the agent needs, "
                     "such as the tools that act on emails"),
    ("starting_point", "a description that tells the agent it starts without the tools to process emails"),
    ("how_to_call", "a description that tells the agent to call it with a short description of the action it needs"),
    ("has_example", "a description with at least one example of what to pass, such as 'archive an email'"),
    ("call_again", "a description that says the agent can call it again whenever it needs a different action"),
]


def test_tool_search_tool(ToolSearchTool):
    def g():
        t = test_case()
        if not isinstance(ToolSearchTool, type):
            t.failed = True
            t.msg = "ToolSearchTool has the wrong type"
            t.want = "a class"
            t.got = type(ToolSearchTool)
            return [t]

        try:
            tool = ToolSearchTool(registry=tool_utils.ToolRegistry(), tool_index=None)
        except Exception as e:
            t.failed = True
            t.msg = "ToolSearchTool could not be created"
            t.want = "ToolSearchTool(registry, tool_index) to run without errors"
            t.got = f"Exception: {e}"
            return [t]

        description = getattr(tool, "description", None)
        if not isinstance(description, str) or description.strip() in ("", "None"):
            t.failed = True
            t.msg = "The tool_search description is missing"
            t.want = "Your tool `description` (string)"
            t.got = repr(description)
            return [t]
        cases = [t]

        verdict = _llm_judge(_DESCRIPTION_RUBRIC, description)
        if verdict is not None:
            # Trust an example only if the quoted text is really in the description
            example = str(verdict.get("example") or "").strip(" '\"")
            verdict["has_example"] = bool(example) and example.lower() in description.lower()
        return cases + _rubric_cases(
            verdict, description, _DESCRIPTION_CHECKS, "The tool_search description is incomplete"
        )

    print_feedback(g())


# ── Exercise 2: ToolOutputPruner ────────────────────────────────────────────

_DEFAULT_TOOLS_TO_PRUNE = ("read_email", "semantic_search", "ranked_lexical_search", "hybrid_search")
_LONG_TEXT = json.dumps({"body": "lorem ipsum " * 300})


def _call(call_id, name):
    return ResponseFunctionToolCall(
        type="function_call", id=f"fc_{call_id}", call_id=call_id, name=name, arguments="{}", status="completed",
    )


def _output(call_id, text):
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def _context():
    """Two messages, then six rounds of one tool call and its output. With the
    default tools_to_prune, c2, c4, c5, and c6 are prunable; with keep_recent=2,
    c2 and c4 are the older ones. c1 and c3 come from other tools."""
    outputs = [
        ("c1", "fetch_unread_emails", _LONG_TEXT[:2500]),
        ("c2", "read_email", _LONG_TEXT[:3000]),
        ("c3", "search_memory", '{"results": "1. [rule, user_direct] Archive every GitHub email."}'),
        ("c4", "hybrid_search", _LONG_TEXT[:1800]),
        ("c5", "read_email", '{"id": "email-010", "body": "Please enroll in MFA by Thursday."}'),
        ("c6", "semantic_search", _LONG_TEXT[:1200]),
    ]
    messages = [
        {"role": "system", "content": "You are an email assistant."},
        {"role": "user", "content": "Go through my unread inbox and handle each message."},
    ]
    for call_id, name, text in outputs:
        messages += [_call(call_id, name), _output(call_id, text)]
    return messages


def _batch_context():
    """Two messages, then one round that reads three emails at once."""
    messages = [
        {"role": "system", "content": "You are an email assistant."},
        {"role": "user", "content": "Go through my unread inbox and handle each message."},
    ]
    messages += [_call(f"r{n}", "read_email") for n in (1, 2, 3)]
    messages += [_output(f"r{n}", _LONG_TEXT[:1500 + n]) for n in (1, 2, 3)]
    return messages


def _placeholder_problems(original, new, cid, name):
    """Returns the requirements a replaced output doesn't meet, or an empty list."""
    text = new.get("output", "") if isinstance(new, dict) else ""
    problems = []
    if not isinstance(new, dict) or new.get("type") != "function_call_output" or new.get("call_id") != cid:
        problems.append(f"stays a tool output with type 'function_call_output' and call_id '{cid}'")
    if not isinstance(text, str) or len(text) >= 200 or text == original:
        problems.append("is a short placeholder (under 200 characters) instead of the original text")
    if not isinstance(text, str) or name not in text:
        problems.append(f"names the tool ({name})")
    if not isinstance(text, str) or "again" not in text.lower():
        problems.append("tells the agent it can call the tool again")
    return problems


def _changed(before, after):
    """Returns the call_ids of the tool outputs whose text changed."""
    return [b["call_id"] for b, a in zip(before, after)
            if agent_hooks.is_tool_output(b) and isinstance(a, dict) and b["output"] != a.get("output")]


def _run_prune(pruner, history):
    """Runs pruner.prune the way the agent does, with its console panels silenced."""
    alert, panel = console_output.out.print_alert, console_output.out.print_hook_output
    console_output.out.print_alert = console_output.out.print_hook_output = lambda *a, **k: None
    try:
        return pruner.prune(history, tracker=None, model="gpt-6-luna")
    finally:
        console_output.out.print_alert, console_output.out.print_hook_output = alert, panel


def test_tool_output_pruner(ToolOutputPruner):
    def g():
        t = test_case()
        if not isinstance(ToolOutputPruner, type):
            t.failed = True
            t.msg = "ToolOutputPruner has the wrong type"
            t.want = "a class"
            t.got = type(ToolOutputPruner)
            return [t]

        try:
            pruner = ToolOutputPruner(keep_recent=2, tools_to_prune=_DEFAULT_TOOLS_TO_PRUNE)
            before = _context()
            pruned = _run_prune(pruner, _context())
        except Exception as e:
            t.failed = True
            t.msg = "`prune` raised an error"
            t.want = "ToolOutputPruner(keep_recent=2, tools_to_prune=...).prune(history, tracker, model) to run without errors"
            t.got = f"Exception: {e}"
            return [t]
        if not isinstance(pruned, list) or len(pruned) != len(before):
            t.failed = True
            t.msg = "prune returned the wrong history"
            t.want = f"a list of {len(before)} messages, the same length as the history passed in"
            t.got = f"a list of {len(pruned)} messages" if isinstance(pruned, list) else type(pruned)
            return [t]
        cases = [t]

        # Untouched: every message except the older prunable outputs c2 and c4
        t = test_case()
        at = {m["call_id"]: i for i, m in enumerate(before) if agent_hooks.is_tool_output(m)}
        changed = [i for i in range(len(before)) if i not in (at["c2"], at["c4"]) and pruned[i] != before[i]]
        if changed:
            t.failed = True
            t.msg = "prune changed messages it should leave as they were"
            t.want = ("only the older outputs of the tools in tools_to_prune replaced. Messages, tool calls, the "
                      "newest `keep` prunable outputs, and the outputs of other tools stay unchanged")
            t.got = "changed: " + ", ".join(
                f"the output of {agent_hooks.get_tool_name(before, before[i])}" if agent_hooks.is_tool_output(before[i])
                else f"message {i}" for i in changed
            )
        cases.append(t)

        # Replaced: c2 and c4 get a short placeholder naming the tool and saying it can be called again
        for cid, name in (("c2", "read_email"), ("c4", "hybrid_search")):
            t = test_case()
            problems = _placeholder_problems(before[at[cid]]["output"], pruned[at[cid]], cid, name)
            if problems:
                t.failed = True
                t.msg = "prune did not replace an older output with a valid placeholder"
                t.want = f"the older {name} output replaced by a placeholder that " + "; ".join(problems)
                t.got = pruned[at[cid]]
            cases.append(t)

        # Only the tools named in tools_to_prune count: with read_email alone and keep_recent=1, only c2 goes
        t = test_case()
        try:
            changed = _changed(_context(), _run_prune(ToolOutputPruner(keep_recent=1, tools_to_prune=("read_email",)), _context()))
        except Exception as e:
            changed = f"Exception: {e}"
        if changed != ["c2"]:
            t.failed = True
            t.msg = "prune replaced the outputs of the wrong tools"
            t.want = ("with tools_to_prune=('read_email',) and keep_recent=1, only the older read_email output "
                      "(call_id c2) replaced, since only the tools in self.tools_to_prune count")
            t.got = f"replaced call_ids: {changed}"
        cases.append(t)

        # The latest round stays whole, and goes once the model has read it
        t = test_case()
        try:
            changed_now = _changed(_batch_context(), _run_prune(pruner, _batch_context()))
            later = _batch_context() + [_call("m1", "search_memory"), _output("m1", '{"results": "No memories found."}')]
            changed_later = _changed(later, _run_prune(pruner, copy.deepcopy(later)))
        except Exception as e:
            changed_now, changed_later = f"Exception: {e}", None
        if changed_now != [] or changed_later != ["r1"]:
            t.failed = True
            t.msg = "prune did not hold back the latest round of tool outputs"
            t.want = "the newest `keep` prunable outputs held back"
            t.got = f"replaced right after the round: {changed_now}; one round later: {changed_later}"
        cases.append(t)

        # A second call on an already-pruned history changes nothing
        t = test_case()
        try:
            again = _run_prune(pruner, copy.deepcopy(pruned))
        except Exception as e:
            again = f"Exception: {e}"
        if again != pruned:
            t.failed = True
            t.msg = "prune is not stable on a history it already pruned"
            t.want = "the same messages back when prune runs again on its own output"
            t.got = again if isinstance(again, str) else "some messages differ"
        cases.append(t)

        return cases

    print_feedback(g())


# ── Exercise 3: FULL_SYSTEM_PROMPT ──────────────────────────────────────────

_SECTION_HEADERS = ("# using the tool registry", "# memory", "# asking the user", "# cleared emails and documents")

_GUIDANCE_RUBRIC = (
    "You are grading the sections a student wrote to extend an email assistant's system prompt. The assistant has "
    "three tools: tool_search (loads the tools that act on emails or search documents), search_memory (reads "
    "stored rules and facts), and ask_user. Its context is pruned: older email text and document search results "
    "are replaced with a short placeholder. "
    "Answer with a JSON object: "
    '{"tool_search": bool, "search_memory": bool, "self_contained": bool, "ask_user": bool, "pruning": bool, '
    '"no_invention": bool}\n\n'
    "tool_search: true ONLY if it tells the agent it starts without the tools to act on emails and must call "
    "tool_search with a short description of what it needs before using one.\n"
    "search_memory: true ONLY if it tells the agent to call search_memory before acting on an email, or when a "
    "task involves a person, a project, or an earlier decision.\n"
    "self_contained: true ONLY if it says self-contained tasks (such as rewording text) need no memory search.\n"
    "ask_user: true ONLY if it says to call ask_user only when neither the guide nor memory settles a decision, "
    "with one specific question, and never about something memory already answers. False if it tells the agent "
    "to ask even when memory or the instructions already settle the decision. Applying this rule to every email, "
    "including automated notifications, is fine.\n"
    "pruning: true ONLY if it tells the agent that the text of emails it has read or of document search results "
    "may be replaced with a placeholder, and that it can get them back by reading the email again or running the "
    "search again.\n"
    "no_invention: true ONLY if it tells the agent never to invent facts or preferences."
)

_GUIDANCE_CHECKS = [
    ("tool_search", "guidance that the agent starts without the email tools and must call tool_search with a "
                    "short description before it uses one"),
    ("search_memory", "guidance to call search_memory before acting on an email, or when a person, project, or "
                      "earlier decision is involved"),
    ("self_contained", "guidance that self-contained tasks, such as rewording a sentence, need no memory search"),
    ("ask_user", "guidance to call ask_user only when neither the guide nor memory settles a decision, with one "
                 "specific question, and never about something memory already answers"),
    ("pruning", "guidance that older email text and document search results may be replaced with a placeholder, "
                "and that the agent can read the email again or run the search again"),
    ("no_invention", "guidance to never invent facts or preferences"),
]


def _starts_with_base_prompt(lowered):
    """The first and last lines of the provided _BASE_PROMPT, which comes first."""
    return (lowered.strip().startswith("you are an email assistant")
            and "list each email and the actions taken" in lowered)


def test_system_prompt(FULL_SYSTEM_PROMPT):
    def g():
        t = test_case()
        if not isinstance(FULL_SYSTEM_PROMPT, str):
            t.failed = True
            t.msg = "FULL_SYSTEM_PROMPT has the wrong type"
            t.want = "str"
            t.got = type(FULL_SYSTEM_PROMPT)
            return [t]
        cases = [t]

        lowered = FULL_SYSTEM_PROMPT.lower()

        # The provided base prompt comes first, unchanged
        t = test_case()
        if not _starts_with_base_prompt(lowered):
            t.failed = True
            t.msg = "FULL_SYSTEM_PROMPT does not start with the provided base prompt"
            t.want = "_BASE_PROMPT, unchanged, followed by _ADDITIONAL_GUIDANCE"
            t.got = FULL_SYSTEM_PROMPT[:300] + ("..." if len(FULL_SYSTEM_PROMPT) > 300 else "")
        cases.append(t)

        # The four section headers
        t = test_case()
        missing = [h for h in _SECTION_HEADERS if h not in lowered]
        if missing:
            t.failed = True
            t.msg = "The section headers in FULL_SYSTEM_PROMPT were changed"
            t.want = ("the four provided headers: # Using the tool registry, # Memory, "
                      "# Asking the user, # Cleared emails and documents")
            t.got = f"missing: {missing}"
            return [t]
        cases.append(t)

        # Split the guidance into its sections, by the text under each header,
        # taking the headers in the order they appear
        starts = sorted((lowered.find(h), h) for h in _SECTION_HEADERS)
        guidance = FULL_SYSTEM_PROMPT[starts[0][0]:].strip()
        bounds = [a for a, _ in starts[1:]] + [len(FULL_SYSTEM_PROMPT)]
        sections = {
            h: FULL_SYSTEM_PROMPT[a + len(h):b].strip()
            for (a, h), b in zip(starts, bounds)
        }

        t = test_case()
        empty = [h for h, text in sections.items() if not text or text == "None"]
        if empty:
            t.failed = True
            t.msg = "Some sections of the guidance are not written"
            t.want = "your own text under each of the four headers, replacing every 'None'"
            t.got = f"empty sections: {empty}"
            return [t]
        cases.append(t)

        t = test_case()
        text = " ".join(sections.values())
        cleaned = re.sub(r"\b(e\.g|i\.e|etc|vs)\.", "", text, flags=re.IGNORECASE)
        n_sentences = len([x for x in re.split(r"(?<=[.!?])\s+", cleaned) if x.strip()])
        if not 6 <= n_sentences <= 12:
            t.failed = True
            t.msg = "The guidance has the wrong length"
            t.want = "6 to 12 sentences across the four sections"
            t.got = f"{n_sentences} sentences"
        cases.append(t)

        t = test_case()
        unnamed = [name for name in ("tool_search", "search_memory", "ask_user") if name not in guidance]
        if unnamed:
            t.failed = True
            t.msg = "The guidance does not name every tool it covers"
            t.want = "tool_search, search_memory, and ask_user each mentioned by its exact name"
            t.got = f"not mentioned: {unnamed}"
        cases.append(t)

        # Save the OpenAI call until the checks above pass
        if any(c.failed for c in cases):
            return cases
        return cases + _rubric_cases(
            _llm_judge(_GUIDANCE_RUBRIC, guidance), guidance, _GUIDANCE_CHECKS, "The guidance is incomplete"
        )

    print_feedback(g())


# ── Exercise 4: the full agent ──────────────────────────────────────────────

_FULL_AGENT_TOOLS = ["ask_user", "fetch_unread_emails", "read_email", "search_memory", "tool_search"]


def _describe(obj):
    """What was passed, in words, instead of a repr like <ToolOutputPruner object at 0x7f...>."""
    if hasattr(obj, "__self__"):
        return f"the {obj.__name__} method of a {type(obj.__self__).__name__} object"
    if hasattr(obj, "__name__"):
        return obj.__name__
    return "None" if obj is None else f"a {type(obj).__name__} object"


def test_build_full_agent(agent):
    def g():
        t = test_case()
        if not isinstance(agent, base_agent.Agent):
            t.failed = True
            t.msg = "agent has the wrong type"
            t.want = base_agent.Agent
            t.got = type(agent)
            return [t]
        cases = [t]

        tools_ = getattr(agent, "tools", None) or []
        names = sorted(str(getattr(tool, "name", None)) for tool in tools_)
        search_tool = next((tool for tool in tools_ if getattr(tool, "name", None) == "tool_search"), None)
        prune_hook = agent.on_iteration_start
        write_hook = agent.on_run_end
        prompt = agent.system_prompt.lower() if isinstance(agent.system_prompt, str) else ""

        checks = [
            (
                names == _FULL_AGENT_TOOLS,
                "The agent was built with the wrong tools",
                "five tools: fetch_unread_emails_tool, read_email_tool, tool_search_tool, "
                "memory_search_tool, and ask_user_tool",
                f"tools named: {names}",
            ),
            (
                type(search_tool).__name__ == "ToolSearchTool"
                and getattr(search_tool, "registry", None) is not None
                and getattr(search_tool, "tool_index", None) is not None,
                "The agent's tool_search tool is not the one from Exercise 1",
                "tool_search_tool, the ToolSearchTool built with the registry and the tool index",
                _describe(search_tool),
            ),
            (
                _starts_with_base_prompt(prompt) and all(h in prompt for h in _SECTION_HEADERS),
                "The agent was built with the wrong system prompt",
                "FULL_SYSTEM_PROMPT, passed as is",
                agent.system_prompt if not isinstance(agent.system_prompt, str)
                else agent.system_prompt[:300] + ("..." if len(agent.system_prompt) > 300 else ""),
            ),
            (
                agent.on_run_start is agent_hooks.load_agents_md,
                "The agent's on_run_start hook is wrong",
                "load_agents_md_hook, which loads Agents.md before the run",
                _describe(agent.on_run_start),
            ),
            (
                getattr(prune_hook, "__name__", None) == "prune"
                and type(getattr(prune_hook, "__self__", None)).__name__ == "ToolOutputPruner",
                "The agent's on_iteration_start hook is wrong",
                "tool_output_pruner.prune, the method itself, passed without calling it",
                _describe(prune_hook),
            ),
            (
                getattr(write_hook, "__name__", None) == "write"
                and isinstance(getattr(write_hook, "__self__", None), agent_hooks.MemoryWriter),
                "The agent's on_run_end hook is wrong or missing",
                "memory_write_hook, the memory writer's write method",
                _describe(write_hook),
            ),
        ]
        for ok, msg, want, got in checks:
            t = test_case()
            if not ok:
                t.failed = True
                t.msg = msg
                t.want = want
                # repr so an empty value still shows up in the feedback
                t.got = got if got else repr(got)
            cases.append(t)
        return cases

    print_feedback(g())

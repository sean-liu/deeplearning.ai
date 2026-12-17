from typing import Literal

from pydantic import BaseModel

import console_output
import helper_utils


###################################################
################ Agents.md Loader #################
###################################################

def load_agents_md(path="Agents.md"):
    """
    Reads the curated, static guide file and returns it as a message for the
    agent to place right after its system prompt. Attached as an on_run_start
    hook, it runs once before every run.

    Args:
        path (str): Path to the guide file. Defaults to "Agents.md".

    Returns:
        messages (list): A single system message holding the guide.
    """
    # Read the whole guide file
    with open(path) as f:
        guide = f.read().strip()

    # Return the guide as a message of its own
    return [{"role": "system", "content": guide}]


###################################################
############ Memory Writer (from Lab 2) ###########
###################################################

class WriteDecision(BaseModel):
    """
    How one candidate memory fits with the store: added, used to update an
    existing record, or dropped.
    """
    action: Literal["ADD", "UPDATE", "NOOP"]
    mode: Literal["merge", "override"] | None = None
    target_id: str | None = None
    content: str | None = None
    reason: str


RECONCILE_PROMPT = """
You maintain an email assistant's long-term memory, avoiding duplicates and stale information. Compare each proposed memory with the most similar existing records, considering both content and metadata. Choose one action in this order:

1. **NOOP:** If an existing record already conveys everything the new memory says, even in different words or more broadly, make no changes. Rewording alone never justifies an update.
2. **UPDATE:** If a record concerns the same subject (e.g., person, sender, or email type), rewrite it while keeping its ID:

   * `override`: Use when the new memory contradicts, narrows, or adds an exception to the existing record. When there's conflict, preserve all unaffected information.
   * `merge`: Use otherwise, when the new memory adds details. Combine both into one record.
3. **ADD:** If no existing record concerns the same subject, store the new memory as a separate record, unchanged.

For UPDATE, set `target_id` to the existing record's ID, `content` to the revised text in standalone sentences, and `mode` to `override` or `merge`. Set these fields only for UPDATE. ADD stores the proposed memory exactly as provided.

**Source precedence:** `user_direct` > `user_indirect` > `model`. When same source instructions conflict, the newer instruction wins. Records created close together may originate from the same conversation.
"""


def reconcile(candidate, memory, client, model, n_results=3):
    """
    Phase 2: decides whether a candidate memory is added, updates an existing
    record, or is dropped, by comparing it with the records closest to it.

    Args:
        candidate (MemoryCandidate): The memory proposed in Phase 1.
        memory (Memory): The long-term memory to compare against.
        client (OpenAI): The client the decision call is made with.
        model (str): The model that makes the decision.
        n_results (int): How many related records to compare with. Defaults to 3.

    Returns:
        decision (WriteDecision): The decision for the candidate.
        related (list): The (MemoryRecord, distance) pairs it was compared with.
    """
    # Search with the candidate's own content as the query
    related = memory.memory_search(candidate.content, n_results=n_results)

    # Describe each related record by its content and metadata
    lines = [
        f"- {record.id} ({record.type}, {record.source}, created {helper_utils.describe_age(record.time_created)} ago, "
        f"distance {distance:.2f}): {record.content}"
        for record, distance in related
    ]
    prompt = (
        f"New memory ({candidate.type}, {candidate.source}, created just now): {candidate.content}\n\n"
        "Existing records:\n" + ("\n".join(lines) or "None")
    )

    response = client.responses.parse(
        model=model,
        instructions=RECONCILE_PROMPT,
        input=prompt,
        text_format=WriteDecision,
    )
    return response.output_parsed, related


class MemoryWriter:
    """
    The write path from Lab 2, invoked once at the end of every run: extracts
    candidate memories from the run (Phase 1), reconciles each with the store
    (Phase 2), and applies and logs every decision.
    """

    def __init__(self, memory, client, model):
        """
        Initializes the memory writer with the store it writes to.

        Args:
            memory (Memory): The long-term memory to reconcile with and write to.
            client (OpenAI): The client the reconciliation calls are made with.
            model (str): The model that makes the reconciliation decisions.
        """
        # Store the memory this writer reconciles with and writes to
        self.memory = memory
        # Store the client and model the reconciliation calls are made with
        self.client = client
        self.model = model
        # Every write decision this writer has made, NOOPs included
        self.log = []
        # Count the sessions this writer has handled, to label the log
        self.sessions = 0

    def log_decision(self, candidate, decision, related, run):
        """
        Adds one decision to the write log.

        Args:
            candidate (MemoryCandidate): The memory proposed in Phase 1.
            decision (WriteDecision): The decision Phase 2 made for it.
            related (list): The (MemoryRecord, distance) pairs it was compared with.
            run (str): A label for the session the decision belongs to.
        """
        self.log.append({
            "run": run,
            "candidate": candidate.content,
            "type": candidate.type,
            "source": candidate.source,
            "compared_with": ", ".join(f"{record.id} ({max(distance, 0):.2f})" for record, distance in related),
            "action": decision.action,
            "mode": decision.mode,
            "target_id": decision.target_id,
            "content": decision.content,
            "reason": decision.reason,
        })

    def write(self, user_query, agent_answer, context_tracker):
        """
        Extracts candidate memories from the run that just ended, reconciles
        each with the store, and applies and logs every decision.

        Args:
            user_query (str): The request the run started from.
            agent_answer (str): The agent's final answer.
            context_tracker (ContextTracker): The run's context, handed over by the agent.

        Returns:
            agent_answer (str): The agent's answer, unchanged.
        """
        self.sessions += 1

        # Announce the on_run_end hook has taken over
        console_output.out.print_alert(
            "INITIATING MEMORY WRITE",
            "Extracting candidate memories from the session and reconciling each with the store...",
            color="yellow",
        )

        # Phase 1: extract candidates from the run's history
        history = helper_utils.context_to_history(context_tracker)
        candidates = self.memory.extract_and_summarize_memory(history)

        for candidate in candidates:
            # Phase 2: decide how each candidate fits with the store
            decision, related = reconcile(candidate, self.memory, self.client, self.model)

            # Apply the decision
            if decision.action == "ADD":
                self.memory.store_memory(
                    candidate.content, memory_type=candidate.type, source=candidate.source,
                )
            elif decision.action == "UPDATE":
                self.memory.update_memory(
                    decision.target_id, decision.content,
                    memory_type=candidate.type, source=candidate.source,
                )

            # Log every decision, NOOPs included
            self.log_decision(candidate, decision, related, run=f"session {self.sessions}")

        # Announce the on_run_end hook has finished its work
        console_output.out.print_alert(
            "MEMORY WRITE COMPLETE",
            f"{len(candidates)} candidate(s) reconciled, and every decision added to the write log.",
            color="green",
        )

        # Display the on_run_end hook's output
        console_output.out.print_hook_output(
            "Agent on_run_end Hook",
            "Write Decisions",
            self.log[len(self.log) - len(candidates):],
        )

        # Return the agent's answer unchanged
        return agent_answer


###################################################
################# Pruning Helpers #################
###################################################

def is_tool_output(message):
    """
    Tells whether a message in the agent's context is a tool output.

    Tool outputs are the dictionaries the agent appends after running a tool,
    shaped as {"type": "function_call_output", "call_id": ..., "output": ...}.
    Everything else (system and user messages, and the tool calls the model
    made) is not.

    Args:
        message (dict | object): One item of the agent's context.

    Returns:
        is_output (bool): True when the message is a tool output.
    """
    return isinstance(message, dict) and message.get("type") == "function_call_output"


def get_tool_name(messages, tool_output):
    """
    Returns the name of the tool that produced a tool output, by finding the
    tool call that shares its call_id.

    Args:
        messages (list): The agent's context, holding the tool calls.
        tool_output (dict): One tool output from that context.

    Returns:
        name (str): The tool's name, or "unknown_tool" when no call matches.
    """
    for message in messages:
        if getattr(message, "type", None) == "function_call" and message.call_id == tool_output["call_id"]:
            return message.name
    return "unknown_tool"

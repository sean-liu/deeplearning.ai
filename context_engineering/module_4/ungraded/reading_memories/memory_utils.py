import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from tools import tool_utils


class MemoryRecord(BaseModel):
    """
    A single long-term memory record.

    Args:
        id (str): Unique identifier for this record in ChromaDB.
        content (str): The stored fact, rule, or artifact.
        type (Literal): One of "fact", "rule", or "artifact".
        source (Literal): One of "user_direct", "user_indirect", or "model".
        time_created (datetime): When this record was first written.
        last_accessed (datetime): When this record was last retrieved.
        access_count (int): How many times this record has been retrieved.
    """
    id: str
    content: str
    type: Literal["fact", "rule", "artifact"] = "fact"
    source: Literal["user_direct", "user_indirect", "model"] = "model"
    time_created: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0


class MemoryCandidate(BaseModel):
    """
    A memory proposed for writing, before it has been checked against the store.

    Args:
        content (str): The fact, rule, or artifact, as one self-contained sentence.
        type (Literal): One of "fact", "rule", or "artifact".
        source (Literal): One of "user_direct", "user_indirect", or "model".
    """
    content: str
    type: Literal["fact", "rule", "artifact"]
    source: Literal["user_direct", "user_indirect", "model"]


class MemoryCandidates(BaseModel):
    """
    Every memory proposed from one session. Empty when nothing is worth keeping.
    """
    candidates: list[MemoryCandidate]


EXTRACTION_PROMPT = """

Read the full session between a user and their email assistant and extract only information worth reusing in future sessions.

## What to extract

Prioritize the user's messages as evidence of what matters to remember. Answers given through `ask_user` count as user statements. Also inspect every email in the tool outputs for reusable facts about people or projects, even when the user discussed the same subject. 

Extract three types of memory:
- `fact`: Background about the user, their contacts, or their projects, including facts discovered in emails.
- `rule`: Instructions and preferences, including corrections, requests to stop, answers to the assistant's questions, and follow-ups the assistant should have anticipated.
- `artifact`: Concrete content worth reusing, such as an email written by the user or the key points of a long result or complex decision.

## What to skip

Exclude tool calls and confirmations, status updates, email requests themselves, memories merely retrieved from memory, the assistant's summaries and unconfirmed choices, and information relevant only to the current task. Assistant-generated drafts are not artifacts.

## How to write memories

Keep short facts and rules close to the original wording. Summarize longer content, including long user messages, to its key points.

Write each memory so it stands alone in a future session: name the people and things involved rather than using vague references like "he" or "this email". Preserve the user's intended scope, even if the assistant's question was narrower.

## Metadata

Assign each memory a `type` and `source`:
- `type`: `fact`, `rule`, or `artifact`, as defined above.
- `source`: `user_direct` for explicit user statements, `user_indirect` for preferences inferred from the user's messages, and `model` for information derived from the assistant's reasoning or tool outputs, including facts found in emails.

Return an empty list if nothing is worth keeping, including when the session only repeats information already in memory.
"""


class Memory:
    """
    Long-term memory backed by one ChromaDB collection, paired with a sparse
    index for hybrid search.

      - memory_search  : read, by hybrid search over meaning and keywords
      - extract_and_summarize_memory : asks the LLM which facts, rules, and artifacts of a session are worth keeping
      - store_memory   : write one new record, with its type, source, and access metadata
      - update_memory  : rewrite one existing record in place
    """

    def __init__(self, collection, openai_client, model="gpt-6-luna"):
        self.collection = collection
        self.openai_client = openai_client
        self.model = model

    def memory_search(self, query: str, n_results: int = 5) -> list[tuple[MemoryRecord, float]]:
        """
        Returns up to n_results records for the query, ranked by hybrid search:
        a dense leg that matches on meaning and a sparse leg that matches on
        keywords, fused into one ranking with Reciprocal Rank Fusion. Each
        record is paired with its distance from the query in the dense leg.
        """
        n_candidates = min(20, self.collection.count())
        if n_candidates == 0:
            return []

        # Dense leg: the records closest to the query in meaning
        dense = self.collection.query(
            query_texts=[query],
            n_results=n_candidates,
            include=["documents", "metadatas", "distances"],
        )
        dense_results = {
            "ids": dense["ids"][0],
            "documents": dense["documents"][0],
            "metadatas": dense["metadatas"][0],
        }
        distances = dict(zip(dense["ids"][0], dense["distances"][0]))

        # Sparse leg: the records that best match the query's keywords
        sparse_results = self.collection.sparse_search(query, n_results=n_candidates)

        # Fuse the two rankings into one
        ranked, doc_store = tool_utils.rrf(dense_results, sparse_results)

        records = []
        for record_id, _ in ranked[:n_results]:
            content, metadata = doc_store[record_id]
            now = datetime.now(timezone.utc)
            time_created = (
                datetime.fromisoformat(metadata["time_created"]) if "time_created" in metadata else now
            )
            last_accessed = (
                datetime.fromisoformat(metadata["last_accessed"]) if "last_accessed" in metadata else time_created
            )
            record = MemoryRecord(
                id=record_id,
                content=content,
                type=metadata.get("type", "fact"),
                source=metadata.get("source", "model"),
                time_created=time_created,
                last_accessed=last_accessed,
                access_count=metadata.get("access_count", 0),
            )
            # A record only the sparse leg found is as far from the query as the dense leg measures
            records.append((record, distances.get(record_id, 1.0)))

        return records

    def extract_and_summarize_memory(self, history: list[str]) -> list[MemoryCandidate]:
        """
        Asks the LLM what from a session is worth keeping, giving the user's
        messages the most weight, and returns each fact, rule, or artifact it
        finds as a candidate memory.
        """
        response = self.openai_client.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": "\n".join(history)},
            ],
            response_format=MemoryCandidates,
        )
        return response.choices[0].message.parsed.candidates

    def store_memory(
        self,
        content: str,
        metadata: dict = None,
        *,
        memory_type: str = "fact",
        source: str = "model",
        time_created: datetime = None,
        last_accessed: datetime = None,
        access_count: int = 0,
    ) -> str:
        """
        Writes one record to the collection and returns its id. The timestamp
        and count overrides let a record arrive with a realistic history.
        """
        record_id = f"mem_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc)

        final_metadata = dict(metadata or {})
        final_metadata["type"] = memory_type
        final_metadata["source"] = source
        final_metadata["time_created"] = (time_created or now).isoformat()
        final_metadata["last_accessed"] = (last_accessed or time_created or now).isoformat()
        final_metadata["access_count"] = access_count

        self.collection.add(ids=[record_id], documents=[content], metadatas=[final_metadata])
        return record_id

    def update_memory(
        self,
        record_id: str,
        content: str,
        *,
        memory_type: str,
        source: str,
        last_accessed: datetime = None,
    ) -> str:
        """
        Rewrites one existing record in place and returns its id. The record
        keeps its creation time and access count.
        """
        metadata = self.collection.get(ids=[record_id], include=["metadatas"])["metadatas"][0]
        metadata["type"] = memory_type
        metadata["source"] = source
        metadata["last_accessed"] = (last_accessed or datetime.now(timezone.utc)).isoformat()

        self.collection.update(ids=[record_id], documents=[content], metadatas=[metadata])
        return record_id


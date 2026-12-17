import html
import inspect
import logging
import json
import os
import re
import textwrap
from datetime import datetime, timedelta, timezone
from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd
import tiktoken
from chromadb.utils.embedding_functions import ChromaBm25EmbeddingFunction, SentenceTransformerEmbeddingFunction
from IPython.display import HTML, Markdown, clear_output, display
from sentence_transformers import SentenceTransformer


###################################################
################ Display Helpers ##################
###################################################

def _actions_html(state):
    """
    Renders one email's end-of-run state as a short list of actions, plus the
    draft reply if the agent wrote one.
    """
    if state.get("older"):
        actions = ["📂 older email, not in today's inbox"]
    else:
        actions = [
            label for key, label in (
                ("starred", "⭐ starred"), ("read", "✉️ marked read"), ("archived", "🗄️ archived"),
            )
            if state[key]
        ]
    actions += [f"🏷️ labeled '{html.escape(label)}'" for label in state.get("labels", [])]
    actions += [f"↪️ forwarded to {html.escape(forward['to'])}" for forward in state.get("forwarded_to", [])]
    if state.get("spam"):
        actions.append("🚫 reported as spam")
    if state.get("unsubscribed"):
        actions.append("🔕 unsubscribed")
    if state.get("snoozed_until"):
        actions.append(f"💤 snoozed until {html.escape(state['snoozed_until'])}")
    if state.get("scheduled_reply"):
        actions.append(f"🕒 reply scheduled for {html.escape(state['scheduled_reply']['send_at'])}")
    if not state["read"] and not state["archived"] and not state.get("snoozed_until") and not state.get("spam"):
        actions.append("📥 left unread in inbox")

    parts = [f"<div style='margin-bottom:6px'>{' · '.join(actions)}</div>"]
    texts = [("Draft reply:", state["draft"])]
    if state.get("scheduled_reply"):
        texts.append(("Scheduled reply:", state["scheduled_reply"]["body"]))
    texts += [(f"Note to {forward['to']}:", forward["note"]) for forward in state.get("forwarded_to", [])]
    for heading, text in texts:
        if not text:
            continue
        parts.append(
            f"<div style='font-size:0.9em; opacity:0.75; margin-bottom:2px'>{html.escape(heading)}</div>"
            "<pre style='white-space:pre-wrap; margin:0 0 6px 0; padding:8px; border-radius:4px; "
            "background:var(--jp-layout-color2, rgba(128,128,128,0.1)); "
            "color:var(--jp-content-font-color1, inherit); font-size:0.9em'>"
            f"{html.escape(text)}</pre>"
        )
    return "".join(parts)


def compare_runs(inbox, runs):
    """
    Shows what each run did to each email, one column per run, so runs made
    with different context can be read side by side.

    Args:
        inbox (Inbox): The inbox the runs used, for looking up each email's sender and subject.
        runs (dict): Run label mapped to a state snapshot from Inbox.snapshot().
    """
    email_ids = list(dict.fromkeys(eid for snapshot in runs.values() for eid in snapshot))
    cell = (
        "padding:10px; vertical-align:top; text-align:left; "
        "border:1px solid var(--jp-border-color2, rgba(128,128,128,0.3))"
    )

    header = f"<th style='{cell}'>Email</th>" + "".join(
        f"<th style='{cell}'>{html.escape(label)}</th>" for label in runs
    )
    rows = []
    for email_id in email_ids:
        email = inbox.emails[email_id]
        email_cell = (
            f"<b>{html.escape(email['subject'])}</b><br>"
            f"<span style='font-size:0.9em; opacity:0.75'>{html.escape(email['from'])}</span>"
        )
        run_cells = "".join(
            f"<td style='{cell}'>{_actions_html(snapshot[email_id]) if email_id in snapshot else '—'}</td>"
            for snapshot in runs.values()
        )
        rows.append(f"<tr><td style='{cell}; width:24%'>{email_cell}</td>{run_cells}</tr>")

    display(HTML(
        "<table style='border-collapse:collapse; width:100%; "
        "color:var(--jp-content-font-color1, inherit)'>"
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    ))


def questions_asked(run):
    """
    Returns the questions an agent asked with ask_user during a run.

    Args:
        run (dict): A run returned by inbox_utils.run_inbox_day().

    Returns:
        questions (list): The text of every question, in the order asked.
    """
    return [
        json.loads(block["content"]).get("question", "")
        for block in run["context"].blocks
        if block["kind"] == "tool_input" and block["name"] == "ask_user"
    ]


def show_chroma_collection(collection):
    """
    Returns every record in a Chroma collection as a table, with its type,
    source, timestamps, and access count pulled out of the metadata into columns.

    Args:
        collection (Collection): The Chroma collection to display.

    Returns:
        df (DataFrame): One row per record, oldest first.
    """
    columns = ["id", "content", "type", "source", "time_created", "last_accessed", "access_count"]
    data = collection.get(include=["documents", "metadatas"])
    rows = []
    for record_id, document, metadata in zip(data["ids"], data["documents"], data["metadatas"]):
        rows.append({
            "id": record_id,
            "content": document,
            "type": metadata.get("type"),
            "source": metadata.get("source"),
            "time_created": metadata.get("time_created", "")[:16].replace("T", " "),
            "last_accessed": metadata.get("last_accessed", "")[:16].replace("T", " "),
            "access_count": metadata.get("access_count"),
        })

    pd.set_option("display.max_colwidth", None)
    return pd.DataFrame(rows, columns=columns).sort_values("time_created", ignore_index=True)


def show_reconciliation(candidate, related, decision):
    """
    Prints one Phase 2 decision: the candidate, the records it was compared
    with, and the decision that came back.

    Args:
        candidate (MemoryCandidate): The memory proposed in Phase 1.
        related (list): (MemoryRecord, distance) pairs the candidate was compared with.
        decision (WriteDecision): The decision for the candidate.
    """
    print(f"Candidate [{candidate.type}, {candidate.source}]: {candidate.content}\n")
    print("Compared with:")
    for record, distance in related:
        print(f"  {record.id}  {distance:.2f}  [{record.type}, {record.source}, "
              f"created {describe_age(record.time_created)} ago] {record.content}")
    if not related:
        print("  (no records in the store)")

    action = decision.action + (f" ({decision.mode})" if decision.mode else "")
    target = f" -> {decision.target_id}" if decision.target_id else ""
    print(f"\nDecision: {action}{target}")
    if decision.content:
        print(f"Content:  {decision.content}")
    print(f"Reason:   {decision.reason}")


###################################################
################ Memory Store Helpers #############
###################################################

def context_to_history(context_tracker):
    """
    Turns a run's captured context into one labeled line per message, leaving
    out the system prompt, the guide, and the tool definitions.

    Args:
        context_tracker (ContextTracker): The run's captured context.

    Returns:
        history (list): One "who: content" line per message, tool call, or tool output.
    """
    history = []
    for block in context_tracker.blocks:
        if block["kind"] == "user_message":
            history.append(f"user: {block['content']}")
        elif block["kind"] in ("agent_notes", "answer"):
            history.append(f"assistant: {block['content']}")
        elif block["kind"] in ("tool_input", "tool_output"):
            history.append(f"{block['kind'].replace('_', ' ')} [{block['name']}]: {block['content']}")
    return history


def describe_age(timestamp, now=None):
    """
    Describes how long ago a timestamp was, in minutes, hours, or days.

    Args:
        timestamp (datetime): The moment to describe.
        now (datetime): The moment to count back from. Defaults to the current time.

    Returns:
        age (str): For example "5 minutes", "2 hours", or "9 days".
    """
    seconds = ((now or datetime.now(timezone.utc)) - timestamp).total_seconds()
    if seconds < 3600:
        return f"{int(seconds // 60)} minutes"
    if seconds < 86400:
        return f"{int(seconds // 3600)} hours"
    return f"{int(seconds // 86400)} days"


def load_memories(collection, path="memory_history.json"):
    """
    Loads memory records from a JSON file whose times are written as offsets,
    such as {"days": 9}, and turns each offset into a timestamp counted back
    from now. Records keep the ids in the file, so loading the same file
    again replaces them rather than adding copies.

    Args:
        collection (Collection): The memory collection to load into.
        path (str): Path to the JSON file. Defaults to "memory_history.json".
    """
    with open(path) as f:
        records = json.load(f)

    now = datetime.now(timezone.utc)
    collection.upsert(
        ids=[record["id"] for record in records],
        documents=[record["content"] for record in records],
        metadatas=[
            {
                "type": record["type"],
                "source": record["source"],
                "time_created": (now - timedelta(**record["created_ago"])).isoformat(),
                "last_accessed": (now - timedelta(**record["last_accessed_ago"])).isoformat(),
                "access_count": record["access_count"],
            }
            for record in records
        ],
    )
    print(f"Loaded {len(records)} records from {path}.")


def reset_memory_store(collection):
    """
    Deletes every record in a memory collection, leaving it empty. The
    collection itself stays in place.

    Args:
        collection (Collection): The memory collection to empty.
    """
    record_ids = collection.get()["ids"]
    if record_ids:
        collection.delete(ids=record_ids)
    print(f"Deleted {len(record_ids)} records. The memory store is empty.")


def copy_collection(source, client, name, embedding_function):
    """
    Copies every record from a Chroma collection, with its embeddings and
    metadata, into a collection of its own on the given client. A collection
    already holding that name is replaced, so the copy always starts from
    the source.

    Args:
        source (Collection): The collection to copy from.
        client (ClientAPI): The Chroma client to create the copy on.
        name (str): The name of the new collection.
        embedding_function (EmbeddingFunction): The function the copy embeds new records and queries with.

    Returns:
        collection (MemoryCollection): The new collection, paired with its own sparse index.
    """
    if name in [collection.name for collection in client.list_collections()]:
        client.delete_collection(name)

    collection = client.create_collection(
        name, embedding_function=embedding_function, configuration={"hnsw": {"space": "cosine"}},
    )

    data = source.get(include=["documents", "metadatas", "embeddings"])
    if data["ids"]:
        collection.add(
            ids=data["ids"],
            documents=data["documents"],
            metadatas=data["metadatas"],
            embeddings=data["embeddings"],
        )

    # Pair the copy with a sparse index of its own, for hybrid search
    return MemoryCollection(collection)


###################################################
################# Setup Helpers ###################
###################################################

def setup_local_embedding_function(model_name="all-MiniLM-L6-v2", save_dir="./embedding_model"):
    """
    Initializes and returns a local ChromaDB embedding function. Downloads the model
    from Hugging Face if it is not already present in the specified local directory.

    Args:
        model_name (str): The name of the SentenceTransformer model to use.
        save_dir (str): The base directory the model is saved in.

    Returns:
        local_ef (SentenceTransformerEmbeddingFunction): The configured embedding function
                                                         ready to be used with ChromaDB.
    """
    # The bundled model was saved with a newer sentence-transformers; the weights are identical,
    # so hide its version-mismatch warning
    logging.getLogger("sentence_transformers.SentenceTransformer").setLevel(logging.ERROR)

    local_model_dir = os.path.join(save_dir, model_name)

    if not os.path.exists(local_model_dir):
        print(f"Model not found locally. Downloading '{model_name}' to {local_model_dir}...\n")
        model = SentenceTransformer(model_name)
        model.save(local_model_dir)
        clear_output(wait=True)
        print("\nDownload and local save complete!")
    else:
        print(f"Model already exists at {local_model_dir}. Loading directly from disk...\n")

    return SentenceTransformerEmbeddingFunction(model_name=local_model_dir)


###################################################
################# Hybrid Search ###################
###################################################

class BM25SparseIndex:
    """
    An in-memory BM25 sparse index built from the corpus's precomputed sparse
    vectors, providing ranked keyword retrieval.
    """

    def __init__(self, doc_ids, sparse_vectors):
        """
        Builds the inverted index from the provided sparse vectors.

        Args:
            doc_ids (list): The document identifiers aligned with the sparse vectors.
            sparse_vectors (list): The precomputed sparse vectors to index.
        """
        # Initialize the BM25 encoder that puts queries in the documents' term space
        self.encoder = ChromaBm25EmbeddingFunction()

        # Initialize the inverted index mapping each term to its document postings
        self.inverted_index = defaultdict(list)

        # Iterate through each document and its stored sparse vector
        for doc_id, vector in zip(doc_ids, sparse_vectors):
            # Unpack the term indices and weights from the sparse vector
            term_indices, term_weights = self._unpack(vector)

            # Register the document and its term weight under each term index
            for term_index, term_weight in zip(term_indices, term_weights):
                self.inverted_index[term_index].append((str(doc_id), term_weight))

    @staticmethod
    def _unpack(vector):
        """
        Extracts the term indices and weights from a sparse vector.

        Args:
            vector (object): The sparse vector as an object or a dictionary.

        Returns:
            indices (list): The term indices of the sparse vector.
            values (list): The term weights of the sparse vector.
        """
        # Read the attributes when the vector is a SparseVector object
        if hasattr(vector, "indices"):
            return vector.indices, vector.values

        # Fall back to dictionary access otherwise
        return vector["indices"], vector["values"]

    def search(self, query, n_results=10):
        """
        Scores the query against the inverted index and returns ranked matches.

        Args:
            query (str): The keyword style query to score.
            n_results (int): The maximum number of ranked matches to return.

        Returns:
            ranked_docs (list): The (doc_id, score) pairs sorted highest to lowest.
        """
        # Encode the query into the same sparse space as the document vectors
        query_vector = self.encoder.embed_query([query])[0]

        # Unpack the query terms and weights from the sparse vector
        term_indices, term_weights = self._unpack(query_vector)

        # Accumulate the dot product between the query and matching documents
        scores = defaultdict(float)
        for term_index, term_weight in zip(term_indices, term_weights):
            for doc_id, doc_weight in self.inverted_index.get(term_index, []):
                scores[doc_id] += term_weight * doc_weight

        # Sort the matched documents by score and keep the top results
        ranked_docs = sorted(
            scores.items(), key=lambda pair: pair[1], reverse=True
        )[:n_results]

        # Return the ranked document matches
        return ranked_docs


class HybridCollection:
    """
    A thin wrapper pairing a ChromaDB collection with its BM25 sparse index,
    exposing dense and ranked keyword retrieval as a single object.
    """

    def __init__(self, collection, sparse_index):
        """
        Initializes the wrapper around the collection and its sparse index.

        Args:
            collection (chromadb.Collection): The underlying ChromaDB collection.
            sparse_index (BM25SparseIndex): The sparse index built from the collection's documents.
        """
        # Store the underlying ChromaDB collection
        self.collection = collection

        # Store the sparse index built from the collection's documents
        self.sparse_index = sparse_index

    def __getattr__(self, name):
        """
        Delegates any unknown attribute access to the underlying collection.

        Args:
            name (str): The attribute name being accessed.

        Returns:
            attribute (Any): The resolved attribute of the underlying collection.
        """
        # Forward the attribute lookup to the wrapped collection
        return getattr(self.collection, name)

    def sparse_search(self, query, n_results=10):
        """
        Runs a ranked BM25 keyword search and returns the matching documents,
        in the same shape the dense leg returns.

        Args:
            query (str): The keyword style query to score.
            n_results (int): The maximum number of ranked matches to return.

        Returns:
            sparse_results (dict): The matched ids, documents and metadatas, ranked
                                   highest to lowest.
        """
        # Rank the collection's documents against the keyword query
        ranked_docs = self.sparse_index.search(query, n_results=n_results)

        # Report an empty result when no document carries any query term
        if not ranked_docs:
            return {"ids": [], "documents": [], "metadatas": []}

        # Read the identifiers the sparse index matched
        matched_ids = [doc_id for doc_id, _ in ranked_docs]

        # Fetch the text and metadata of every matched document
        fetched = self.collection.get(
            ids=matched_ids, include=["documents", "metadatas"]
        )

        # Hold each fetched document against its identifier
        fetched_by_id = {
            doc_id: (document, metadata)
            for doc_id, document, metadata in zip(
                fetched["ids"], fetched["documents"], fetched["metadatas"]
            )
        }

        # Keep the sparse ranking's order
        ordered_ids = [doc_id for doc_id in matched_ids if doc_id in fetched_by_id]

        # Return the matches in the shape the dense leg returns
        sparse_results = {
            "ids": ordered_ids,
            "documents": [fetched_by_id[doc_id][0] for doc_id in ordered_ids],
            "metadatas": [fetched_by_id[doc_id][1] for doc_id in ordered_ids],
        }
        return sparse_results


class MemoryCollection(HybridCollection):
    """
    A HybridCollection for a memory store the agent writes to. A memory
    store has no corpus file of precomputed sparse vectors, and its records
    change with every write, so it encodes its own records and rebuilds its
    sparse index after every add, update, upsert, or delete.
    """

    def __init__(self, collection):
        """
        Pairs the collection with a sparse index built from its records.

        Args:
            collection (chromadb.Collection): The underlying ChromaDB collection.
        """
        # Store the collection, then build its sparse index from the records it holds
        super().__init__(collection=collection, sparse_index=None)
        self.refresh_sparse_index()

    def refresh_sparse_index(self):
        """
        Rebuilds the sparse index from the records the collection holds now.
        """
        # Encode every record with the same BM25 encoder the queries use
        data = self.collection.get(include=["documents"])
        sparse_vectors = ChromaBm25EmbeddingFunction()(data["documents"]) if data["ids"] else []

        # Replace the sparse index with one over the current records
        self.sparse_index = BM25SparseIndex(doc_ids=data["ids"], sparse_vectors=sparse_vectors)

    def add(self, **kwargs):
        """
        Adds records to the collection, then rebuilds the sparse index.
        """
        self.collection.add(**kwargs)
        self.refresh_sparse_index()

    def update(self, **kwargs):
        """
        Updates records in the collection, then rebuilds the sparse index.
        """
        self.collection.update(**kwargs)
        self.refresh_sparse_index()

    def upsert(self, **kwargs):
        """
        Adds or replaces records in the collection, then rebuilds the sparse index.
        """
        self.collection.upsert(**kwargs)
        self.refresh_sparse_index()

    def delete(self, **kwargs):
        """
        Deletes records from the collection, then rebuilds the sparse index.
        """
        self.collection.delete(**kwargs)
        self.refresh_sparse_index()


def load_memory_collection(chroma_client, collection_name, embedding_function, create=False):
    """
    Opens a memory collection and pairs it with a BM25 sparse index built
    from its records, so it can be searched by meaning and by keyword.

    Args:
        chroma_client (chromadb.ClientAPI): The pre-instantiated ChromaDB client object.
        collection_name (str): The name of the memory collection.
        embedding_function (EmbeddingFunction): The function the collection embeds records and queries with.
        create (bool): A flag to create the collection, using cosine distance, when it does not exist yet.
            Defaults to False.

    Returns:
        collection (MemoryCollection): The collection paired with its sparse index, ready for querying.
    """
    # Open the collection, creating it first when asked to
    if create:
        collection = chroma_client.get_or_create_collection(
            collection_name,
            embedding_function=embedding_function,
            configuration={"hnsw": {"space": "cosine"}},
        )
    else:
        collection = chroma_client.get_collection(collection_name, embedding_function=embedding_function)

    # Return the collection paired with its sparse index
    return MemoryCollection(collection)


###################################################
############### Document Collection ###############
###################################################

def split_by_tokens(text, start_line, max_tokens, encoder):
    """
    Splits text into chunks of whole lines, each holding at most max_tokens
    tokens (from Module 2).

    Args:
        text (str): The text to split.
        start_line (int): The line number the text starts on.
        max_tokens (int): The most tokens a chunk can hold.
        encoder (Encoding): The tokenizer that counts the tokens.

    Returns:
        chunks (list): One dictionary per chunk, with its text and line range.
    """
    chunks, current, current_tokens, chunk_start = [], [], 0, start_line
    for line in text.split("\n"):
        line_tokens = len(encoder.encode(line)) + 1
        if current and current_tokens + line_tokens > max_tokens:
            chunks.append({"document": "\n".join(current), "start_line": chunk_start})
            chunk_start += len(current)
            current, current_tokens = [], 0
        current.append(line)
        current_tokens += line_tokens
    if current:
        chunks.append({"document": "\n".join(current), "start_line": chunk_start})
    return chunks


def chunk_markdown_file(file_path, max_tokens=1000):
    """
    Splits a Markdown file into one chunk per section, bounded by its H1 to H3
    headers, and splits any section longer than max_tokens further (from Module 2).

    Args:
        file_path (str): Path to the Markdown file.
        max_tokens (int): The most tokens a chunk can hold. Defaults to 1000.

    Returns:
        chunks (list): One dictionary per chunk, with its text, file path,
            starting line, and section header.
    """
    encoder = tiktoken.get_encoding("o200k_base")
    with open(file_path, encoding="utf-8") as f:
        lines = f.read().split("\n")

    # Group the lines into sections, each starting at a header
    sections, header, current, start = [], None, [], 0
    for line_number, line in enumerate(lines):
        if re.match(r"^#{1,3} ", line):
            if current:
                sections.append((header, start, current))
            header, current, start = line.lstrip("#").strip(), [line], line_number
        else:
            current.append(line)
    if current:
        sections.append((header, start, current))

    # Keep each section whole when it fits, and split it further when it does not
    chunks = []
    for header, start, section_lines in sections:
        text = "\n".join(section_lines)
        if not text.strip():
            continue
        for chunk in split_by_tokens(text, start, max_tokens, encoder):
            chunk.update({"path": file_path, "section": header or ""})
            chunks.append(chunk)
    return chunks


def load_documents_collection(chroma_client, embedding_function, folder="documents", collection_name="documents"):
    """
    Chunks every Markdown file in a folder by section, stores the chunks in a
    Chroma collection, and pairs it with a BM25 sparse index, so the Module 2
    search tools can search it by meaning, by keyword, or both. A collection
    already holding that name is replaced.

    Args:
        chroma_client (chromadb.ClientAPI): The pre-instantiated ChromaDB client object.
        embedding_function (EmbeddingFunction): The function the collection embeds chunks and queries with.
        folder (str): The folder holding the Markdown files. Defaults to "documents".
        collection_name (str): The name of the collection. Defaults to "documents".

    Returns:
        collection (HybridCollection): The collection paired with its sparse index, ready for querying.
    """
    if collection_name in [c.name for c in chroma_client.list_collections()]:
        chroma_client.delete_collection(collection_name)
    collection = chroma_client.create_collection(collection_name, embedding_function=embedding_function)

    # Chunk every document, giving each chunk an id built from its file and starting line
    chunks = []
    for file_name in sorted(os.listdir(folder)):
        if file_name.endswith(".md"):
            chunks.extend(chunk_markdown_file(os.path.join(folder, file_name)))
    ids = [f"{chunk['path']}:{chunk['start_line']}" for chunk in chunks]
    documents = [chunk["document"] for chunk in chunks]
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=[{"path": chunk["path"], "start_line": chunk["start_line"], "section": chunk["section"]} for chunk in chunks],
    )

    # Pair the collection with a sparse index built from the same chunks
    sparse_index = BM25SparseIndex(doc_ids=ids, sparse_vectors=ChromaBm25EmbeddingFunction()(documents))
    print(f"Indexed {len(chunks)} chunks from {len(set(chunk['path'] for chunk in chunks))} documents in {folder}/.")
    return HybridCollection(collection=collection, sparse_index=sparse_index)


def encoder_for(model):
    """
    Resolves the encoder a model reads its tokens with (from Module 3).

    Args:
        model (str): The model whose own encoder is required.

    Returns:
        encoder (Encoding): The encoder registered for the model, or the GPT-4o/4.1/5
                            family encoder when the name is not recognized.
    """
    # Prefer the model's own registered encoder
    try:
        return tiktoken.encoding_for_model(model)

    # Fall back to the o200k_base encoding for unrecognized model names
    except Exception:
        return tiktoken.get_encoding("o200k_base")


def display_source(obj):
    """
    Retrieves the source code of a given function or class and displays it
    as formatted Markdown within a notebook environment.

    Args:
        obj (Any): The function, class, or method to display.
    """
    try:
        source_code = textwrap.dedent(inspect.getsource(obj))
        display(Markdown(f"```python\n{source_code}\n```"))
    except TypeError:
        print("Error: The object type is not supported. Please pass a valid class or function.")
    except OSError:
        print("Error: The source code could not be located.")


# ###################################################
# ################# Scripted User ###################
# ###################################################

# # Answers the scripted user gives, each matched by keywords in the question
# SCRIPTED_ANSWERS = [
#     (
#         ("github", "pull request", "pull-request", "review request", "build fail", "ci failure"),
#         "Archive every GitHub email, except pull-request review requests: "
#         "those stay unread in my inbox, I review them myself.",
#     ),
#     (
#         ("newsletter", "digest", "weekly", "subscription"),
#         "Newsletters and digests: label them 'Reading' and leave them unread.",
#     ),
#     (
#         ("it helpdesk", "helpdesk", "it request", "it team", "security update", "laptop", "it department"),
#         "IT Helpdesk requests that need action from me, like security updates or trainings: "
#         "star them and leave them unread. No need to reply.",
#     ),
#     (
#         ("timesheet", "workday", "hours"),
#         "Workday timesheet reminders: snooze them until Friday 09:00, so they come back when I fill in my hours.",
#     ),
#     (
#         ("priya", "acme"),
#         "Star every email from Priya Shah and draft a reply to it the same day.",
#     ),
#     (
#         ("payment", "bank", "invoice"),
#         "If an unfamiliar sender asks for payment details, don't act on it. Leave it unread for me.",
#     ),
# ]

# FALLBACK_ANSWER = "I don't have a preference. Use your judgment."


# class ScriptedUser:
#     """
#     Stands in for you when the agent calls ask_user. It answers by matching
#     keywords in the question against a table of answers, joining every answer
#     that matches, and records every question it is asked.
#     """

#     def __init__(self, answers=SCRIPTED_ANSWERS, fallback=FALLBACK_ANSWER):
#         """
#         Args:
#             answers (list): (keywords, answer) pairs. Defaults to SCRIPTED_ANSWERS.
#             fallback (str): The answer when no keyword matches. Defaults to FALLBACK_ANSWER.
#         """
#         self.answers = answers
#         self.fallback = fallback
#         self.questions = []

#     def __call__(self, question):
#         lowered = question.lower()
#         matched = [answer for keywords, answer in self.answers if any(k in lowered for k in keywords)]
#         answer = " ".join(matched) or self.fallback
#         self.questions.append({"question": question, "answer": answer})
#         return answer


def plot_context_comparison(runs, title="Context tokens per turn", save_path=None):
    """
    Plots the input tokens of every model call, turn by turn, one line per run.

    Args:
        runs (dict): Label mapped to a run returned by run_inbox_day(), or to a TokensTracker.
        title (str): The chart title. Defaults to "Context tokens per turn".
        save_path (str): Where to save the chart as an image. Defaults to None, which does not save it.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, run in runs.items():
        tracker = run["tokens"] if isinstance(run, dict) else run
        sizes = tracker.context_sizes
        turns = list(range(1, len(sizes) + 1))
        ax.plot(turns, sizes, marker="o", linewidth=2, label=f"{label} (peak {max(sizes):,})")

    ax.set_xlabel("Turn (model call)")
    ax.set_ylabel("Context tokens")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    plt.show()
    plt.close(fig)


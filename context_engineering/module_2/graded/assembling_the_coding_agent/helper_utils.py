"""
Assignment helper utilities.

This module holds the repo/ingestion pipeline shared across the M2 labs
(agentic search + tool registries). The `Tool`/`ToolRegistry` base classes
live in `tools/tool_utils.py` and the `Agent` lives in
`base_agent/base_agent.py`, matching the same file layout as the labs.
"""

from __future__ import annotations

import os
import re
import subprocess
import uuid
from collections import defaultdict
from pathlib import Path

import pandas as pd
import tiktoken
import tree_sitter_python as tspython
from tree_sitter import Language, Parser

import inspect

from IPython.display import Markdown, display


# ── Repo setup ────────────────────────────────────────────────────────────────

def clone_repo(url: str, path: str) -> None:
    """Clone a repository to path if it doesn't already exist."""
    if not os.path.exists(path):
        subprocess.run(["git", "clone", url, path], check=True)
        print(f"Cloned {url} to {path}")
    else:
        print(f"Repository already exists at {path}")


def setup_local_embedding_function(model_name: str = "all-MiniLM-L6-v2", save_dir: str = "./embedding_model"):
    """
    Return a local ChromaDB embedding function, downloading the model from
    Hugging Face the first time and loading it from disk afterward.
    """
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    from sentence_transformers import SentenceTransformer

    local_model_dir = os.path.join(save_dir, model_name)

    if not os.path.exists(local_model_dir):
        print(f"Model not found locally. Downloading '{model_name}' to {local_model_dir}...")
        model = SentenceTransformer(model_name)
        model.save(local_model_dir)
        print("Download and local save complete!")
    else:
        print(f"Model already exists at {local_model_dir}. Loading directly from disk...")

    return SentenceTransformerEmbeddingFunction(model_name=local_model_dir)


# ── Ingestion pipeline (provided) ───────────────────────────────────────────
# Ported from the M2 agentic-search lab: AST-chunked Python + header-chunked
# Markdown, both loaded into a single collection. Nothing here is graded —
# the assignment's exercises start once a populated collection exists.

try:
    _encoder = tiktoken.encoding_for_model("text-embedding-3-small")
except KeyError:
    _encoder = tiktoken.get_encoding("cl100k_base")


def _collect_tree_nodes(node, wanted_types, parents=None):
    """Recursively collect AST nodes of the given types."""
    if parents is None:
        parents = []
    results = []
    if node.type in wanted_types:
        results.append({"node": node, "parents": list(parents)})
    else:
        new_parents = parents + [node]
        for child in node.children:
            results.extend(_collect_tree_nodes(child, wanted_types, new_parents))
    return results


def _split(src, start_line, max_tokens, encoder):
    """Split source text into token-limited chunks, one per accumulated block of lines."""
    if not src.strip():
        return []
    lines = src.split("\n")
    nl_tokens = len(encoder.encode("\n"))
    current_lines, current_tokens, split_start, splits = [], 0, start_line, []

    def flush():
        if not current_lines:
            return
        splits.append({
            "id": str(uuid.uuid4()),
            "document": "\n".join(current_lines),
            "start_line": split_start,
            "end_line": split_start + len(current_lines) - 1,
        })

    for line in lines:
        line_tokens = len(encoder.encode(line)) + nl_tokens
        if (current_tokens + line_tokens > max_tokens) and current_lines:
            flush()
            split_start += len(current_lines)
            current_lines, current_tokens = [], 0
        current_lines.append(line)
        current_tokens += line_tokens
    if current_lines:
        flush()
    return splits


def _chunk_python_file(file_path, max_tokens=1000):
    """Parse a Python file with tree-sitter and chunk it along function/class boundaries."""
    py_language = Language(tspython.language())
    parser = Parser(py_language)
    with open(file_path, "rb") as f:
        source_bytes = f.read()
    tree = parser.parse(source_bytes)
    wanted_types = {"function_definition", "class_definition"}
    nodes = _collect_tree_nodes(tree.root_node, wanted_types)
    nodes.sort(key=lambda x: x["node"].start_byte)

    chunks, cursor = [], 0
    for item in nodes:
        node = item["node"]
        if cursor < node.start_byte:
            gap_str = source_bytes[cursor:node.start_byte].decode("utf8")
            for c in _split(gap_str, node.start_point[0], max_tokens, _encoder):
                c.update({"path": file_path, "symbol": None, "chunk_type": "gap"})
                chunks.append(c)
        node_str = source_bytes[node.start_byte:node.end_byte].decode("utf8")
        name_node = next((c for c in node.children if c.type == "identifier"), None)
        symbol = source_bytes[name_node.start_byte:name_node.end_byte].decode("utf8") if name_node else None
        for c in _split(node_str, node.start_point[0], max_tokens, _encoder):
            c.update({"symbol": symbol, "path": file_path, "chunk_type": node.type})
            chunks.append(c)
        cursor = node.end_byte

    if cursor < len(source_bytes):
        remaining = source_bytes[cursor:].decode("utf8")
        last_line = nodes[-1]["node"].end_point[0] if nodes else 0
        for c in _split(remaining, last_line, max_tokens, _encoder):
            c.update({"path": file_path, "symbol": None, "chunk_type": "gap"})
            chunks.append(c)
    return chunks


def _chunk_markdown_file(file_path, max_tokens=1000):
    """Split a Markdown file into header-bounded sections (H1-H3)."""
    with open(file_path, "r", encoding="utf-8") as f:
        source = f.read()

    sections = []
    current_header, current_lines, current_start = None, [], 0
    for lineno, line in enumerate(source.split("\n")):
        if re.match(r"^#{1,3} ", line):
            if current_lines:
                sections.append((current_header, current_start, current_lines))
            current_header = line.lstrip("#").strip()
            current_lines = [line]
            current_start = lineno
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_header, current_start, current_lines))

    chunks = []
    for header, start_line, lines in sections:
        text = "\n".join(lines)
        if not text.strip():
            continue
        if len(_encoder.encode(text)) <= max_tokens:
            splits = [{
                "id": str(uuid.uuid4()),
                "document": text,
                "start_line": start_line,
                "end_line": start_line + len(lines) - 1,
            }]
        else:
            splits = _split(text, start_line, max_tokens, _encoder)
        for c in splits:
            c.update({"path": file_path, "symbol": header, "chunk_type": "markdown_section"})
            chunks.append(c)
    return chunks


def _add_batch(collection, buffer):
    """Add a batch of chunk dicts to a Chroma collection."""
    if not buffer:
        return
    ids = [c["id"] for c in buffer]
    documents = [c["document"] for c in buffer]
    metadatas = [
        {k: v for k, v in c.items() if k not in ("id", "document") and v is not None}
        for c in buffer
    ]
    collection.add(ids=ids, documents=documents, metadatas=metadatas)


# ── Sparse retrieval (provided) ─────────────────────────────────────────────
# Ported from the M2 agentic-search lab: an in-memory BM25 sparse index built
# by encoding the collection's chunks locally, plus a thin wrapper that pairs
# it with the Chroma collection so dense and ranked-keyword retrieval sit on
# one object. `ranked_lexical_search` and `hybrid_search` both use this.

class BM25SparseIndex:
    """
    An in-memory BM25 sparse index built by encoding a collection's chunks
    locally, providing ranked keyword retrieval.
    """

    def __init__(self, chunk_ids, chunks):
        """
        Builds the inverted index by sparse-encoding the provided chunks.

        Args:
            chunk_ids (list): The chunk identifiers aligned with the chunks.
            chunks (list): The raw chunk texts to encode and index.
        """
        from chromadb.utils.embedding_functions import ChromaBm25EmbeddingFunction

        # Initialize the BM25 encoder shared by chunks and queries
        self.encoder = ChromaBm25EmbeddingFunction()

        # Initialize the inverted index mapping each term to its chunk postings
        self.inverted_index = defaultdict(list)

        # Encode all chunks into sparse vectors in one batch
        sparse_vectors = self.encoder(chunks)

        # Iterate through each chunk and its computed sparse vector
        for chunk_id, vector in zip(chunk_ids, sparse_vectors):
            # Unpack the term indices and weights from the sparse vector
            term_indices, term_weights = self._unpack(vector)

            # Register the chunk and its term weight under each term index
            for term_index, term_weight in zip(term_indices, term_weights):
                self.inverted_index[term_index].append((str(chunk_id), term_weight))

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
            ranked_chunks (list): The (chunk_id, score) pairs sorted highest to lowest.
        """
        # Encode the query into the same sparse space as the chunk vectors
        query_vector = self.encoder.embed_query([query])[0]

        # Unpack the query terms and weights from the sparse vector
        term_indices, term_weights = self._unpack(query_vector)

        # Accumulate the dot product between the query and matching chunks
        scores = defaultdict(float)
        for term_index, term_weight in zip(term_indices, term_weights):
            for chunk_id, chunk_weight in self.inverted_index.get(term_index, []):
                scores[chunk_id] += term_weight * chunk_weight

        # Sort the matched chunks by score and keep the top results
        ranked_chunks = sorted(
            scores.items(), key=lambda pair: pair[1], reverse=True
        )[:n_results]

        # Return the ranked chunk matches
        return ranked_chunks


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
            sparse_index (BM25SparseIndex): The sparse index built from the collection's chunks.
        """
        # Store the underlying ChromaDB collection
        self.collection = collection

        # Store the sparse index built from the collection's chunks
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
        Runs a ranked BM25 keyword search and returns the matching chunks,
        in the same shape the dense leg returns.

        Args:
            query (str): The keyword style query to score.
            n_results (int): The maximum number of ranked matches to return.

        Returns:
            sparse_results (dict): The matched ids, documents and metadatas, ranked
                                   highest to lowest.
        """
        # Rank the collection's chunks against the keyword query
        ranked_chunks = self.sparse_index.search(query, n_results=n_results)

        # Report an empty result when no chunk carries any query term
        if not ranked_chunks:
            return {"ids": [], "documents": [], "metadatas": []}

        # Read the identifiers the sparse index matched
        matched_ids = [chunk_id for chunk_id, _ in ranked_chunks]

        # Fetch the text and metadata of every matched chunk
        fetched = self.collection.get(
            ids=matched_ids, include=["documents", "metadatas"]
        )

        # Hold each fetched chunk against its identifier
        fetched_by_id = {
            chunk_id: (chunk, metadata)
            for chunk_id, chunk, metadata in zip(
                fetched["ids"], fetched["documents"], fetched["metadatas"]
            )
        }

        # Keep the sparse ranking, which the fetch does not preserve
        ordered_ids = [chunk_id for chunk_id in matched_ids if chunk_id in fetched_by_id]

        # Return the matches in the shape the dense leg returns
        sparse_results = {
            "ids": ordered_ids,
            "documents": [fetched_by_id[chunk_id][0] for chunk_id in ordered_ids],
            "metadatas": [fetched_by_id[chunk_id][1] for chunk_id in ordered_ids],
        }
        return sparse_results


def _pair_with_sparse_index(collection):
    """
    Builds a BM25 sparse index over a collection's chunks and pairs the two.

    Args:
        collection (chromadb.Collection): The collection to index.

    Returns:
        hybrid_collection (HybridCollection): The collection paired with its sparse index.
    """
    # Report that the sparse index is being built
    print("Building the BM25 sparse index from the collection's chunks...")

    # Retrieve every chunk and its identifier from the collection
    stored = collection.get(include=["documents"])

    # Construct the sparse index by encoding the stored chunks
    sparse_index = BM25SparseIndex(chunk_ids=stored["ids"], chunks=stored["documents"])

    # Report the indexed vocabulary size
    print(f"     Sparse index ready: {len(sparse_index.inverted_index)} unique terms indexed.")

    # Return the collection paired with its sparse index
    hybrid_collection = HybridCollection(collection=collection, sparse_index=sparse_index)
    return hybrid_collection


def load_or_create_collection(
    collection_name,
    repo_path,
    persist_dir="assignment_chroma",
    batch_size=100,
    embedding_function=None,
    ignore_dirs=("ingestion",),
    exclude_files=("SPEC.md", "CLAUDE.md", "docs/investigation_scenarios.md"),
):
    """
    Return a ready-to-query ChromaDB collection. If the named collection
    already exists and is non-empty it is loaded directly; otherwise the repo
    at repo_path is chunked (Python via AST, Markdown via headers) and ingested.
    """
    import chromadb

    if embedding_function is None:
        embedding_function = setup_local_embedding_function()

    client = chromadb.PersistentClient(path=persist_dir)

    existing = {c.name for c in client.list_collections()}
    if collection_name in existing:
        coll = client.get_collection(name=collection_name, embedding_function=embedding_function)
        if coll.count() > 0:
            print(f"Loaded existing collection '{collection_name}' ({coll.count()} chunks).")
            return _pair_with_sparse_index(coll)

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    coll = client.create_collection(name=collection_name, embedding_function=embedding_function)

    repo_root = Path(repo_path)
    excluded = {os.path.normpath(p) for p in exclude_files}

    def _ingestible_files(pattern):
        for fp in sorted(repo_root.rglob(pattern)):
            relative_parts = fp.relative_to(repo_root).parts
            if any(part in ignore_dirs or part.startswith(".") for part in relative_parts):
                continue
            if os.path.normpath(str(fp.relative_to(repo_root))) in excluded:
                continue
            yield fp

    buffer = []
    for file_path in _ingestible_files("*.py"):
        buffer.extend(_chunk_python_file(str(file_path)))
        if len(buffer) >= batch_size:
            _add_batch(coll, buffer)
            buffer = []
    for file_path in _ingestible_files("*.md"):
        buffer.extend(_chunk_markdown_file(str(file_path)))
        if len(buffer) >= batch_size:
            _add_batch(coll, buffer)
            buffer = []
    if buffer:
        _add_batch(coll, buffer)

    print(f"Collection '{collection_name}' ready — {coll.count()} chunks ingested.")
    return _pair_with_sparse_index(coll)


OPENAI_CLIENT = None


def setup_collection(
    repo_path: str = "feedback_app",
    collection_name: str = "feedback_app_collection",
    chroma_path: str = "assignment_chroma",
    embedding_function=None,
):
    """
    Load env vars, create the OpenAI client, and load/build the single Chroma
    collection used throughout this assignment. Also sets
    helper_utils.OPENAI_CLIENT for use in notebook cells. Pass the same
    `embedding_function` that hybrid_search uses so the collection is indexed
    and queried with one model.
    """
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()

    if not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = "your-api-key-here"  # ← replace with your key

    global OPENAI_CLIENT
    OPENAI_CLIENT = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    return load_or_create_collection(
        collection_name=collection_name,
        repo_path=repo_path,
        persist_dir=chroma_path,
        embedding_function=embedding_function,
    )


# ── Tool registry index (provided) ──────────────────────────────────────────
# Ported from the Tool Registries lab. `index_tools` embeds every registered
# tool's name + description into its own small Chroma collection; `search_tools`
# queries that collection so an agent can load only the tool definitions a task
# actually needs, instead of carrying all of them in every request.

def index_tools(registry, collection_name: str = "tool_index"):
    """
    Build an in-memory Chroma collection of every tool's name + description.

    The returned collection can be semantically queried (via `search_tools`)
    for the tools most relevant to a task. It is separate from the collection
    that indexes the feedback app's code.
    """
    import chromadb

    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    embedding_function = setup_local_embedding_function()
    tool_index = client.create_collection(
        name=collection_name, embedding_function=embedding_function
    )

    tool_names = list(registry.tools.keys())
    tool_docs = [
        f"Name: {tool.name}. Description: {tool.description}"
        for tool in registry.tools.values()
    ]
    tool_index.add(ids=tool_names, documents=tool_docs)
    return tool_index


def search_tools(query: str, registry, tool_index, k: int = 4) -> list:
    """
    Return the k registered tool instances whose description best matches query.

    Embeds `query` (the embedding function is attached to `tool_index`), takes
    the top-k tool names from the index, and maps them back to the live tool
    objects held in `registry`.
    """
    results = tool_index.query(query_texts=[query], n_results=k)
    return [registry.get(name) for name in results["ids"][0]]


# ── Evaluation helpers (provided) ────────────────────────────────────────────
# Ground truth is expressed as `relevant_paths`: the set of source files whose
# chunks answer a given query. This is the identifier that's both stable and
# already present on every chunk (chunk `id`s are random uuid4s, regenerated
# on every ingest, so they can't anchor a hand-authored eval set).

def count_relevant_chunks(collection, relevant_paths: list[str]) -> int:
    """Count how many chunks in the collection came from any of relevant_paths."""
    if not relevant_paths:
        return 0
    matches = collection.get(where={"path": {"$in": relevant_paths}})
    return len(matches["ids"])


def _record_chunk_paths(result, sink: list) -> None:
    """Append every metadata dict carrying a `path` from a Chroma read result
    onto `sink`. Handles both `.query()` (metadatas nested one list per query)
    and `.get()` / `.sparse_search()` (a flat list)."""
    try:
        metas = result["metadatas"]
    except (TypeError, KeyError):
        return
    if metas and isinstance(metas[0], list):  # .query() shape
        metas = [m for sub in metas for m in sub]
    for m in metas or []:
        if isinstance(m, dict) and m.get("path"):
            sink.append(m)


def evaluate_agent_retrieval(
    eval_set,
    agent,
    collection,
    recall_at_k,
    precision_at_k,
    k_values=(3, 5, 10),
    max_queries: int = 8,
) -> pd.DataFrame:
    """
    Score the *agent's* retrieval path, not a single ranked query.

    For each of the first `max_queries` eval entries: reset `agent` to its
    construction-time toolset (undoing any tools it loaded on a previous
    run), run it on the query, and record every chunk its search tools
    pulled out of `collection` (in tool-call order, duplicates kept). That
    list is then scored with the learner's `recall_at_k` / `precision_at_k`
    at every k in `k_values`.

    Parameters
    ----------
    eval_set : list[dict]        entries with 'query' and 'relevant_paths'
    agent                        a base_agent.Agent instance, reset before each query
    collection                   the Chroma collection the search tools query
    recall_at_k, precision_at_k  the functions from Exercise 4
    k_values : iterable[int]     the k cutoffs to score at
    max_queries : int            how many eval queries to run (one LLM call each)

    Returns
    -------
    pd.DataFrame  one row per query: 'query', 'chunks_retrieved',
                  and 'recall@k' / 'precision@k' for every k.
    """
    spied_methods = ("query", "get", "sparse_search")
    rows = []

    for entry in list(eval_set)[:max_queries]:
        retrieved: list = []
        originals = {
            name: getattr(collection, name)
            for name in spied_methods
            if callable(getattr(collection, name, None))
        }

        def make_spy(original):
            def spy(*args, **kwargs):
                result = original(*args, **kwargs)
                _record_chunk_paths(result, retrieved)
                return result
            return spy

        for name, original in originals.items():
            setattr(collection, name, make_spy(original))
        try:
            agent.reset()
            agent.run(entry["query"])
        finally:
            for name in originals:
                collection.__dict__.pop(name, None)

        total_relevant = count_relevant_chunks(collection, entry["relevant_paths"])
        row = {"query": entry["query"], "chunks_retrieved": len(retrieved)}
        for k in k_values:
            row[f"recall@{k}"] = round(
                recall_at_k(retrieved, entry["relevant_paths"], k, total_relevant), 4
            )
            row[f"precision@{k}"] = round(
                precision_at_k(retrieved, entry["relevant_paths"], k), 4
            )
        rows.append(row)

    return pd.DataFrame(rows)


# ── Display helpers (provided) ───────────────────────────────────────────────

def display_tool_result(label: str, result: str) -> None:
    """Print a tool's formatted output under a labelled header."""
    print(f"── {label} " + "─" * max(0, 60 - len(label)))
    print(result)


def display_agent_run(question: str, answer: str) -> None:
    """Print a question/answer pair with a simple separator."""
    print(f"Q: {question}")
    print(f"A: {answer}")


def print_retrieval_summary(df: pd.DataFrame) -> None:
    """Print mean Recall@K / Precision@K per K, aggregated over every query."""
    metric_cols = [c for c in df.columns if c.startswith("recall@") or c.startswith("precision@")]
    summary = df[metric_cols].mean().to_frame(name="mean").T
    for col in metric_cols:
        summary[col] = summary[col].map(lambda v: f"{v:.1%}")
    print("--- RETRIEVAL EVALUATION SUMMARY ---")
    print(summary.to_string(index=False))


def display_source(obj):
    """
    Retrieves the source code of a given function or class and displays it
    as formatted Markdown within a notebook environment.
    
    Args:
        obj (Any): The function, class, or method to display.
    """
    try:
        # Retrieve the source code of the object
        source_code = inspect.getsource(obj)
        
        # Format the source code as a Markdown Python block
        markdown_content = f"```python\n{source_code}\n```"
        
        # Create a Markdown object
        markdown_object = Markdown(markdown_content)
        
        # Render the Markdown object in the output cell
        display(markdown_object)
        
    except TypeError:
        print("Error: The object type is not supported. Please pass a valid class or function.")
    except OSError:
        print("Error: The source code could not be located.")

__all__ = [
    # repo / collection setup
    "clone_repo",
    "setup_local_embedding_function",
    "load_or_create_collection",
    "setup_collection",
    "rrf",
    # tool registry index
    "index_tools",
    "search_tools",
    # evaluation
    "count_relevant_chunks",
    "evaluate_agent_retrieval",
    "print_retrieval_summary",
    # display
    "display_tool_result",
    "display_agent_run",
    "display_source",
]
import os
import subprocess
import uuid
from collections import defaultdict
from pathlib import Path

import chromadb
import tiktoken
import tree_sitter_python as tspython
import ipywidgets as widgets
from chromadb.utils.embedding_functions import ChromaBm25EmbeddingFunction, SentenceTransformerEmbeddingFunction
from sentence_transformers import SentenceTransformer
from IPython.display import display, HTML, clear_output
from tree_sitter import Language, Parser

import os
import socket
from IPython.display import Markdown, display

# =============================================================================
# Repository Setup
# =============================================================================

def clone_repo(url, path):
    """
    Clone a repository to path if it doesn't already exist.

    Args:
        url (str): The URL of the repository to clone.
        path (str): The local destination path for the repository.
    """
    # Check if the target directory already exists
    if not os.path.exists(path):
        # Run the git clone command via subprocess
        subprocess.run(["git", "clone", url, path], check=True)
        # Output a message indicating a successful clone
        print(f"Cloned {url} to {path}")
    else:
        # Output a message indicating the repository is already present
        print(f"Repository already exists at {path}")


# =============================================================================
# Collection Setup
# =============================================================================


def setup_local_embedding_function(model_name="all-MiniLM-L6-v2", save_dir="./embedding_model"):
    """
    Initializes and returns a local ChromaDB embedding function. Downloads the model 
    from Hugging Face if it is not already present in the specified local directory.

    Args:
        model_name (str): The name of the SentenceTransformer model to use.
        save_dir (str): The base directory where the model will be stored locally.

    Returns:
        local_ef (SentenceTransformerEmbeddingFunction): The configured embedding function 
                                                       ready to be used with ChromaDB.
    """
    # Construct the full path to the local model directory
    local_model_dir = os.path.join(save_dir, model_name)

    # Check if the model directory already exists locally
    if not os.path.exists(local_model_dir):
        # Print a status message indicating the download process is starting
        print(f"Model not found locally. Downloading '{model_name}' to {local_model_dir}...\n")
        
        # Download the model directly from Hugging Face into memory
        model = SentenceTransformer(model_name)
        
        # Save the model weights and configuration files to the local directory
        model.save(local_model_dir)
        
        # Print a completion message for the download and save process
        clear_output(wait=True)
        print("\nDownload and local save complete!")
    else:
        # Print a status message indicating the model is being loaded from the local disk
        print(f"Model already exists at {local_model_dir}. Loading directly from disk...\n")

    # Initialize the Chroma embedding function using the local directory path
    local_ef = SentenceTransformerEmbeddingFunction(model_name=local_model_dir)

    # Return the initialized embedding function
    return local_ef

    

# Attempt to load the text-embedding-3-small encoding model
try:
    # Set the encoder to the specific model
    _encoder = tiktoken.encoding_for_model("text-embedding-3-small")
# Catch a KeyError if the model is not found
except KeyError:
    # Fallback to the cl100k_base encoding
    _encoder = tiktoken.get_encoding("cl100k_base")


def _collect_tree_nodes(node, wanted_types, parents=None):
    """
    Recursively collect specific types of nodes from an abstract syntax tree.

    Args:
        node (Node): The current tree-sitter node to inspect.
        wanted_types (set): A collection of string types to search for in the tree.
        parents (list): A list tracking the parent nodes of the current node.

    Returns:
        results (list): A list of dictionaries containing the matching nodes and their parents.
    """
    # Determine if the parents list is currently uninitialized
    if parents is None:
        # Initialize an empty list for parents
        parents = []
    # Create an empty list to store matching nodes
    results = []
    # Check if the current node type is within the desired types
    if node.type in wanted_types:
        # Append a dictionary with the node and a copy of its parents to the results
        results.append({"node": node, "parents": list(parents)})
    else:
        # Append the current node to the parents list for child inspection
        new_parents = parents + [node]
        # Iterate over all children of the current node
        for child in node.children:
            # Recursively collect matching nodes from the child and extend the results
            results.extend(_collect_tree_nodes(child, wanted_types, new_parents))
    # Return the final collection of matching nodes
    return results


def _split(src, start_line, max_tokens, encoder):
    """
    Split source text into token-limited chunks.

    Args:
        src (str): The raw source code text to be split.
        start_line (int): The starting line number for the current source segment.
        max_tokens (int): The maximum number of tokens allowed per chunk.
        encoder (Encoding): The token encoder object used to measure token counts.

    Returns:
        splits (list): A list of dictionaries representing the created text chunks.
    """
    # Check if the source text is empty or contains only whitespace
    if not src.strip():
        # Return the empty list
        return []
    # Split the source string into individual lines
    lines = src.split('\n')
    # Calculate the token count for a standard newline character
    nl_tokens = len(encoder.encode('\n'))
    # Initialize tracking variables for lines, tokens, starting line index, and the result array
    current_lines, current_tokens, split_start, splits = [], 0, start_line, []

    def flush():
        """
        Package accumulated lines into a chunk and append it to the splits list.
        """
        # Ensure there are accumulated lines before flushing
        if not current_lines:
            # Exit the function if there is nothing to flush
            return
        # Append a dictionary with chunk metadata and content to the splits array
        splits.append({
            "id": str(uuid.uuid4()),
            "document": "\n".join(current_lines),
            "start_line": split_start,
            "end_line": split_start + len(current_lines) - 1,
        })

    # Iterate through each line of the source text
    for line in lines:
        # Calculate the total tokens for the current line including the newline token
        line_tokens = len(encoder.encode(line)) + nl_tokens
        # Check if adding the current line exceeds the maximum token limit
        if (current_tokens + line_tokens > max_tokens) and current_lines:
            # Flush the currently accumulated lines into a chunk
            flush()
            # Update the start line index for the next chunk
            split_start += len(current_lines)
            # Reset the line accumulator and token counter
            current_lines, current_tokens = [], 0
        # Append the current line to the accumulator
        current_lines.append(line)
        # Increase the current token counter by the line's token count
        current_tokens += line_tokens
    # Check if any lines remain in the accumulator after the loop
    if current_lines:
        # Flush the remaining lines into a final chunk
        flush()
    # Return the array of text splits
    return splits


def _chunk_python_file(file_path, max_tokens=1000):
    """
    Parse a Python file and chunk it based on abstract syntax tree definitions.

    Args:
        file_path (str): The path to the Python file to be parsed and chunked.
        max_tokens (int): The maximum number of tokens allowed per chunk.

    Returns:
        chunks (list): A list of chunk dictionaries derived from the parsed file.
    """
    # Initialize the tree-sitter Python language definition
    py_language = Language(tspython.language())
    # Instantiate the parser with the Python language
    parser = Parser(py_language)
    # Open the target Python file in binary read mode
    with open(file_path, "rb") as f:
        # Read the file contents into memory
        source_bytes = f.read()
    # Parse the source bytes into an abstract syntax tree
    tree = parser.parse(source_bytes)
    # Define the specific AST node types to target
    wanted_types = {'function_definition', 'class_definition'}
    # Collect the targeted nodes from the parsed tree
    nodes = _collect_tree_nodes(tree.root_node, wanted_types)
    # Sort the collected nodes chronologically based on their byte starting position
    nodes.sort(key=lambda x: x['node'].start_byte)

    # Initialize the chunks list and a cursor for tracking parsed bytes
    chunks, cursor = [], 0
    # Iterate through the sorted syntax nodes
    for item in nodes:
        # Extract the node object from the current item dictionary
        node = item['node']
        # Check if there is unprocessed text between the cursor and the current node
        if cursor < node.start_byte:
            # Extract and decode the gap segment as a string
            gap_str = source_bytes[cursor:node.start_byte].decode("utf8")
            # Iterate through the splits generated from the gap string
            for c in _split(gap_str, node.start_point[0], max_tokens, _encoder):
                # Update the chunk dictionary with file context and type metadata
                c.update({'path': file_path, 'symbol': None, 'chunk_type': 'gap'})
                # Append the configured chunk to the master chunks list
                chunks.append(c)
        # Extract and decode the source segment corresponding to the current node
        node_str = source_bytes[node.start_byte:node.end_byte].decode("utf8")
        # Find the identifier node to extract the symbol name, if it exists
        name_node = next((c for c in node.children if c.type == 'identifier'), None)
        # Extract the symbol string if the identifier was found
        symbol = source_bytes[name_node.start_byte:name_node.end_byte].decode("utf8") if name_node else None
        # Iterate through the splits generated from the node string
        for c in _split(node_str, node.start_point[0], max_tokens, _encoder):
            # Update the chunk dictionary with symbol, path, and node type metadata
            c.update({'symbol': symbol, 'path': file_path, 'chunk_type': node.type})
            # Append the configured chunk to the master chunks list
            chunks.append(c)
        # Advance the byte tracking cursor to the end of the current node
        cursor = node.end_byte

    # Check if there are unprocessed bytes remaining after all nodes have been evaluated
    if cursor < len(source_bytes):
        # Extract and decode the remaining bytes as a string
        remaining = source_bytes[cursor:].decode("utf8")
        # Determine the line number of the last processed node for alignment
        last_line = nodes[-1]['node'].end_point[0] if nodes else 0
        # Iterate through the splits generated from the remaining string
        for c in _split(remaining, last_line, max_tokens, _encoder):
            # Update the chunk dictionary with file context and gap type metadata
            c.update({'path': file_path, 'symbol': None, 'chunk_type': 'gap'})
            # Append the final gap chunks to the master chunks list
            chunks.append(c)
    # Return the completely processed list of file chunks
    return chunks

def _chunk_markdown_file(file_path, max_tokens=1000):
    """Split a Markdown file into header-bounded sections (H1-H3).

    Each header starts a new chunk; the header text is stored as the chunk's
    symbol. Sections exceeding max_tokens are subdivided by _split.
    """
    import re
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
            c.update({'path': file_path, 'symbol': header, 'chunk_type': 'markdown_section'})
            chunks.append(c)
    return chunks

def _add_batch(collection, buffer):
    """
    Add a batch of chunks to a ChromaDB collection.

    Args:
        collection (Collection): The target ChromaDB collection for ingestion.
        buffer (list): A list of chunk dictionaries to be inserted.
    """
    # Evaluate if the buffer is empty
    if not buffer:
        # Exit the function if there is no data to add
        return
    # Extract the unique identifiers from the chunks
    ids = [c['id'] for c in buffer]
    # Extract the text of each chunk
    documents = [c['document'] for c in buffer]
    # Reconstruct the metadata dictionaries excluding the ID and document text
    metadatas = [{k: v for k, v in c.items() if k not in ('id', 'document') and v is not None}
                 for c in buffer]
    # Add the assembled IDs, documents, and metadatas to the targeted collection
    collection.add(ids=ids, documents=documents, metadatas=metadatas)


# =============================================================================
# Sparse Retrieval
# =============================================================================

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
    persist_dir="lesson_example",
    batch_size=100,
    embedding_function=None,
    ignore_dirs=("ingestion",),
    exclude_files=("SPEC.md", "CLAUDE.md", "docs/investigation_scenarios.md"),
):
    """
    Returns a ready-to-query ChromaDB collection.
    If the named collection exists and is non-empty it is loaded directly.
    Otherwise the repo at repo_path is chunked with the AST pipeline and ingested.

    Args:
        collection_name (str): The name identifier for the collection.
        repo_path (str): The local file path to the repository directory.
        persist_dir (str): The local file path for persisting ChromaDB data.
        batch_size (int): The number of chunks to batch per collection insertion.
        embedding_function (EmbeddingFunction): The embedding utility for generating chunk vectors.
        ignore_dirs (tuple): A tuple of directory names to ignore during ingestion.
        exclude_files (tuple): A tuple of file names to exclude from ingestion.

    Returns:
        coll (HybridCollection): The loaded or newly populated collection, paired
                                 with its sparse index and ready for hybrid search.
    """
    # Check if an embedding function was provided
    if embedding_function is None:
        # Initialize the default sentence transformer embedding function
        embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    # Instantiate the persistent client pointing to the defined directory
    client = chromadb.PersistentClient(path=persist_dir)

    # Compile a set of existing collection names from the client
    existing = {c.name for c in client.list_collections()}
    # Determine if the requested collection name is already present
    if collection_name in existing:
        # Retrieve the existing collection using the configured embedding function
        coll = client.get_collection(name=collection_name, embedding_function=embedding_function)
        # Check if the retrieved collection contains any chunks
        if coll.count() > 0:
            # Print a status message confirming the existing collection load
            print(f"Loaded existing collection '{collection_name}' ({coll.count()} chunks).")
            # Return the existing collection paired with its sparse index
            return _pair_with_sparse_index(coll)

    # Attempt to gracefully delete the collection if it exists but needs recreation
    try:
        # Execute the deletion command on the named collection
        client.delete_collection(collection_name)
    # Suppress any exceptions occurring during the deletion attempt
    except Exception:
        # Pass the exception block
        pass

    # Create a fresh collection with the specified name and embedding setup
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
            
    # Initialize a buffer array to stage chunks for insertion
    buffer = []
    # Traverse the repository directory for Python files
    for file_path in _ingestible_files("*.py"):
        # Process the file into chunks and extend the staging buffer
        buffer.extend(_chunk_python_file(str(file_path)))
        # Check if the buffer meets or exceeds the defined batch limit
        if len(buffer) >= batch_size:
            # Insert the current buffer batch into the collection
            _add_batch(coll, buffer)
            # Empty the buffer array for the next set of files
            buffer = []
    # Traverse the repository directory for Markdown files
    for file_path in _ingestible_files("*.md"):
        # Process the file into chunks and extend the staging buffer
        buffer.extend(_chunk_markdown_file(str(file_path)))
        # Check if the buffer meets or exceeds the defined batch limit
        if len(buffer) >= batch_size:
            # Insert the current buffer batch into the collection
            _add_batch(coll, buffer)
            # Empty the buffer array for the next set of files
            buffer = []
    # Evaluate if any residual chunks remain in the buffer
    if buffer:
        # Insert the remaining chunks into the collection
        _add_batch(coll, buffer)

    # Print a status message summarizing the total chunk count injected
    print(f"Collection '{collection_name}' ready — {coll.count()} chunks ingested.")
    # Return the populated collection paired with its sparse index
    return _pair_with_sparse_index(coll)


# =============================================================================
# Display
# =============================================================================

def display_execution(func, *args, display_input_params=True, **kwargs):
    """
    Executes a function and streams standard output to a scrollable widget.

    Args:
        func (callable): The function to execute.
        *args (tuple): Positional arguments forwarded to func.
        display_input_params (bool): Whether to show the formatted call above the output.
        **kwargs (dict): Keyword arguments forwarded to func.

    Returns:
        result (Any): The value returned by the executed function.
    """
    # Generate unique execution identifier
    run_id = uuid.uuid4().hex[:8]

    # Get function name or fallback
    func_name = getattr(func, '__qualname__', getattr(func, '__name__', 'function'))

    # Format positional arguments with repr
    arg_strings = [repr(a) for a in args]

    # Format keyword arguments with repr
    kwarg_strings = [f"{k}={repr(v)}" for k, v in kwargs.items() if k != 'display_input_params']

    # Combine all formatted arguments
    all_args = arg_strings + kwarg_strings

    # Build multiline execution string
    if not all_args:
        # Create function call string without arguments
        call_str = f"{func_name}()"
    else:
        # Define indentation spacing
        indent = "    "
        # Join the arguments with line breaks and indents
        args_formatted = ",\n".join([f"{indent}{arg}" for arg in all_args])
        # Format the final execution string
        call_str = f"{func_name}(\n{args_formatted},\n)"

    # Create HTML header widget if requested
    if display_input_params:
        # Initialize HTML widget containing the display banner and call string
        header_widget = widgets.HTML(
            value=(
                f"<div style='font-family: monospace; margin-bottom: 10px; color: var(--jp-content-font-color1, inherit);'>"
                f"<b>Displaying execution of:</b><br><br>"
                f"<pre style='margin: 0; background-color: var(--jp-layout-color2, rgba(128, 128, 128, 0.1)); "
                f"padding: 10px; border-radius: 5px; border: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.3)); "
                f"color: var(--jp-content-font-color1, inherit);'>"
                f"{call_str}</pre></div>"
            )
        )

    # Create standard output widget
    active_box = widgets.Output()

    # Create scrollable output container
    output_container = widgets.Box(
        children=[active_box],
        layout=widgets.Layout(
            height='937.5px',
            overflow='auto',
            border='1px solid gray',
            padding='10px',
            width='100%',
            display='block'
        )
    )

    # Append CSS class for JavaScript
    output_container.add_class(f"autoscroll_{run_id}")

    # Wrap components in vertical box
    if display_input_params:
        # Construct the UI layout containing both the header and output box
        main_ui = widgets.VBox([header_widget, output_container])
    else:
        # Construct the UI layout containing only the output box
        main_ui = widgets.VBox([output_container])

    # Display the complete interface
    display(main_ui)

    # Inject JavaScript for auto-scrolling
    display(HTML(f"""
    <script>
    (function() {{
        function attach() {{
            var box = document.querySelector('.autoscroll_{run_id}');

            // The widget may not be mounted yet, so keep looking for it
            if (!box) {{ window.setTimeout(attach, 50); return; }}

            // Track whether the reader is parked at the bottom and wants to follow along
            var follow = true;
            var queued = false;

            // Any scroll away from the bottom hands control back to the reader
            box.addEventListener('scroll', function() {{
                follow = (box.scrollHeight - box.scrollTop - box.clientHeight) < 40;
            }}, {{ passive: true }});

            // React to appended text, coalescing to one scroll per animation frame
            var observer = new MutationObserver(function() {{
                if (!follow || queued) {{ return; }}
                queued = true;
                window.requestAnimationFrame(function() {{
                    queued = false;
                    if (follow) {{ box.scrollTop = box.scrollHeight; }}
                }});
            }});

            observer.observe(box, {{ childList: true, subtree: true, characterData: true }});
            window.logObserver_{run_id} = observer;
        }}
        attach();
    }})();
    </script>
    """))

    # Initialize result and error variables
    result = None
    # Initialize the error variable to None
    error = None

    # Implement a try/finally block for execution and teardown safety
    try:
        # Route output into the widget
        with active_box:
            # Implement a nested try/except block to catch execution failures
            try:
                # Execute function and save result
                result = func(*args, **kwargs)

            # Catch exceptions during execution
            except BaseException as exc:
                # Store the raised exception for later processing
                error = exc

    # Ensure teardown actions are performed regardless of execution success
    finally:
        # Set border green on completion
        output_container.layout.border = '3px solid green'

        # Disconnect JavaScript mutation observer
        display(HTML(f"""
        <script>
        if (window.logObserver_{run_id}) {{
            window.logObserver_{run_id}.disconnect();
            window.logObserver_{run_id} = null;
        }}
        </script>
        """))

    # Re-raise caught exceptions
    if error is not None:
        # Manually raise the stored error
        raise error

    # Return the execution result
    return result

def display_feedback_app_link():
    """
    Displays a clickable link to the Customer Feedback App in the notebook.
    """
    ip = socket.gethostbyname(socket.gethostname())
    base_url = os.environ["REV_PROXY_BASE_DOMAIN"]

    app_url = base_url.format(
        ip=ip.replace(".", "-"),
        port=5000
    ) + "/feedback"

    display(Markdown(f"### [Open the Customer Feedback App →]({app_url})"))
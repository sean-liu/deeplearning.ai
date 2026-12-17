import inspect
import json
import os
import re
import uuid
from collections import defaultdict

import ipywidgets as widgets
import pandas as pd
import tiktoken
from chromadb.utils.embedding_functions import ChromaBm25EmbeddingFunction, SentenceTransformerEmbeddingFunction
from IPython.display import HTML, Markdown, clear_output, display
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm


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


def load_chroma_collection(chroma_client, collection_name="bcp_collection", json_file_path="bcp_corpus.json"):
    """
    Loads an existing local ChromaDB collection and pairs it with a BM25 sparse
    index built from the corpus's precomputed sparse embeddings.

    Args:
        chroma_client (chromadb.ClientAPI): The pre-instantiated ChromaDB client object.
        collection_name (str): The name of the existing collection to load.
        json_file_path (str): The file path to the local JSON dataset holding the sparse embeddings.

    Returns:
        collection (HybridCollection): The loaded collection paired with its sparse index, ready for querying.
    """
    # Fetch the existing collection
    collection = chroma_client.get_collection(name=collection_name)

    # Open the specified JSON file in read mode with UTF-8 encoding
    with open(json_file_path, "r", encoding="utf-8") as f:
        # Parse the JSON file contents into a list of entries
        full_data = json.load(f)

    # Hold every entry's sparse vector against its identifier
    sparse_by_id = {str(item["docid"]): item["sparse_embedding"] for item in full_data}

    # Read the identifier of every document the collection holds
    ids = collection.get(include=[])["ids"]

    # Index the collection's own documents, leaving out any the corpus file lacks
    indexed_ids = [doc_id for doc_id in ids if doc_id in sparse_by_id]
    sparse_vectors = [sparse_by_id[doc_id] for doc_id in indexed_ids]

    # Construct the sparse index over the documents the collection holds
    sparse_index = BM25SparseIndex(doc_ids=indexed_ids, sparse_vectors=sparse_vectors)

    # Print a status message indicating the collection is ready
    print(f"Ready to use collection: {collection_name}")

    # Return the collection paired with its sparse index
    return HybridCollection(collection=collection, sparse_index=sparse_index)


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

    # Generate unique execution identifier.
    run_id = uuid.uuid4().hex[:8]

    # Get function name or fallback.
    func_name = getattr(func, '__qualname__', getattr(func, '__name__', 'function'))

    # Format positional arguments with repr.
    arg_strings = [repr(a) for a in args]

    # Format keyword arguments with repr.
    kwarg_strings = [f"{k}={repr(v)}" for k, v in kwargs.items() if k != 'display_input_params']

    # Combine all formatted arguments.
    all_args = arg_strings + kwarg_strings

    # Build multiline execution string.
    if not all_args:
        call_str = f"{func_name}()"
    else:
        indent = "    "
        args_formatted = ",\n".join([f"{indent}{arg}" for arg in all_args])
        call_str = f"{func_name}(\n{args_formatted},\n)"

    # Create HTML header widget if requested.
    if display_input_params:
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

    # Create standard output widget.
    active_box = widgets.Output()

    # Create scrollable output container.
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

    # Append CSS class for JavaScript.
    output_container.add_class(f"autoscroll_{run_id}")

    # Wrap components in vertical box.
    if display_input_params:
        main_ui = widgets.VBox([header_widget, output_container])
    else:
        main_ui = widgets.VBox([output_container])

    # Display the complete interface.
    display(main_ui)

    # Inject JavaScript for auto-scrolling.
    display(HTML(f"""
    <script>
    (function() {{
        function attach() {{
            var box = document.querySelector('.autoscroll_{run_id}');

            // Keep looking for the widget until it is mounted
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

    # Initialize result and error variables.
    result = None
    error = None

    try:
        # Route output into the widget.
        with active_box:
            try:
                # Execute function and save result.
                result = func(*args, **kwargs)

            # Catch exceptions during execution.
            except BaseException as exc:
                error = exc

    finally:
        # Set border green on completion.
        output_container.layout.border = '3px solid green'

        # Disconnect JavaScript mutation observer.
        display(HTML(f"""
        <script>
        if (window.logObserver_{run_id}) {{
            window.logObserver_{run_id}.disconnect();
            window.logObserver_{run_id} = null;
        }}
        </script>
        """))

    # Re-raise caught exceptions.
    if error is not None:
        raise error

    return result



def display_correct_outcome(correct_outcome):
    """
    Displays the correct outcome.

    Args:
        correct_outcome (str): The correct outcome string to display.
    """
    
    # Add line space
    print()
    
    # Define base styles mapped to JupyterLab native CSS variables
    BASE_TABLE_STYLES = [
        # Configure table properties for full width and native theming
        {"selector": "table", "props": [
            ("width", "100%"), 
            ("max-width", "100%"),
            ("table-layout", "fixed"), 
            ("border-collapse", "collapse"),
            ("font-family", "var(--jp-ui-font-family)"), 
            ("border", "1px solid var(--jp-border-color2)"), 
            ("color", "var(--jp-ui-font-color0)"),            
            ("background-color", "var(--jp-layout-color0)")  
        ]},
        # Configure table data properties for text alignment, wrapping and borders
        {"selector": "td", "props": [
            ("text-align", "left"), 
            ("padding", "12px"),
            # Apply border to all four sides of the table data cells
            ("border", "1px solid var(--jp-border-color2)"), 
            ("vertical-align", "top"),
            ("word-wrap", "break-word"),
            ("overflow-wrap", "break-word"),
            ("word-break", "break-word") 
        ]}
    ]

    # Build a single-row, two-column DataFrame
    df_correct_outcome = pd.DataFrame([["What Should be the Correct Outcome", correct_outcome]])
    
    # Configure the styler to hide default headers and style the columns
    styler = df_correct_outcome.style.hide(axis="index").hide(axis="columns").set_table_styles(BASE_TABLE_STYLES + [
        # Style the first column to act as a left-aligned header
        {"selector": "td.col0", "props": [
            ("font-weight", "bold"), 
            ("width", "20%"), 
            ("color", "var(--jp-ui-font-color1)"), 
            ("background-color", "var(--jp-layout-color2)")
        ]},
        # Style the second column for the actual string value
        {"selector": "td.col1", "props": [
            ("width", "80%"), 
            ("white-space", "pre-wrap")
        ]}
    ])

    # Define an HTML wrapper for horizontal responsiveness
    wrapper_div = (
        "<div style='width: 100%; max-width: 100%; "
        "overflow-x: auto;'>{table_html}</div>"
    )
    
    # Render the formatted HTML table
    display(HTML(wrapper_div.format(table_html=styler.to_html())))


def rebuild_agent_context(context):
    """
    Rebuilds the conversation an agent runs on from a captured context window, giving
    each tool call and its result a matching identifier in the order the calls were
    made. The tool definitions are left out.

    Args:
        context (ContextTracker): The tracker holding the captured context window.

    Returns:
        history (list): The conversation in the shape the agent's loop carries it.
    """
    # Open the conversation, and the counts that pair each call with its result
    history = []
    calls_made = 0
    results_returned = 0
    notes_written = 0

    # Walk the capture in the order the model received it
    for block in context.blocks:
        kind = block["kind"]

        # Leave out the tool definitions
        if kind == "tool_schema":
            continue

        # Reopen the conversation with the instructions the agent follows
        if kind == "system_message":
            history.append({"role": "system", "content": block["content"]})

        # Restore a message addressed to the agent
        elif kind == "user_message":
            history.append({"role": "user", "content": block["content"]})

        # Restore a tool call, giving it the next identifier in the run
        elif kind == "tool_input":
            history.append(
                ResponseFunctionToolCall(
                    type="function_call",
                    call_id=f"call_{calls_made}",
                    name=block["name"],
                    arguments=block["content"],
                )
            )
            calls_made += 1

        # Restore a tool result under the call that asked for it
        elif kind == "tool_output":
            history.append(
                {
                    "type": "function_call_output",
                    "call_id": f"call_{results_returned}",
                    "output": block["content"],
                }
            )
            results_returned += 1

        # Restore anything the model wrote itself as the message it arrived as
        else:
            history.append(
                ResponseOutputMessage(
                    id=f"msg_{notes_written}",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponseOutputText(
                            type="output_text",
                            text=block["content"],
                            annotations=[],
                        )
                    ],
                )
            )
            notes_written += 1

    # Return the conversation the agent can pick up from
    return history


def flatten_agent_context(history):
    """
    Renders a conversation as a tagged transcript.

    Args:
        history (list): The conversation to render.

    Returns:
        transcript (str): One tagged line per message, tool call and tool result.
    """
    # Open the transcript
    transcript = []

    # Track whether the question has been seen
    question_seen = False

    # Hold the tool behind each call
    tool_by_call = {}

    # Tag each piece of the conversation by what it holds
    for item in history:
        # Tag the messages and results the agent holds as dictionaries
        if isinstance(item, dict):
            # Tag the instructions the agent follows
            if item.get("role") == "system":
                transcript.append(f"[System]: {item['content']}")
            # Tag the question the run is answering, and any compaction that replaced
            # what the run had gathered before it
            elif item.get("role") == "user":
                if question_seen:
                    transcript.append(f"[Earlier compaction]: {item['content']}")
                else:
                    transcript.append(f"[Question]: {item['content']}")
                    question_seen = True
            # Tag a result by the tool that returned it
            elif item.get("type") == "function_call_output":
                transcript.append(
                    f"[Tool result from {tool_by_call[item['call_id']]}]: {item['output']}"
                )
        # Tag a tool call the agent made, with the arguments it used
        elif item.type == "function_call":
            tool_by_call[item.call_id] = item.name
            transcript.append(f"[Tool call]: {item.name}({item.arguments})")
        # Tag anything the agent wrote itself
        else:
            written = "".join(getattr(part, "text", "") for part in getattr(item, "content", []))
            transcript.append(f"[Agent]: {written}")

    # Lay the tagged lines out one per line
    return "\n".join(transcript)


def compaction_to_context(compaction):
    """
    Reads a compaction as the text that would enter the agent's context window.

    Args:
        compaction (Any): What a compaction produced.

    Returns:
        text (str): The compaction as the agent would receive it, without the reasoning
                    and the objective.
    """
    # Serialize a shaped compaction, leaving out the reasoning and the objective
    if hasattr(compaction, "model_dump"):
        return json.dumps(
            compaction.model_dump(exclude={"reasoning", "objective"}),
            indent=2, ensure_ascii=False
        )

    # Hand back a plain text compaction as it was written
    return compaction


def encoder_for(model):
    """
    Resolves the encoder a model reads its tokens with.

    Args:
        model (str): The model whose own encoder is required.

    Returns:
        encoder (Encoding): The encoder registered for the model, or the GPT-4o/4.1/5
                            family encoder when the name is not recognized.
    """
    # Prefer the model's own registered encoder
    try:
        return tiktoken.encoding_for_model(model)

    # Fall back to the GPT-4o/4.1/5 family encoder only for unrecognized model names
    except Exception:
        return tiktoken.get_encoding("o200k_base")


def compaction_removals(history):
    """
    Separates a conversation into the part a compaction holds back and the part it
    takes out.

    The instructions the agent follows and the question it was asked are held back.
    Everything else is taken out, including any earlier compaction.

    Args:
        history (list): The conversation a compaction is replacing.

    Returns:
        held_back (list): The instructions and the question, in the order they were sent.
        removed (list): Everything else, in the order it was sent.
    """
    # Open the part held back and the part taken out
    held_back = []
    removed = []

    # Track whether the question has been seen
    question_seen = False

    # Walk the conversation, sorting each item into what stays and what goes
    for item in history:

        # Hold back the instructions the agent follows
        if isinstance(item, dict) and item.get("role") == "system":
            held_back.append(item)

        # Hold back the question, the first message addressed to the agent
        elif isinstance(item, dict) and item.get("role") == "user" and not question_seen:
            held_back.append(item)
            question_seen = True

        # Take out everything else, any earlier compaction included
        else:
            removed.append(item)

    # Report what stays and what goes
    return held_back, removed


def window_text(context):
    """
    Reads a captured context window as one block of text.

    Args:
        context (ContextTracker): The tracker holding the captured window.

    Returns:
        text (str): Every block's text, run together and whitespace normalized.
    """
    # Run the blocks together, collapsing the whitespace between words
    return " ".join(" ".join(block["content"].split()) for block in context.blocks)


def count_excerpts(compaction_text, source_text, run_length=8):
    """
    Counts the excerpts a compaction copied from the text it was written from.

    Args:
        compaction_text (str): The compaction as the agent would receive it.
        source_text (str): The text the compaction was written from.
        run_length (int): The number of consecutive words that make an excerpt.
                          Defaults to 8.

    Returns:
        excerpts (int): The number of separate excerpts the source holds word for word.
    """
    # Read the compaction as words, leaving out the doc_ids it cites and any
    # punctuation the structure puts around them
    words = [word for word in compaction_text.split()
             if not re.fullmatch(r"[0-9a-f-]{8,}", word.strip("(),:\"'{}[]"))]

    # Open the count of excerpts and the position being read from
    excerpts, at = 0, 0

    # Slide a run of words along the compaction
    while at <= len(words) - run_length:
        # Check whether the source holds this run word for word
        if " ".join(words[at:at + run_length]).lower() in source_text.lower():
            # Count the excerpt and step past it
            excerpts += 1
            at += run_length
        # Move on a word when this run was not copied
        else:
            at += 1

    # Report how many excerpts were copied
    return excerpts


def score_compaction(compaction_text, source_text, replaced_tokens, key_facts, encoder):
    """
    Measures what a compaction carried out of the window and how it carried it.

    Args:
        compaction_text (str): The compaction as the agent would receive it.
        source_text (str): The text of the window the compaction was written from.
        replaced_tokens (int): The size of the tool calls the compaction replaced.
        key_facts (dict): The text a compaction should carry, by what each piece is.
        encoder (Encoding): The encoder the agent's model reads tokens with.

    Returns:
        score (dict): What the compaction carried, how it carried it, and its size.
    """
    # Collect the checklist text the compaction carried
    kept = [fact for fact in key_facts if fact.lower() in compaction_text.lower()]

    # Measure the compaction in tokens
    tokens = len(encoder.encode(compaction_text))

    # Report what it carried, how it carried it, and the room it takes
    return {
        "recall": len(kept) / len(key_facts),
        "lost": [fact for fact in key_facts if fact not in kept],
        "excerpts": count_excerpts(compaction_text, source_text),
        "cites": len(set(re.findall(r"\b[0-9a-f]{8}\b", compaction_text))),
        "tokens": tokens,
        "reduction": 1 - tokens / replaced_tokens,
    }


def compare_compactions(compactions, source_text, replaced_tokens, key_facts, encoder):
    """
    Displays the compactions side by side.

    Args:
        compactions (dict): What each compaction produced, by quality.
        source_text (str): The text of the window the compactions were written from.
        replaced_tokens (int): The size of the tool calls the compactions replaced.
        key_facts (dict): The text a compaction should carry, by what each piece is.
        encoder (Encoding): The encoder the agent's model reads tokens with.
    """
    # Name each column and say what it asks
    columns = [
        ("Recall", "of the checklist carried"),
        ("Excerpts", "copied word for word"),
        ("Cites", "documents identified"),
        ("Information Lost", "what the agent can no longer see"),
        ("Token Size", "compaction / tool calls replaced"),
    ]

    # Write the header, one column per measure
    header = "".join(
        f"<th style='padding:8px 12px;text-align:center;border-bottom:1px solid var(--jp-border-color2,#d0d7de)'>"
        f"{name}<br><span style='font-weight:400;opacity:.6;font-size:.85em'>{asks}</span></th>"
        for name, asks in columns
    )

    # Write one row per compaction
    body = ""
    for quality, compaction in compactions.items():
        # Measure this compaction as the agent would receive it
        score = score_compaction(
            compaction_to_context(compaction), source_text, replaced_tokens, key_facts,
            encoder,
        )

        # Spell out each thing the compaction dropped, or say that it dropped nothing
        if score["lost"]:
            # Name the missing text, then say in words what that text was
            lost = "".join(
                f"<div style='margin:2px 0'>"
                f"<code style='background:var(--jp-layout-color2,#eaeef2);padding:1px 5px;"
                f"border-radius:3px'>{fact}</code> "
                f"<span style='opacity:.75'>{key_facts[fact]}</span></div>"
                for fact in score["lost"]
            )
        else:
            # Mark a compaction that dropped none of the checklist
            lost = "<span style='opacity:.6'>nothing on the checklist</span>"

        # Lay the measures out in the order the header names them, each with the way
        # it sits in its cell
        values = [
            (f"{score['recall']:.0%}", "center"),
            (f"{score['excerpts']}", "center"),
            (f"{score['cites']}", "center"),
            (lost, "left"),
            (f"{score['tokens']:,} / {replaced_tokens:,}"
             f"<br><span style='opacity:.6;font-size:.85em'>"
             f"{score['reduction']:.0%} reduction</span>", "center"),
        ]

        # Write the row, naming the prompt that produced it
        body += (
            f"<tr style='vertical-align:top'><td style='padding:8px 12px'><b>{quality}</b></td>"
            + "".join(
                f"<td style='padding:8px 12px;text-align:{align}'>{value}</td>"
                for value, align in values
            )
            + "</tr>"
        )

    # Render the table
    display(HTML(
        "<div style='overflow-x:auto;margin:10px 0 30px'>"
        "<table style='border-collapse:collapse;font-size:.95em'>"
        f"<tr><th style='padding:8px 12px;text-align:left;border-bottom:1px solid var(--jp-border-color2,#d0d7de)'>Compaction</th>{header}</tr>"
        f"{body}</table></div>"
    ))

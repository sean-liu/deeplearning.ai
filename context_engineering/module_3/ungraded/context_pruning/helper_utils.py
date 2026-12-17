import inspect
import json
import os
import pickle
import random
import uuid
from collections import defaultdict

import ipywidgets as widgets
import numpy as np
import pandas as pd
import tiktoken
from chromadb.utils.embedding_functions import ChromaBm25EmbeddingFunction, SentenceTransformerEmbeddingFunction
from IPython.display import HTML, Markdown, clear_output, display
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

import console_output


def json_entry_viewer(file_path="./bcp_corpus.json"):
    """
    Creates an interactive viewer for displaying specific entries from a JSON corpus.
    
    The viewer uses an integer slider to navigate through the list of documents
    and includes buttons to toggle between viewing the raw text, standard metadata, 
    dense embeddings, and sparse embeddings of the selected entry.

    Navigation is supported by step buttons and a number box for exact index entry.

    Args:
        file_path (str): The file system path to the JSON corpus.

    """
    # Attempt to load the JSON file containing the corpus data
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        
        # Assign the return value to a variable before exiting
        error_result = None
        return error_result
    except json.JSONDecodeError:
        print(f"Error: The file '{file_path}' is not a valid JSON file.")
        
        # Assign the return value to a variable before exiting
        error_result = None
        return error_result

    # Check if the data is a list and contains items
    if not isinstance(data, list) or len(data) == 0:
        print("Error: The JSON file must contain a non-empty list of entries.")
        
        # Assign the return value to a variable before exiting
        error_result = None
        return error_result

    # Store the highest valid index
    max_index = len(data) - 1

    # Generate a random starting index within the bounds of the dataset
    start_index = random.randint(0, max_index)

    # Initialize a dictionary to store the current view mode
    view_state = {'mode': 'text'}

    # Initialize the integer slider widget for entry selection
    entry_slider = widgets.IntSlider(
        value=start_index,
        min=0,
        max=max_index,
        step=1,
        description='Entry Index:',
        disabled=False,
        continuous_update=False,
        orientation='horizontal',
        readout=False,
        readout_format='d',
        layout=widgets.Layout(width='60%')
    )

    # Create a button for stepping back exactly one index
    btn_prev = widgets.Button(
        description='◀',
        tooltip='Previous entry',
        layout=widgets.Layout(width='40px')
    )

    # Create a button for stepping forward exactly one index
    btn_next = widgets.Button(
        description='▶',
        tooltip='Next entry',
        layout=widgets.Layout(width='40px')
    )

    # Create a number box for typing an exact index, bounded to the dataset
    entry_box = widgets.BoundedIntText(
        value=start_index,
        min=0,
        max=max_index,
        step=1,
        tooltip='Jump to an exact entry index',
        layout=widgets.Layout(width='80px')
    )

    # Create a label showing the highest available index
    total_label = widgets.Label(value=f"/ {max_index}")

    # Keep the slider and the number box synchronized in both directions
    widgets.link((entry_slider, 'value'), (entry_box, 'value'))

    # Group the navigation controls horizontally
    nav_box = widgets.HBox([entry_slider, btn_prev, btn_next, entry_box, total_label])

    # Create a button for displaying the raw text, set as active by default
    btn_text = widgets.Button(
        description='Text',
        button_style='primary',
        icon='check',
        tooltip='View raw text'
    )

    # Create a button for displaying standard metadata
    btn_metadata = widgets.Button(
        description='Metadata',
        button_style='',
        icon='',
        tooltip='View standard metadata tags'
    )

    # Create a button for displaying the dense embeddings
    btn_dense = widgets.Button(
        description='Dense Embeddings',
        button_style='',
        icon='',
        tooltip='View dense embeddings'
    )

    # Create a button for displaying the sparse embeddings
    btn_sparse = widgets.Button(
        description='Sparse Embeddings',
        button_style='',
        icon='',
        tooltip='View sparse embeddings'
    )

    # Group the toggle buttons horizontally
    button_box = widgets.HBox([btn_text, btn_metadata, btn_dense, btn_sparse])

    # Initialize the HTML widget for content display
    entry_display = widgets.HTML(
        value="",
        layout=widgets.Layout(
            width='100%',
            height='360px',
            border='1px solid var(--jp-border-color2)',
            margin='10px 0 0 0',
            padding='0'
        )
    )

    # Define the function to update the HTML display based on the selected index and mode
    def update_display(index, mode):
        # Extract the relevant entry from the loaded data
        entry = data[index]
        
        # Extract the document ID with a fallback
        docid = entry.get("docid", "Unknown ID")

        # Determine the content to display based on the active view mode
        if mode == 'text':
            content_title = "Text"
            content_body = entry.get("text", "No text available.")
        elif mode == 'metadata':
            content_title = "Standard Metadata"
            # Read the metadata the entry carries alongside its text
            meta = entry.get("metadata", {})

            # Format the metadata as pretty JSON, or display a fallback if empty
            if meta:
                content_body = json.dumps(meta, indent=2)
            else:
                content_body = "No standard metadata available."
        elif mode == 'dense':
            content_title = "Dense Embeddings"
            content_body = str(entry.get("dense_embedding", "No dense embeddings available."))
        elif mode == 'sparse':
            content_title = "Sparse Embeddings"
            sparse_data = entry.get("sparse_embedding", "No sparse embeddings available.")
            
            # Format sparse data as a string if it is a dictionary
            if isinstance(sparse_data, dict):
                content_body = json.dumps(sparse_data, indent=2)
            else:
                content_body = str(sparse_data)
        else:
            content_title = "Content"
            content_body = "Unknown view mode."

        # Construct the HTML content using a grid layout for a left column and spacing
        html_content = (
            f"<div style='"
            f"  height: 100%;" 
            f"  overflow-y: auto;"
            f"  box-sizing: border-box;"
            f"  padding: 10px;"
            f"  background-color: var(--jp-layout-color1);"
            f"  color: var(--jp-ui-font-color0);"
            f"  display: grid;"
            f"  grid-template-columns: 150px 1fr;"
            f"  row-gap: 20px;"
            f"  column-gap: 15px;"
            f"  font-family: var(--jp-ui-font-family);"
            f"'>"
            f"  <div style='font-weight: bold;'>Document ID</div>"
            f"  <div>{docid}</div>"
            f"  <div style='font-weight: bold;'>{content_title}</div>"
            f"  <div>"
            f"      <pre style='"
            f"        margin: 0;"
            f"        font-family: var(--jp-code-font-family);"
            f"        white-space: pre-wrap;"
            f"        word-wrap: break-word;"
            f"      '>{content_body}</pre>"
            f"  </div>"
            f"</div>"
        )
        
        # Assign the constructed HTML to the display widget
        entry_display.value = html_content

    # Define a helper function to visually update the active button state
    def set_active_button(clicked_btn):
        # Reset all buttons to their default, inactive state
        btn_text.button_style = ''
        btn_text.icon = ''
        btn_metadata.button_style = ''
        btn_metadata.icon = ''
        btn_dense.button_style = ''
        btn_dense.icon = ''
        btn_sparse.button_style = ''
        btn_sparse.icon = ''
        
        # Apply active styling and an icon to the clicked button
        clicked_btn.button_style = 'primary'
        clicked_btn.icon = 'check'

    # Define the event handler for slider value changes
    def on_slider_change(change):
        # Check if the value actually changed
        if change['type'] == 'change' and change['name'] == 'value':
            # Trigger the display update with the new slider index and current mode
            update_display(change['new'], view_state['mode'])

    # Define the event handler for the previous entry button click
    def on_prev_clicked(b):
        # Decrement by one index while respecting the lower bound
        if entry_slider.value > entry_slider.min:
            entry_slider.value -= 1

    # Define the event handler for the next entry button click
    def on_next_clicked(b):
        # Increment by one index while respecting the upper bound
        if entry_slider.value < entry_slider.max:
            entry_slider.value += 1

    # Define the event handler for the text button click
    def on_text_clicked(b):
        view_state['mode'] = 'text'
        set_active_button(b)
        update_display(entry_slider.value, view_state['mode'])

    # Define the event handler for the metadata button click
    def on_metadata_clicked(b):
        view_state['mode'] = 'metadata'
        set_active_button(b)
        update_display(entry_slider.value, view_state['mode'])

    # Define the event handler for the dense embeddings button click
    def on_dense_clicked(b):
        view_state['mode'] = 'dense'
        set_active_button(b)
        update_display(entry_slider.value, view_state['mode'])

    # Define the event handler for the sparse embeddings button click
    def on_sparse_clicked(b):
        view_state['mode'] = 'sparse'
        set_active_button(b)
        update_display(entry_slider.value, view_state['mode'])

    # Attach the event handler to the slider
    entry_slider.observe(on_slider_change, names='value')

    # Attach click event handlers to the navigation buttons
    btn_prev.on_click(on_prev_clicked)
    btn_next.on_click(on_next_clicked)

    # Attach click event handlers to the buttons
    btn_text.on_click(on_text_clicked)
    btn_metadata.on_click(on_metadata_clicked)
    btn_dense.on_click(on_dense_clicked)
    btn_sparse.on_click(on_sparse_clicked)

    # Populate the initial view using the starting index and default mode
    update_display(entry_slider.value, view_state['mode'])

    # Combine the navigation, buttons, and display widgets into a vertical layout
    ui = widgets.VBox([nav_box, button_box, entry_display])
    
    # Render the combined UI in the notebook cell
    display(ui)


    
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


def unit_vector(local_ef, text):
    """
    Encodes text as a vector scaled to unit length.

    Args:
        local_ef (callable): The embedding function used to vectorize the text.
        text (str): The text to encode.

    Returns:
        vector (numpy.ndarray): The text's unit length vector.
    """
    # Encode the text into a vector
    vector = np.asarray(local_ef([text])[0], dtype=float)

    # Scale it to unit length
    return vector / (np.linalg.norm(vector) + 1e-9)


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


def display_context_consumption_comparison(query, saved_name, saved_path, current_name, current_results):
    """
    Displays a comparison between a previously saved run and the run just executed,
    covering the answer each arrived at and the tokens each consumed.

    Args:
        query (str): The question both runs were asked.
        saved_name (str): The label for the run read from disk.
        saved_path (str): The path of the .pkl file holding that run's results.
        current_name (str): The label for the run just executed.
        current_results (list): The current run's token tracker, context tracker and answer.
    """

    def _read_run(source):
        """
        Reads a run's token totals, answer and document count, from a saved file or from
        the run just made.

        Args:
            source (str | list): A saved .pkl path, or a token tracker, context tracker and answer.

        Returns:
            run (dict): The token totals per category, the answer and the document count.
        """
        # Read a run written to disk by save_run_results.
        if isinstance(source, (str, os.PathLike)):
            # Open the saved results for binary reading.
            with open(source, "rb") as f:
                # Deserialize the stored results dictionary.
                saved = pickle.load(f)
            # Return the saved run in the shape the comparison works with.
            return {
                "totals": saved["totals"],
                "answer": saved["answer"],
                "documents": saved["documents_in_context"],
            }

        # Unpack a run handed over directly from the notebook.
        tracker, context, answer = source

        # Open the running total of documents the searches returned.
        documents_in_context = 0

        # Read every result a search sent back.
        for block in context.blocks:
            # Skip anything other than a tool result.
            if block["kind"] != "tool_output":
                continue

            # Leave a result that does not parse out of the total.
            try:
                results = json.loads(block["content"]).get("results", [])
            except ValueError:
                continue

            # Count each document this search returned.
            documents_in_context += sum(
                1 for result in results if isinstance(result, dict) and "doc_id" in result
            )

        # Return the live run in the same shape.
        return {
            "totals": tracker.totals,
            "answer": answer,
            "documents": documents_in_context,
        }

    def _rgba(hex_color, alpha):
        """
        Converts a hexadecimal color to an rgba formatted string.

        Args:
            hex_color (str): The solid hex color string.
            alpha (float): The opacity value from zero to one.

        Returns:
            rgba_string (str): The formatted rgba color string.
        """
        # Remove leading hash from string.
        hex_color = hex_color.lstrip("#")
        # Extract integer color components.
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        # Create rgba string with opacity.
        rgba_string = f"rgba({r}, {g}, {b}, {alpha})"
        # Return final rgba string.
        return rgba_string

    def _fit_text(x, y, label, color, box_width, font_size=12):
        """
        Builds an SVG text element styled to fit within constraints.

        Args:
            x (float): The horizontal center coordinate.
            y (float): The vertical baseline coordinate.
            label (str): The text content to display.
            color (str): The fill color string.
            box_width (float): The width of the bounding box.
            font_size (int): The text font size.

        Returns:
            text_element (str): The formatted SVG text element.
        """
        # Define inner box margin.
        inner_width = box_width - 12
        # Estimate text rendering width.
        estimated_width = len(str(label)) * font_size * 0.6
        # Apply fitting attribute if needed.
        fit_attr = (
            f' textLength="{inner_width}" lengthAdjust="spacingAndGlyphs"'
            if estimated_width > inner_width else ""
        )
        # Assemble SVG text element.
        text_element = (
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{font_size}" '
            f'text-anchor="middle" font-weight="bold"{fit_attr}>{label}</text>'
        )
        # Return formatted text element.
        return text_element

    def _overhead_stats(run):
        """
        Calculates primary statistics including out-of-context overhead usage.

        Args:
            run (dict): The run to process.

        Returns:
            all_total (int): The token count across all calls.
            ctx_total (int): The token count within context window.
            overhead (int): The calculated out-of-context token overhead.
        """
        # Sum every category's total.
        all_total = sum(run["totals"].values())
        # Read the tokens consumed outside the context window.
        overhead = run["totals"]["out_of_context"]
        # Return calculated overhead statistics.
        return all_total, all_total - overhead, overhead

    def _diff_text(v1, v2):
        """
        Calculates the percentage difference between two values.

        Args:
            v1 (int): The baseline value.
            v2 (int): The comparison value.

        Returns:
            text (str): The formatted percentage difference string.
        """
        # Calculate percentage change.
        pct = abs(v1 - v2) / abs(v1) * 100 if v1 != 0 else 0.0
        # Handle reduction case.
        if v2 < v1:
            return f"{pct:.2f}% (Reduction)"
        # Handle increase case.
        if v2 > v1:
            return f"{pct:.2f}% (Increase)"
        # Handle no change case.
        return "0.00% (No Change)"

    # Read both runs into the same shape.
    saved_run = _read_run(saved_path)
    current_run = _read_run(current_results)

    # Read the per-category totals of both runs.
    totals_1 = saved_run["totals"]
    totals_2 = current_run["totals"]

    # Calculate headline totals for both runs.
    all_1, ctx_1, ovh_1 = _overhead_stats(saved_run)
    all_2, ctx_2, ovh_2 = _overhead_stats(current_run)

    # Define shared border style.
    _border = "1px solid var(--jp-border-color2, #ced4da)"
    # Define table header style.
    _th = f"border: {_border}; padding: 8px 14px; text-align: center; font-weight: bold;"
    # Define standard cell style.
    _td = f"border: {_border}; padding: 8px 14px; text-align: center;"
    # Define label cell style.
    _lbl = f"border: {_border}; padding: 8px 14px; text-align: left; font-weight: bold;"
    # Define wrapping cell style for free text.
    _txt = f"border: {_border}; padding: 8px 14px; text-align: left;"

    # Assemble the query and answers table.
    answers_table_html = f"""
    <div style="width: 100%; max-width: 100%; overflow-x: auto; margin-bottom: 25px;">
        <h3 style="text-align: center; color: var(--jp-ui-font-color1);">Query and Answers</h3>
        <table style="border-collapse: collapse; width: 100%; color: var(--jp-ui-font-color1);">
            <tbody>
                <tr><td style='{_lbl}'>Query</td><td style='{_txt}'>{query}</td></tr>
                <tr><td style='{_lbl}'>{saved_name} Answer</td><td style='{_txt}'>{saved_run["answer"]}</td></tr>
                <tr><td style='{_lbl}'>{current_name} Answer</td><td style='{_txt}'>{current_run["answer"]}</td></tr>
            </tbody>
        </table>
    </div>
    """
    # Display the query and answers table.
    display(HTML(answers_table_html))

    # Define columns for header row.
    _columns = [
        'Total "All API Calls" Tokens',
        'Total "Context Window" Tokens',
        "Out-of-Context Overhead",
    ]
    # Format the header row.
    _header = (
        f"<tr><th style='{_th}'></th>"
        + "".join(f"<th style='{_th}'>{col}</th>" for col in _columns)
        + "</tr>"
    )

    def _value_row(name, values):
        """
        Generates an HTML formatted row for tabular data display.

        Args:
            name (str): The display label for the row.
            values (list): The list of numerical values.

        Returns:
            row_html (str): The constructed HTML string.
        """
        # Format individual value cells.
        cells = "".join(f"<td style='{_td}'>{v:,}</td>" for v in values)
        # Return complete table row.
        return f"<tr><td style='{_lbl}'>{name}</td>{cells}</tr>"

    # Format the difference cells for each headline figure.
    _diff_cells = "".join(
        f"<td style='{_td} font-weight: bold;'>{_diff_text(v1, v2)}</td>"
        for v1, v2 in ((all_1, all_2), (ctx_1, ctx_2), (ovh_1, ovh_2))
    )

    # Assemble comparison table HTML.
    comparison_table_html = f"""
    <div style="width: 100%; max-width: 100%; overflow-x: auto; margin-bottom: 25px;">
        <h3 style="text-align: center; color: var(--jp-ui-font-color1);">Overall Token Comparison</h3>
        <table style="border-collapse: collapse; width: 100%; color: var(--jp-ui-font-color1);">
            <thead>{_header}</thead>
            <tbody>
                {_value_row(saved_name, [all_1, ctx_1, ovh_1])}
                {_value_row(current_name, [all_2, ctx_2, ovh_2])}
                <tr><td style='{_lbl}'>Difference</td>{_diff_cells}</tr>
            </tbody>
        </table>
    </div>
    """
    # Display the comparison table.
    display(HTML(comparison_table_html))

    # Format visual chart caption.
    caption = (
        f'Sankey comparison of Context Window token consumptions of '
        f'“{saved_name}” against “{current_name}”.'
    )
    # Display the chart caption.
    display(HTML(
        f'<h3 style="text-align: center; color: var(--jp-ui-font-color1);">{caption}</h3>'
    ))

    def make_sankey_svg(title, val1, val2, name1, name2, color_box, color_flow, multiplier):
        """
        Constructs an SVG chart graphic depicting flow between values.

        Args:
            title (str): The main title for the chart.
            val1 (int): The initial baseline value.
            val2 (int): The secondary comparison value.
            name1 (str): The text label for baseline value.
            name2 (str): The text label for comparison value.
            color_box (str): The specified color for chart boxes.
            color_flow (str): The specified color for chart flows.
            multiplier (float): The scaling multiplier applied.

        Returns:
            svg_output (str): The finalized SVG HTML content.
        """
        # Define visual gap space.
        gap = 12
        # Define minimum height threshold.
        min_h = 30
        # Calculate scaled height one.
        h1 = max(min_h, val1 * multiplier)
        # Calculate scaled height two.
        h2 = max(min_h, val2 * multiplier)

        # Default to one if zero.
        if val1 == 0 and val2 == 0:
            val1, val2 = 1, 1

        # Format primary display label.
        label1 = f"{name1}: {val1:,}"
        # Format secondary display label.
        label2 = f"{name2}: {val2:,}"

        # Check if decreasing or stable.
        if val1 >= val2:
            # Calculate value difference.
            val_diff = val1 - val2
            # Calculate percentage difference.
            pct_diff = (val_diff / val1) * 100 if val1 > 0 else 0
            # Calculate visual difference height.
            h_diff = max(min_h, val_diff * multiplier) if val_diff > 0 else 0
            # Determine vertical anchor position.
            anchor_y = 10 + (h1 * (val2 / val1))
            # Calculate total SVG height.
            svg_height = max(h1, h2 + gap + h_diff) + 30
            # Set difference stroke color.
            color_stroke_diff = "#388E3C"
            # Set difference fill color.
            color_fill_diff = "rgba(56, 142, 60, 0.05)"
            # Set difference bridge color.
            color_bridge_diff = "rgba(56, 142, 60, 0.25)"

            # Format reduction callout label.
            diff_label = f"Reduction: -{pct_diff:.1f}%"

            # Initialize difference elements string.
            diff_elements = ""
            # Construct elements if difference exists.
            if val_diff > 0:
                diff_elements = f'''
                <path d="M 150 {anchor_y} C 300 {anchor_y}, 300 {10 + h2 + gap}, 450 {10 + h2 + gap}
                      L 450 {10 + h2 + gap + h_diff} C 300 {10 + h2 + gap + h_diff}, 300 {10 + h1}, 150 {10 + h1} Z" fill="{color_bridge_diff}"/>
                <rect x="450" y="{10 + h2 + gap}" width="140" height="{h_diff}" fill="{color_fill_diff}" stroke="{color_stroke_diff}" stroke-width="2" stroke-dasharray="4,4" rx="4"/>
                {_fit_text(520, 10 + h2 + gap + h_diff / 2 + 5, diff_label, color_stroke_diff, 140)}
                '''
            # Construct main visual layout.
            svg_content = f'''
                <rect x="10" y="10" width="140" height="{h1}" fill="{color_box}" rx="4"/>
                {_fit_text(80, 10 + h1 / 2 + 5, label1, "white", 140)}
                <path d="M 150 10 C 300 10, 300 10, 450 10 L 450 {10 + h2} C 300 {10 + h2}, 300 {anchor_y}, 150 {anchor_y} Z" fill="{color_flow}"/>
                {diff_elements}
                <rect x="450" y="10" width="140" height="{h2}" fill="{color_box}" rx="4"/>
                {_fit_text(520, 10 + h2 / 2 + 5, label2, "white", 140)}
            '''
        # Handle increasing flow condition.
        else:
            # Calculate value difference.
            val_diff = val2 - val1
            # Calculate percentage difference.
            pct_diff = (val_diff / val1) * 100 if val1 > 0 else 0
            # Calculate visual difference height.
            h_diff = max(min_h, val_diff * multiplier)
            # Determine vertical anchor position.
            anchor_y = 10 + (h2 * (val1 / val2))
            # Calculate total SVG height.
            svg_height = max(h1 + gap + h_diff, h2) + 30
            # Set difference stroke color.
            color_stroke_diff = "#D32F2F"
            # Set difference fill color.
            color_fill_diff = "rgba(211, 47, 47, 0.05)"
            # Set difference bridge color.
            color_bridge_diff = "rgba(211, 47, 47, 0.25)"
            # Format increase callout label.
            diff_label = f"Increase: +{pct_diff:.1f}%"
            # Construct increase visual elements.
            diff_elements = f'''
            <path d="M 150 {10 + h1 + gap} C 300 {10 + h1 + gap}, 300 {anchor_y}, 450 {anchor_y}
                 L 450 {10 + h2} C 300 {10 + h2}, 300 {10 + h1 + gap + h_diff}, 150 {10 + h1 + gap + h_diff} Z" fill="{color_bridge_diff}"/>
            <rect x="10" y="{10 + h1 + gap}" width="140" height="{h_diff}" fill="{color_fill_diff}" stroke="{color_stroke_diff}" stroke-width="2" stroke-dasharray="4,4" rx="4"/>
            {_fit_text(80, 10 + h1 + gap + h_diff / 2 + 5, diff_label, color_stroke_diff, 140)}
            '''
            # Construct main visual layout.
            svg_content = f'''
                <rect x="10" y="10" width="140" height="{h1}" fill="{color_box}" rx="4"/>
                {_fit_text(80, 10 + h1 / 2 + 5, label1, "white", 140)}
                {diff_elements}
                <path d="M 150 10 C 300 10, 300 10, 450 10 L 450 {anchor_y} C 300 {anchor_y}, 300 {10 + h1}, 150 {10 + h1} Z" fill="{color_flow}"/>
                <rect x="450" y="10" width="140" height="{h2}" fill="{color_box}" rx="4"/>
                {_fit_text(520, 10 + h2 / 2 + 5, label2, "white", 140)}
            '''

        # Wrap SVG content markup.
        svg_output = f'''
        <div style="margin-bottom: 30px;">
            <div style="font-size: 16px; font-weight: bold; margin-bottom: 10px; color: var(--jp-ui-font-color1);">{title}</div>
            <svg viewBox="0 0 600 {svg_height}" width="100%" height="{svg_height}px" style="max-width: 800px; display: block;">
                {svg_content}
            </svg>
        </div>
        '''

        # Return complete SVG string.
        return svg_output

    # Define token scale factor.
    TOKEN_MULT = 0.004
    # Define document scale factor.
    DOC_MULT = 0.8

    # Define documents metric color.
    DOCS_COLOR = "#546E7A"

    # Pair the system prompt with the tool definition.
    prompt_1 = totals_1["system_messages"] + totals_1["tool_definition"]
    prompt_2 = totals_2["system_messages"] + totals_2["tool_definition"]

    # Define metrics data tuples.
    metrics = [
        ("SYSTEM MESSAGES + TOOL DEFINITION", prompt_1, prompt_2, console_output.SYSTEM_MESSAGES, TOKEN_MULT),
        ("USER MESSAGES", totals_1["user_messages"], totals_2["user_messages"], console_output.USER_MESSAGES, TOKEN_MULT),
        ("TOOL INPUT", totals_1["tool_input"], totals_2["tool_input"], console_output.TOOL_INPUT, TOKEN_MULT),
        ("TOOL OUTPUT", totals_1["tool_output"], totals_2["tool_output"], console_output.TOOL_OUTPUT, TOKEN_MULT),
        ("AGENT'S RESPONSE", totals_1["agent_response"], totals_2["agent_response"], console_output.AGENT_RESPONSE, TOKEN_MULT),
        ("DOCUMENTS IN THE CONTEXT WINDOW", saved_run["documents"], current_run["documents"], DOCS_COLOR, DOC_MULT),
    ]

    # Build Sankey ribbon elements.
    sankey_charts = "".join(
        make_sankey_svg(
            title, val1, val2, saved_name, current_name,
            color_box, _rgba(color_box, 0.4), multiplier,
        )
        for title, val1, val2, color_box, multiplier in metrics
    )

    # Compile final layout container.
    html_sankey = f"""
    <div style="display: flex; flex-direction: column; width: 100%; padding: 10px;">
        {sankey_charts}
    </div>
    """

    # Display final compiled charts.
    display(HTML(html_sankey))

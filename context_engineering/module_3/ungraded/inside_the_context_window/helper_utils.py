import inspect
import json
import os
import pickle
import random
import uuid
from collections import defaultdict

from chromadb.utils.embedding_functions import ChromaBm25EmbeddingFunction, SentenceTransformerEmbeddingFunction
from IPython.display import HTML, Markdown, clear_output, display
import ipywidgets as widgets
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm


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


def setup_chroma_collection(chroma_client, collection_name, json_file_path="bcp_corpus.json", exclude_indices=None):
    """
    Connects to a local ChromaDB instance, ingests the corpus's text, metadata and
    precomputed dense embeddings from a JSON file, and pairs the collection with a
    BM25 sparse index built from the corpus's precomputed sparse embeddings.

    Args:
        chroma_client (chromadb.ClientAPI): The pre-instantiated ChromaDB client object.
        collection_name (str): The name of the target collection to retrieve or create.
        json_file_path (str): The file path to the local JSON dataset used for ingestion.
        exclude_indices (iterable): Optional entry indexes to skip during ingestion. Defaults to None.

    Returns:
        collection (HybridCollection): The connected collection paired with its sparse index, ready for querying.
    """
    # Open the specified JSON file in read mode with UTF-8 encoding
    with open(json_file_path, "r", encoding="utf-8") as f:
        # Parse the JSON file contents into a list of entries
        full_data = json.load(f)

    # Drop any excluded entries
    if exclude_indices is not None:
        # Build a set of the excluded indexes
        excluded = set(exclude_indices)
        # Keep only the entries whose index is not excluded
        full_data = [item for i, item in enumerate(full_data) if i not in excluded]

    # Extract the identifier of every entry the corpus carries
    ids = [str(item["docid"]) for item in full_data]

    # Attempt to retrieve the collection without a default embedding function
    try:
        # Retrieve the collection matching the provided name
        collection = chroma_client.get_collection(name=collection_name)
        # Query the database for the current document count
        doc_count = collection.count()

        # Check if the database already contains records
        if doc_count > 0:
            # Print a status message indicating the ingestion process will be bypassed
            print("Database found. Skipping ingestion.\n")

        # Handle the scenario where the collection exists but has no documents
        else:
            # Print a status message indicating ingestion will begin
            print("Collection exists but is empty. Proceeding with ingestion...\n")
            # Trigger the exception block to initiate the ingestion routine
            raise ValueError("Empty collection")

    # Handle cases where the collection is missing or an empty collection error was raised
    except (ValueError, Exception):
        # Print a status message outlining the build process
        print(f"Database not found or empty. Building '{collection_name}' from {json_file_path}...")

        # Attempt to clean up any corrupted or partially created collections
        try:
            # Delete the collection matching the provided name
            chroma_client.delete_collection(collection_name)
        # Catch errors if the collection cannot be deleted
        except:
            # Ignore the deletion error and proceed
            pass

        # Create a fresh collection
        collection = chroma_client.create_collection(name=collection_name)

        # Extract the full document text directly from the file
        documents = [item["text"] for item in full_data]
        # Extract the precomputed dense embeddings directly from the file
        embeddings = [item["dense_embedding"] for item in full_data]

        # Keep only the metadata values Chroma accepts as stored fields
        metadatas = [
            {k: v for k, v in item.get("metadata", {}).items()
             if isinstance(v, (str, int, float, bool))}
            for item in full_data
        ]

        # Define the batch size for ingestion
        BATCH_SIZE = 50

        # Iterate through the prepared data lists in batches using a progress bar
        for i in tqdm(range(0, len(ids), BATCH_SIZE), desc="Ingesting batches"):
            # Include the pre-calculated embeddings in the add call
            collection.add(
                ids=ids[i : i + BATCH_SIZE],
                documents=documents[i : i + BATCH_SIZE],
                embeddings=embeddings[i : i + BATCH_SIZE],
                metadatas=metadatas[i : i + BATCH_SIZE]
            )

        # Print a completion message after the loop finishes
        print("Ingestion complete.\n")

    # Read the precomputed sparse vector of every entry the collection holds
    sparse_vectors = [item["sparse_embedding"] for item in full_data]

    # Construct the sparse index over the same entries that were ingested
    sparse_index = BM25SparseIndex(doc_ids=ids, sparse_vectors=sparse_vectors)

    # Print a status message indicating the collection is ready
    print(f"Ready to use collection: {collection_name}")

    # Return the collection paired with its sparse index
    return HybridCollection(collection=collection, sparse_index=sparse_index)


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


def save_run_results(tokens_tracker, context_tracker, answer, filename):
    """
    Writes a run's token totals, its final answer and the number of documents its
    context window carried into a pickle file.

    Args:
        tokens_tracker (TokensTracker): The token tracker returned by the agent's run.
        context_tracker (ContextTracker): The context tracker returned by the agent's run.
        answer (str): The final answer the run arrived at.
        filename (str): The path of the output .pkl file to write.
    """
    # Open the running total of documents the searches returned
    documents_in_context = 0

    # Read every result a search sent back
    for block in context_tracker.blocks:
        # Skip anything other than a tool result
        if block["kind"] != "tool_output":
            continue

        # Leave a result that does not parse out of the total
        try:
            results = json.loads(block["content"]).get("results", [])
        except ValueError:
            continue

        # Count each document this search returned
        documents_in_context += sum(
            1 for result in results if isinstance(result, dict) and "doc_id" in result
        )

    # Gather the run's token totals alongside what it produced
    run_results = {
        "format_version": 1,
        "totals": tokens_tracker.totals,
        "answer": answer,
        "documents_in_context": documents_in_context,
    }

    # Open the target file for binary writing
    with open(filename, "wb") as f:
        # Serialize the assembled results dictionary into the open file
        pickle.dump(run_results, f)

    # Report where the run's results were written
    print(f"Run results saved to {filename}")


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


def display_chroma_instructions():
    """
    Renders and displays the Chroma setup instructions as formatted Markdown within a notebook environment.
    """
    # Define the instruction steps and image references as a multiline string
    chroma_instructions = """
1. Log in to your [Chroma](https://www.trychroma.com/) account.
   
2. Ensure your account setup is complete. Click `Databases` (red rectangle) followed by `Create database` (blue rectangle) to begin the configuration process.

<img src="./nb_images/step_2.png" alt="Step 2 Image">

3. Define your new database name and click on `Create database`.

<img src="./nb_images/step_3.png" alt="Step 3 Image">

4. Once the setup is finalized, locate and select `Load a sample dataset` at the bottom of the page.

<img src="./nb_images/step_4.png" alt="Step 4 Image">

5. From the available options, identify **BrowseComp-Plus** and select `Load dataset`.

<img src="./nb_images/step_5.png" alt="Step 5 Image">

6. Once the loading process is finished, the new collection should be visible under the **Collections** tab.

<img src="./nb_images/step_6.png" alt="Step 6 Image">

7. Next, navigate to the `Settings` tab and generate a new API key if one has not already been created. Select either the **Python** or **.env** view to retrieve your credentials. Note your "api key", "tenant ID" and the "database" name, as defined in **Step 3**.

<img src="./nb_images/step_7.png" alt="Step 7 Image">

8. Finally, configure your credentials by either populating the "api key" as `CHROMA_API_KEY`, "tenant ID" as `CHROMA_TENANT` and "database" name as `CHROMA_DATABASE` variables within your `.env` file, or by manually updating the placeholders in the `download_local_bcp_json()` function located in `bcp_downloader.py` file (replace the `your-...` strings with your credentials).

<img src="./nb_images/step_8.png" alt="Step 8 Image">
"""
    
    # Create a Markdown object from the instruction string
    markdown_object = Markdown(chroma_instructions)
    
    # Render the Markdown object in the output cell
    display(markdown_object)

import os
import html
import uuid

import torch
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer


def file_viewer(target_paths="./examples/", highlights=None):
    """
    Creates an interactive file viewer for displaying text files with line-based highlighting.
    
    The viewer can display a collection of specific files stacked vertically 
    or generate a dropdown menu to select and view files from a given directory.
    Highlights are assigned to files based on their index in the input lists.
    
    Args:
        target_paths: A directory path or a list of specific file paths to be displayed.
        highlights: A list where each entry corresponds to the highlight range(s) 
                    for the file at the same index in target_paths. 
                    Use (n, n) to highlight only a single line.
    """
    
    # Define theme-switching logic based on the current environment theme
    theme_logic = """
    <style>
        body[data-jp-theme-light="false"] .custom-highlight { background-color: #5c4575 !important; }
        body[data-jp-theme-light="true"] .custom-highlight { background-color: #add8e6 !important; }
        .custom-highlight { 
            display: block; 
            width: 100%; 
            margin: 0;
            padding: 0;
        }
    </style>
    """

    def _apply_highlights(raw_content, highlights_input):
        """
        Helper function to apply highlights based on line numbers.
        
        Splits content into lines and wraps targeted line ranges in a styled span.
        
        Args:
            raw_content: The raw string content of the file.
            highlights_input: A tuple (start, end) or a list of tuples for the file.
        """
        # Split the content into individual lines
        lines = raw_content.splitlines()
        
        # Return escaped text if no highlights are provided for the file
        if not highlights_input:
            return html.escape("\n".join(lines))

        # Normalize the input to a list of tuples
        if isinstance(highlights_input, tuple) and len(highlights_input) == 2:
            ranges = [highlights_input]
        elif isinstance(highlights_input, list):
            ranges = highlights_input
        else:
            return html.escape("\n".join(lines))
            
        # Create a set of all line indices to be highlighted
        highlighted_indices = set()
        for r in ranges:
            if isinstance(r, tuple) and len(r) == 2:
                # Convert 1-based line numbers to 0-based indices
                for i in range(r[0] - 1, r[1]):
                    highlighted_indices.add(i)
        
        # Build the HTML content line by line
        processed_lines = []
        for idx, line in enumerate(lines):
            escaped_line = html.escape(line)
            # Use a non-breaking space for empty lines to maintain height
            display_text = escaped_line if escaped_line else "&nbsp;"
            
            # Apply highlight class if the current index is in the target set
            if idx in highlighted_indices:
                processed_lines.append(f"<span class='custom-highlight'>{display_text}</span>")
            else:
                processed_lines.append(escaped_line)
                
        # Aggregate processed lines into the final HTML string
        final_output = ""
        for i, line_content in enumerate(processed_lines):
            final_output += line_content
            # Control line breaks to avoid extra spacing from block-level spans
            if i < len(processed_lines) - 1:
                if i not in highlighted_indices and (i + 1) not in highlighted_indices:
                    final_output += "\n"
                elif i not in highlighted_indices and (i + 1) in highlighted_indices:
                    final_output += "\n"
                
        return final_output

    # Handle the case where a list of specific file paths is provided
    if isinstance(target_paths, list):
        view_widgets = []
        
        # Iterate through the list to process each file and its corresponding highlights
        for idx, file_path in enumerate(target_paths):
            file_name = os.path.basename(file_path)
            
            # Determine the highlight range for the specific file index
            file_specific_highlights = None
            if isinstance(highlights, list) and idx < len(highlights):
                file_specific_highlights = highlights[idx]
            elif idx == 0 and isinstance(highlights, tuple):
                file_specific_highlights = highlights

            # Construct the header label for the file
            label = widgets.HTML(f"<div style='margin-bottom: 5px; color: var(--jp-ui-font-color0);'><b>{file_name}</b></div>")
            
            # Configure the widget layout for the file display area
            file_display = widgets.HTML(
                layout=widgets.Layout(
                    width='100%',
                    height='360px',
                    border='1px solid var(--jp-border-color2)',
                    margin='0 0 20px 0',
                    padding='0'
                )
            )
            
            try:
                # Read the file content and apply highlighting logic
                with open(file_path, 'r', encoding='utf-8') as f:
                    raw_content = f.read()
                
                processed_content = _apply_highlights(raw_content, file_specific_highlights)
                
                # Combine theme styles with the processed file content
                file_display.value = (
                    theme_logic +
                    f"<div style='"
                    f"  height: 100%;" 
                    f"  overflow-y: auto;"
                    f"  box-sizing: border-box;"
                    f"  padding: 10px;"
                    f"  background-color: var(--jp-layout-color1);"
                    f"  color: var(--jp-ui-font-color0);"           
                    f"'>"
                    f"  <pre style='"
                    f"    margin: 0;"
                    f"    font-family: var(--jp-code-font-family);"
                    f"    white-space: pre-wrap;"
                    f"    word-wrap: break-word;"
                    f"  '>{processed_content}</pre>"
                    f"</div>"
                )
            except Exception as e:
                # Display error message within the widget if file reading fails
                file_display.value = f"<div style='padding: 10px; color: var(--jp-error-color0);'>Error reading {file_name}: {str(e)}</div>"
            
            view_widgets.extend([label, file_display])
            
        # Render the collected widgets in a vertical layout
        display(widgets.VBox(view_widgets))
        return

    # Handle the case where a directory path string is provided
    elif isinstance(target_paths, str):
        directory_path = target_paths
        try:
            # Retrieve and sort supported text files from the directory
            files = sorted([f for f in os.listdir(directory_path) if f.endswith('.txt')])
        except FileNotFoundError:
            # Report missing directory error
            print(f"Error: The directory '{directory_path}' was not found.")
            return

        # Setup dropdown menu options for file selection
        dropdown_options = [('Select file to view', None)] + [(f, f) for f in files]
        file_dropdown = widgets.Dropdown(options=dropdown_options, description='Select File:', layout=widgets.Layout(width='50%'))
        
        # Set up the display area with a default message
        file_display = widgets.HTML(
            value=f"<div style='padding: 10px; font-style: italic; color: var(--jp-ui-font-color1);'>No file selected.</div>",
            layout=widgets.Layout(width='100%', height='360px', border='1px solid var(--jp-border-color2)', margin='10px 0 0 0')
        )

        def on_file_change(change):
            """ Handles updates when a new file is selected from the dropdown. """
            if change['type'] == 'change' and change['name'] == 'value':
                selected_file = change['new']
                if selected_file:
                    file_path = os.path.join(directory_path, selected_file)
                    try:
                        # Open and read the selected file
                        with open(file_path, 'r', encoding='utf-8') as f:
                            raw_content = f.read()
                        
                        # Apply highlighting range to the selected file content
                        global_highlight = highlights[0] if isinstance(highlights, list) and len(highlights) > 0 else highlights
                        processed_content = _apply_highlights(raw_content, global_highlight)
                        
                        # Update the display widget with the highlighted content
                        file_display.value = (
                            theme_logic + 
                            f"<div style='padding: 10px; background-color: var(--jp-layout-color1); color: var(--jp-ui-font-color0);'>"
                            f"<pre style='font-family: var(--jp-code-font-family); white-space: pre-wrap;'>{processed_content}</pre></div>"
                        )
                    except Exception as e:
                        # Display error notification for file access issues
                        file_display.value = f"<div style='padding: 10px; color: var(--jp-error-color0);'>Error: {str(e)}</div>"
                else:
                    # Reset display if no file is chosen
                    file_display.value = f"<div style='padding: 10px; font-style: italic; color: var(--jp-ui-font-color1);'>No file selected.</div>"

        # Initialize observer for dropdown interactions and render widgets
        file_dropdown.observe(on_file_change)
        display(widgets.VBox([file_dropdown, file_display]))
    
    else:
        # Report invalid input type error
        print("Error: Input must be a directory path (string) or a list of file paths.")



def load_qwen_model():
    """
    Checks for the Qwen2.5-Coder-1.5B-Instruct model locally, 
    downloads it if missing, and loads it into CPU memory.

    Returns:
        model (AutoModelForCausalLM): The language model loaded into memory.
        tokenizer (AutoTokenizer): The tokenizer associated with the loaded model.
    """
    # Specify the Hugging Face repository and the local directory for the model
    model_repo = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    local_model_dir = "./llm_model/Qwen2.5-Coder-1.5B-Instruct"

    # Check if the model configuration file is already downloaded to the local directory
    if not os.path.exists(os.path.join(local_model_dir, "config.json")):
        print(f"Model not found locally. Downloading '{model_repo}' to '{local_model_dir}'...")
        snapshot_download(repo_id=model_repo, local_dir=local_model_dir)
        print("\nDownload complete!")
    else:
        print(f"Model already exists at '{local_model_dir}'. Skipping download.\n")

    # Load the tokenizer from the specified local directory
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(local_model_dir)
    
    # Load the causal language model from the local directory into CPU memory
    print("Loading model into memory (CPU)...")
    model = AutoModelForCausalLM.from_pretrained(
        local_model_dir, 
        dtype=torch.float32 
    )

    print("\nModel loaded successfully!")
    
    # Return the loaded model and tokenizer objects
    return model, tokenizer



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
        # Configure table data properties for text alignment, wrapping, 
        # and borders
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
            height='750px',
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



def download_embedding_model(model_name="all-MiniLM-L6-v2", save_dir="./.embedding_model", silent=False):
    """
    Downloads a sentence transformer model and saves it locally.

    Args:
        model_name (str): The name of the sentence transformer model to download.
        save_dir (str): The directory path where the model will be saved locally.
        silent (bool): A flag to suppress standard output messages when set to True.
    """
    # Construct the full path to the local model directory
    local_model_dir = os.path.join(save_dir, model_name)

    # Check if the model directory does not exist locally
    if not os.path.exists(local_model_dir):
        if not silent:
            print(f"Model not found locally. Downloading '{model_name}' to {local_model_dir}...\n")

        # Initialize and download the model from huggingface/sentence-transformers
        model = SentenceTransformer(model_name)
        
        # Save the downloaded model to the specified local directory
        model.save(local_model_dir)

        if not silent:
            print("Download and local save complete!")
    else:
        if not silent:
            print(f"Model already exists at {local_model_dir}. Skipping download.\n")
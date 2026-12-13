import datetime
import html
import inspect
import json
import os
import random
import shutil
import uuid

import ipywidgets as widgets
import pandas as pd
from IPython.display import HTML, Markdown, display


def json_entry_viewer(file_path):
    """
    Reads a JSON file and displays its entries using an interactive slider.

    Args:
        file_path (str): The file system path to the JSON corpus.

    Returns:
        error_status (NoneType): Returns a null value if an error occurs during file reading or processing.
    """
    # Initialize an empty list to store parsed entries
    data = []
    
    # Attempt to load the JSON file
    try:
        # Open the file in read mode with UTF-8 encoding
        with open(file_path, 'r', encoding='utf-8') as f:
            # Parse the entire JSON file into the data variable
            data = json.load(f)
            
    except FileNotFoundError:
        # Display an error message if the file path is incorrect or missing
        print(f"Error: The file '{file_path}' was not found.")
        # Assign the early exit return value to a variable
        error_status = None
        # Return the error state
        return error_status
    except json.JSONDecodeError as e:
        # Display an error message if the file fails JSON decoding
        print(f"Error: The file '{file_path}' is not valid JSON. Details: {e}")
        # Assign the early exit return value to a variable
        error_status = None
        # Return the error state
        return error_status

    # Check if the data is a list and contains items
    if not isinstance(data, list) or len(data) == 0:
        # Display an error message for an invalid or empty dataset
        print("Error: The file must contain a non-empty list of entries.")
        # Assign the early exit return value to a variable
        error_status = None
        # Return the error state
        return error_status

    # Store the highest valid index for reuse by the navigation controls
    max_index = len(data) - 1

    # Generate a random starting index within the bounds of the dataset
    start_index = random.randint(0, max_index)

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

    # Initialize the HTML widget for content display
    entry_display = widgets.HTML(
        value="",
        layout=widgets.Layout(
            width='100%',
            height='250px',
            border='1px solid var(--jp-border-color2)',
            margin='10px 0 0 0',
            padding='0'
        )
    )

    # Define the function to update the HTML display based on the selected index
    def update_display(index):
        """
        Updates the HTML display widget with the content of the selected entry.

        Args:
            index (int): The current index value selected by the slider.
        """
        # Extract the relevant entry from the loaded data
        entry = data[index]

        # Format the entire entry as pretty JSON for display
        content_body = json.dumps(entry, indent=2)

        # Construct the HTML content using a grid layout for a left column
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
            f"  <div style='font-weight: bold;'>Entry Content</div>"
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

    # Define the event handler for slider value changes
    def on_slider_change(change):
        """
        Listens for changes to the slider and triggers an update of the display.

        Args:
            change (dict): A dictionary holding the state change information of the widget.
        """
        # Check if the value actually changed
        if change['type'] == 'change' and change['name'] == 'value':
            # Trigger the display update with the new slider index
            update_display(change['new'])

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

    # Attach the event handler to the slider
    entry_slider.observe(on_slider_change)

    # Attach click event handlers to the navigation buttons
    btn_prev.on_click(on_prev_clicked)
    btn_next.on_click(on_next_clicked)

    # Populate the initial view using the starting index
    update_display(entry_slider.value)

    # Combine the navigation controls and display widget into a vertical layout
    ui = widgets.VBox([nav_box, entry_display])
    
    # Render the combined UI in the notebook cell
    display(ui)



def txt_file_viewer(dir_path):
    """
    Displays text files held in versioned sub directories using two linked
    dropdowns, the second staying disabled until a version is selected.

    Args:
        dir_path (str): The file system path to the parent directory holding
                        the version sub directories.
    """
    # Define the placeholder entries shown before a selection is made
    VERSION_PROMPT = "Select version directory..."
    FILE_PROMPT = "Select file to view..."
    EMPTY_DIR = "Empty directory"

    # Check whether the parent directory is present on disk
    parent_exists = os.path.isdir(dir_path)

    # Collect the version sub directories, skipping hidden entries
    versions = sorted(
        name for name in os.listdir(dir_path)
        if not name.startswith('.')
        and os.path.isdir(os.path.join(dir_path, name))
    ) if parent_exists else []

    # Report a missing or empty parent directory through the dropdown itself
    if not parent_exists:
        version_options = [f"No such directory: {dir_path}"]
    elif not versions:
        version_options = ["No version directories found"]
    else:
        version_options = [VERSION_PROMPT] + versions

    # Initialize the dropdown listing the available version directories
    version_dropdown = widgets.Dropdown(
        options=version_options,
        description='Version:',
        disabled=not versions,
        layout=widgets.Layout(width='45%')
    )

    # Initialize the file dropdown, greyed out until a version is picked
    file_dropdown = widgets.Dropdown(
        options=[FILE_PROMPT],
        description='File:',
        disabled=True,
        layout=widgets.Layout(width='45%')
    )

    # Group the two dropdowns horizontally
    nav_box = widgets.HBox([version_dropdown, file_dropdown])

    # Initialize the HTML widget for content display
    content_display = widgets.HTML(
        value="",
        layout=widgets.Layout(
            width='100%',
            height='400px',
            border='1px solid var(--jp-border-color2)',
            margin='10px 0 0 0',
            padding='0'
        )
    )

    # Define the function to update the HTML display for the selected file
    def update_display(file_path):
        """
        Reads the selected file and writes its content into the display widget.

        Args:
            file_path (str): The file system path to the text file, or None
                             when no file is currently selected.
        """
        # Prompt for a selection while no file has been chosen
        if file_path is None:
            content_body = "Select a version directory and a file to view its content."
            header = "File Content:"
        else:
            # Attempt to load the selected text file
            try:
                # Open the file in read mode with UTF-8 encoding
                with open(file_path, 'r', encoding='utf-8') as f:
                    # Read the entire text file into the content variable
                    content_body = f.read()
            except Exception as e:
                # Show the failure in place rather than breaking the viewer
                content_body = f"Error: Failed to read '{file_path}'. Details: {e}"

            # Label the panel with the file being shown
            header = f"File Content: {file_path}"

        # Construct the HTML content for the text display
        html_content = (
            f"<div style='"
            f"  height: 100%;"
            f"  overflow-y: auto;"
            f"  box-sizing: border-box;"
            f"  padding: 10px;"
            f"  background-color: var(--jp-layout-color1);"
            f"  color: var(--jp-ui-font-color0);"
            f"  font-family: var(--jp-ui-font-family);"
            f"'>"
            f"  <div style='font-weight: bold; margin-bottom: 10px;'>"
            f"    {html.escape(header)}"
            f"  </div>"
            f"  <div>"
            f"      <pre style='"
            f"        margin: 0;"
            f"        font-family: var(--jp-code-font-family);"
            f"        white-space: pre-wrap;"
            f"        word-wrap: break-word;"
            f"      '>{html.escape(content_body)}</pre>"
            f"  </div>"
            f"</div>"
        )

        # Assign the constructed HTML to the display widget
        content_display.value = html_content

    # Define the event handler for version selection changes
    def on_version_change(change):
        """
        Repopulates the file dropdown whenever the version selection changes.

        Args:
            change (dict): A dictionary holding the state change information of the widget.
        """
        # Check if the value actually changed
        if change['type'] == 'change' and change['name'] == 'value':
            # Clear the panel while the file list is rebuilt
            update_display(None)

            # Keep the file dropdown greyed out until a real version is chosen
            if change['new'] not in versions:
                file_dropdown.options = [FILE_PROMPT]
                file_dropdown.disabled = True
                return

            # Collect the files held by the selected version directory
            version_dir = os.path.join(dir_path, change['new'])
            files = sorted(
                name for name in os.listdir(version_dir)
                if not name.startswith('.')
                and os.path.isfile(os.path.join(version_dir, name))
            )

            # Report an empty directory rather than offering an empty dropdown
            if not files:
                file_dropdown.options = [EMPTY_DIR]
                file_dropdown.disabled = True
            else:
                file_dropdown.options = [FILE_PROMPT] + files
                file_dropdown.disabled = False

    # Define the event handler for file selection changes
    def on_file_change(change):
        """
        Renders the newly selected file into the display widget.

        Args:
            change (dict): A dictionary holding the state change information of the widget.
        """
        # Check if the value actually changed
        if change['type'] == 'change' and change['name'] == 'value':
            # Render the file only once a real selection has been made
            if change['new'] in (FILE_PROMPT, EMPTY_DIR, None):
                update_display(None)
            else:
                update_display(
                    os.path.join(dir_path, version_dropdown.value, change['new'])
                )

    # Attach the event handlers to the dropdowns
    version_dropdown.observe(on_version_change)
    file_dropdown.observe(on_file_change)

    # Populate the initial view with the selection prompt
    update_display(None)

    # Combine the dropdowns and display widget into a vertical layout
    ui = widgets.VBox([nav_box, content_display])

    # Render the combined UI in the notebook cell
    display(ui)



def copy_data_sources(source_dir, copy_dir):
    """
    Builds a fresh working copy of the orders file and the policies tree, so
    that anything the agent changes leaves the original data untouched. Any
    previous copy is discarded first, making every call a clean start.

    Args:
        source_dir (str): The file system path to the original data sources.
        copy_dir (str): The file system path of the working copy to build.
    """
    # Discard any previous copy so the run always starts from the original data
    if os.path.isdir(copy_dir):
        # Remove the stale copy along with everything inside it
        shutil.rmtree(copy_dir)

    # Create the parent directory that will hold the working copy
    os.makedirs(copy_dir)

    # Copy the orders file the agent reads and writes
    shutil.copy2(
        os.path.join(source_dir, "customer_orders.json"),
        os.path.join(copy_dir, "customer_orders.json")
    )

    # Copy the policies tree whole, preserving its version sub directories
    shutil.copytree(
        os.path.join(source_dir, "policies"),
        os.path.join(copy_dir, "policies"),
        ignore=shutil.ignore_patterns(".*")
    )

    # Confirm the working copy the agent will read from and write to
    print(f"Working copy ready at: {copy_dir}")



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



def days_between(start_date, end_date):
    """
    Counts the whole days separating two dates, measuring from the start date
    to the end date. A negative count means the start date falls after the end
    date, and the smaller the count, the closer the two dates sit.

    Args:
        start_date (str): The date to measure from, in YYYY-MM-DD format.
        end_date (str): The date to measure to, in YYYY-MM-DD format.

    Returns:
        day_count (int): The number of days from the start date to the end date.
    """
    # Read both dates out of their YYYY-MM-DD strings
    start = datetime.date.fromisoformat(start_date)
    end = datetime.date.fromisoformat(end_date)

    # Subtract one date from the other to get the days between them
    day_count = (end - start).days

    return day_count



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
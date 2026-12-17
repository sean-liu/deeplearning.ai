import json
import pickle

import matplotlib.pyplot as plt
import tiktoken
from IPython.display import HTML, display, clear_output

import console_output


###################################################
############## TOKENS TRACKER CLASS ###############
###################################################

class TokensTracker:
    """
    A class designed to track token usage across predefined categories and to
    visualize the totals. Each counted call is flagged as either part of the agent's
    context window (the main loop's conversation) or an isolated hook
    call, and the visualization switches between an "All API Calls" view and a
    "Context Window" view.
    """

    # Define the core categories to be tracked
    CATEGORIES = (
        "system_messages",
        "tool_definition",
        "user_messages",
        "tool_input",
        "tool_output",
        "agent_response",
        "out_of_context",
    )

    # Define the category holding everything a call outside the context window carries
    OUT_OF_CONTEXT_CATEGORY = "out_of_context"

    def __init__(self):
        """
        Initializes the TokensTracker instance with a zero total per category and a
        per-model encoder cache.
        """
        # Cache resolved tiktoken encoders keyed by model name
        self._encoders = {}
        # Initialize the running token total for each category
        self.totals = {cat: 0 for cat in self.CATEGORIES}
        # Record the input size of every call the agent loop makes, one entry per turn
        self.context_sizes = []

    def _encoding_for(self, model):
        """
        Resolves and caches the tiktoken encoder belonging to a specific model.

        Args:
            model (str): The model identifier whose own encoder is required.

        Returns:
            encoding (object): The tiktoken encoding registered for the given model.
        """
        # Resolve and cache the encoder the first time a given model is seen
        if model not in self._encoders:
            # Prefer the model's own registered encoder
            try:
                self._encoders[model] = tiktoken.encoding_for_model(model)
            # Fall back to the o200k_base encoding for unrecognized model names
            except Exception:
                self._encoders[model] = tiktoken.get_encoding("o200k_base")
        # Return the cached encoder for this model
        return self._encoders[model]

    def _add_tokens(self, category, text, model):
        """
        Calculates the token length of the text using the model's own encoder and adds it
        to the specified category.

        Args:
            category (str): The specific tracking category to update.
            text (str): The input text to be encoded and counted.
            model (str): The model whose own encoder is used to count the text.
        """
        # Calculate the token count using the model's own encoder and add it to the category's total
        self.totals[category] += len(self._encoding_for(model).encode(text))

    def _category(self, shape, in_context):
        """
        Resolves the category a piece of content is counted under.

        Content inside the context window is counted under the category matching its
        shape. A call made outside the window is counted under the out of context
        category in full, whatever shape its content takes.

        Args:
            shape (str): The category matching the content's own shape.
            in_context (bool): Whether the call belongs to the agent's context window.

        Returns:
            category (str): The category the content is counted under.
        """
        # Keep the shape's own category for content carried inside the window
        if in_context:
            return shape

        # Gather everything an out of context call carries under the one category
        return self.OUT_OF_CONTEXT_CATEGORY

    def display_accumulated_input(self, history, tools=None):
        """
        Re-displays the conversation history that is re-sent to the model on the current call,
        the visual counterpart to the tokens counted by count_input_tokens.

        Args:
            history (list): A collection of message objects or dictionaries representing the conversation.
            tools (list): An optional collection of tool objects whose definitions are displayed after the history. Defaults to None.
        """
        # Map each resolved tool output back to its originating call_id
        outputs_by_call_id = {
            item["call_id"]: item["output"]
            for item in history
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        }

        # Accumulate resolved tool calls, each paired with its recorded output
        previous_calls = []

        # Walk the history and display each item as part of the re-sent input
        for item in history:
            # Handle dictionary-based history items
            if isinstance(item, dict):
                # Display system prompts re-sent on this call
                if item.get("role") == "system":
                    # Render the system message natively
                    console_output.out.print_system_message(item["content"])
                # Display user messages re-sent on this call
                elif item.get("role") == "user":
                    # Render the user message natively
                    console_output.out.print_user_message(item["content"])
                # Tool outputs are displayed below, each paired with its call
            # Handle object-based history items (model response items)
            else:
                # Collect a resolved tool call together with its output
                if item.type == "function_call":
                    previous_calls.append({
                        "name": item.name,
                        "arguments": item.arguments,
                        "output": outputs_by_call_id.get(item.call_id, ""),
                    })
                # Display any free form text the model produced
                elif item.type == "message":
                    for part in getattr(item, "content", []) or []:
                        text = getattr(part, "text", None)
                        if text:
                            console_output.out.print_agent_free_form_response(text)

        # Display all resolved tool calls as one compact, color-mixed block
        console_output.out.print_previous_tool_calls(previous_calls)

        # Display the tool definitions, also re-sent to the model each call
        if tools:
            for tool in tools:
                console_output.out.print_tool_definition(tool.name, json.dumps(tool.to_json_schema()))

    def count_input_tokens(self, history, model, tools=None, text_format=None, in_context=False):
        """
        Evaluates the input history, available tools and reply schema, adding their token
        counts to the totals using the calling model's own encoder.

        Used by the agent loop (with tools, inside the context window) and by the isolated
        hooks (without tools, outside the context window).

        Args:
            history (list): A collection of message objects or dictionaries representing the input.
            model (str): The model making this call, whose own encoder is used to count tokens.
            tools (list): An optional collection of tool objects available during the call. Defaults to None.
            text_format (type): An optional Pydantic model shaping the call's reply, whose schema is sent with the call. Defaults to None.
            in_context (bool): Whether this call belongs to the agent's context window. Defaults to False.
                               When True, the call's size is also appended to context_sizes.

        Returns:
            tokens (int): The number of tokens this input added to the totals.
        """
        # Read the running total before this input is counted
        total_before = sum(self.totals.values())
        # Iterate through each item in the provided history
        for item in history:
            # Check if the current item is formatted as a dictionary
            if isinstance(item, dict):
                # Check if the dictionary represents a system role
                if item.get("role") == "system":
                    # Add the content's token count to the system messages category
                    self._add_tokens(self._category("system_messages", in_context), item["content"], model)
                # Check if the dictionary represents a user role
                elif item.get("role") == "user":
                    # Add the content's token count to the user messages category
                    self._add_tokens(self._category("user_messages", in_context), item["content"], model)
                # Check if the dictionary represents a function call output
                elif item.get("type") == "function_call_output":
                    # Add the output's token count to the tool output category
                    self._add_tokens(self._category("tool_output", in_context), item["output"], model)
            # Handle the scenario where the item is an object instead of a dictionary
            else:
                # Check if the object type is a function call
                if item.type == "function_call":
                    # Add the arguments' token count to the tool input category
                    self._add_tokens(self._category("tool_input", in_context), item.arguments, model)
                # Check if the object type is a standard message
                elif item.type == "message":
                    # Iterate through the available parts of the message content
                    for part in getattr(item, "content", []) or []:
                        # Retrieve the text attribute from the message part
                        text = getattr(part, "text", None)
                        # Check if valid text was successfully extracted
                        if text:
                            # Add the text's token count to the agent response category
                            self._add_tokens(self._category("agent_response", in_context), text, model)
        # Check if any tools were provided
        if tools:
            # Iterate through each available tool
            for tool in tools:
                # Add the tool's JSON schema representation to the tool definition category
                self._add_tokens(self._category("tool_definition", in_context), json.dumps(tool.to_json_schema()), model)
        # Check if the reply is shaped by a schema
        if text_format:
            # Add the schema's JSON representation to the tool definition category
            self._add_tokens(self._category("tool_definition", in_context), json.dumps(text_format.model_json_schema()), model)
        # Measure the tokens this input added
        tokens = sum(self.totals.values()) - total_before
        # Keep the size of each call inside the context window, turn by turn
        if in_context:
            self.context_sizes.append(tokens)
        # Return the number of tokens this input added
        return tokens

    def count_output_tokens(self, response_output, model, in_context=False):
        """
        Iterates through the generated response output, adding the token counts for tools and
        text to the totals using the responding model's own encoder.

        Args:
            response_output (list): A collection of output items generated by the model.
            model (str): The model that produced the output, whose own encoder is used to count it.
            in_context (bool): Whether this call belongs to the agent's context window. Defaults to False.
        """
        # Iterate through each item in the response output
        for item in response_output:
            # Check if the item represents a function call
            if item.type == "function_call":
                # Add the function arguments to the tool input category
                self._add_tokens(self._category("tool_input", in_context), item.arguments, model)
            # Check if the item represents a standard message
            elif item.type == "message":
                # Iterate through the individual components of the message content
                for part in getattr(item, "content", []) or []:
                    # Extract the text string from the component
                    text = getattr(part, "text", None)
                    # Check if the extracted text contains data
                    if text:
                        # Log the text token length into the agent response category
                        self._add_tokens(self._category("agent_response", in_context), text, model)

    def _table_html(self, title, headers, values):
        """
        Builds a titled table with one row of values, each under its own header.

        Args:
            title (str): The heading shown above the table.
            headers (list): The column headers, in order.
            values (list): The value shown under each header.

        Returns:
            table_html (str): The HTML snippet for the titled table.
        """
        # Inject custom CSS for borders, centered headers and headers wrapped within their own cells
        style_html = """
        <style>
            .token-table { border-collapse: collapse; width: 100%; }
            .token-table th {
                text-align: center !important;
                border: 1px solid var(--jp-border-color2, #dee2e6) !important;
                white-space: normal !important;
                overflow-wrap: break-word !important;
            }
            .token-table td {
                border: 1px solid var(--jp-border-color2, #dee2e6) !important;
            }
        </style>
        """

        # Shared cell style for the headline figures
        cell_style = "text-align: center; font-weight: bold; font-size: 1.1em; padding: 10px;"

        # Build one header cell per column, letting a long name wrap after each underscore
        header_cells = "".join(f"<th>{header.replace('_', '_<wbr>')}</th>" for header in headers)
        # Build one value cell per column
        value_cells = "".join(f"<td style='{cell_style}'>{value}</td>" for value in values)

        # Wrap the heading, the styling and the two-row table in a responsive container
        table_html = f"""
        <div style='width: 100%; max-width: 100%; overflow-x: auto; margin-bottom: 30px;'>
            <h3>{title}</h3>
            {style_html}
            <table class="table token-table" style="width: 100%;">
                <thead>
                    <tr>{header_cells}</tr>
                </thead>
                <tbody>
                    <tr>{value_cells}</tr>
                </tbody>
            </table>
        </div>
        """

        # Return the assembled table HTML
        return table_html

    def _overhead_table_html(self):
        """
        Builds a table setting the run's total tokens across every API call beside the
        total of the calls inside the agent's context window, and the difference between
        them, the out-of-context overhead.

        Returns:
            overhead_html (str): The HTML snippet for the out-of-context overhead table.
        """
        # Total the tokens across every category
        all_total = sum(self.totals.values())
        # Read the tokens consumed outside the context window
        overhead = self.totals[self.OUT_OF_CONTEXT_CATEGORY]
        # Total the tokens consumed inside the context window
        ctx_total = all_total - overhead

        # Build the titled table from the three headline figures
        overhead_html = self._table_html(
            "Context Window Overhead",
            ['Total "All API Calls" Tokens', 'Total "Context Window" Tokens', "Out-of-Context Overhead"],
            [all_total, ctx_total, overhead],
        )

        # Return the assembled overhead table HTML
        return overhead_html

    def _render_view(self, view_label, categories):
        """
        Renders the heading, the bar chart and the category totals table for one view.

        Args:
            view_label (str): The human-readable name of the view (used in the titles).
            categories (list): The categories this view displays, in bar order.
        """
        # Render the main title heading, naming the active view
        display(HTML(f"<h1 style='text-align: center; margin-bottom: 20px;'>TOKEN COUNT PER CATEGORY — {view_label}</h1>"))

        # Map each category to its terminal color
        category_colors = {
            "system_messages": console_output.SYSTEM_MESSAGES,
            "tool_definition": console_output.TOOL_DEFINITION,
            "user_messages": console_output.USER_MESSAGES,
            "tool_input": console_output.TOOL_INPUT,
            "tool_output": console_output.TOOL_OUTPUT,
            "agent_response": console_output.AGENT_RESPONSE,
            "out_of_context": console_output.OUT_OF_CONTEXT,
        }
        # Read the color of each category in this view
        bar_colors = [category_colors[cat] for cat in categories]
        # Read the token total of each category in this view
        totals = [self.totals[cat] for cat in categories]

        # Initialize the figure and axis for plotting
        fig, ax = plt.subplots(figsize=(10, 6))
        # Draw the bar chart using the tracked totals and colors
        ax.bar(list(categories), totals, color=bar_colors)

        # Set the label for the Y axis
        ax.set_ylabel("Tokens")
        # Set the label for the X axis
        ax.set_xlabel("Category")
        # Apply the title to the plot with distinct styling, naming the active view
        ax.set_title(f"Token Consumption Breakdown — {view_label}", fontsize=14, fontweight='bold', pad=15)

        # Rotate the tick labels on the X axis
        plt.xticks(rotation=15)
        # Fit the labels within the figure
        plt.tight_layout()
        # Display the final plot to the user
        plt.show()
        # Close the figure
        plt.close(fig)

        # Render the total of each category in this view
        display(HTML(self._table_html("Total Tokens per Category", categories, totals)))

    def plot(self):
        """
        Renders the token usage analysis with a button to switch between two views: the full
        "All API Calls" view and the agent-only "Context Window" view. Each view shows a heading,
        a bar chart and a table of each category's total, followed by the overhead table, which
        is the same for both views.
        """
        # Check if no tokens have been counted
        if not any(self.totals.values()):
            # Print a warning message to the console
            print("No tokens recorded.")
            # Exit the function early without generating visuals
            return

        # Hold the categories carried inside the window, the out of context one aside
        context_categories = [
            cat for cat in self.CATEGORIES if cat != self.OUT_OF_CONTEXT_CATEGORY
        ]

        # Pair each view with the categories it displays
        views = {
            "All API Calls": list(self.CATEGORIES),
            "Context Window": context_categories,
        }

        # Attempt to build an interactive toggle between the two views
        try:
            # Import the widgets library used to render the switch button
            import ipywidgets as widgets

            # Create a dedicated output area that the toggle re-renders into
            out = widgets.Output()

            # Define the render callback that draws the selected view into the output area
            def _render(view):
                # Target the dedicated output area for this render
                with out:
                    # Clear the previous view before drawing the new one
                    clear_output(wait=True)
                    # Render the heading, chart and category totals for the chosen view
                    self._render_view(view, views[view])

            # Create a dedicated HTML label for the sized text
            toggle_label = widgets.HTML(
                value='<span style="font-size: 3em; line-height: 1; margin-right: 20px;">Display Type:</span>'
            )

            # Create the toggle button without the built-in description
            toggle = widgets.ToggleButtons(
                options=list(views.keys()),
            )

            # Group them side-by-side and vertically center them dynamically
            toggle_ui = widgets.HBox(
                [toggle_label, toggle],
                layout=widgets.Layout(align_items='center')
            )

            # Re-render whenever the selected view changes
            toggle.observe(lambda change: _render(change["new"]), names="value")

            # Display the grouped UI and its output area
            display(toggle_ui)
            display(out)

            # Render the initially selected view
            _render(toggle.value)

        # Fall back to a static rendering when the widgets library is unavailable
        except ImportError:
            # Render each view one after another with no interactive switch
            for view, categories in views.items():
                # Render the heading, chart and category totals for this view
                self._render_view(view, categories)

        # Render the out-of-context overhead table, the same for both views
        display(HTML(self._overhead_table_html()))

    def save(self, filename):
        """
        Writes the token totals per category into a pickle file.

        Args:
            filename (str): The path of the output .pkl file to write.
        """
        # Open the target file for binary writing
        with open(filename, "wb") as f:
            # Serialize the token totals into the open file
            pickle.dump(self.totals, f)

    def load(self, filename):
        """
        Restores the token totals previously written by save().

        Args:
            filename (str): The path of the .pkl file to read.
        """
        # Open the source file for binary reading
        with open(filename, "rb") as f:
            # Restore the token totals from the open file
            self.totals = pickle.load(f)

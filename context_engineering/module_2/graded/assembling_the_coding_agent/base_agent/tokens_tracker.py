import json

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, display

import console_output


class TokensTracker:
    """
    Tracks and visualizes token usage across predefined categories on every
    agent iteration.

    On each API call the agent re-sends its entire accumulated input, so the
    token counts grow from one iteration to the next. This class measures the
    tokens going into the model (the input) and the tokens coming back out of it
    (the output), records them per iteration, and renders the running totals as
    a table and a bar chart.
    """

    # Define the core categories to be tracked
    CATEGORIES = (
        "system_messages",
        "tool_definition",
        "user_messages",
        "tool_input",
        "tool_output",
        "agent_response",
    )

    def __init__(self, encoding):
        """
        Initializes the TokensTracker with a token encoding and empty per-iteration trackers.

        Args:
            encoding (object): The encoding object used to calculate token lengths.
        """
        # Assign the encoding method
        self.encoding = encoding
        # Initialize the list to store data for each iteration
        self.iterations = []
        # Initialize the list to store labels for each iteration
        self.iteration_labels = []

    def _start_iteration(self, label=None):
        """
        Starts a new iteration round by appending a zero-initialized tracking dictionary.

        Args:
            label (str): An optional label to identify the iteration.
        """
        # Append a new dictionary with zero counts for all predefined categories
        self.iterations.append({cat: 0 for cat in self.CATEGORIES})
        # Append the provided label to the iteration labels list
        self.iteration_labels.append(label)

    def _add_tokens(self, category, text):
        """
        Calculates the token length of the provided text and adds it to the specified category.

        Args:
            category (str): The specific tracking category to update.
            text (str): The input text to be encoded and counted.
        """
        # Calculate the token count of the text and add it to the current iteration's category count
        self.iterations[-1][category] += len(self.encoding.encode(text))

    def display_accumulated_input(self, history, tools=None):
        """
        Re-displays the accumulated input (previous tool calls, their outputs,
        the model's own free form text, and the tool definitions) that is re-sent
        to the model on this call. This is the visual counterpart to the per-call
        token counts recorded by count_input_tokens.

        The system and user messages are printed natively by the Agent loop on
        every iteration, so they are intentionally skipped here to avoid
        showing them twice.

        Args:
            history (list): A collection of message objects or dictionaries representing the conversation.
            tools (list): An optional collection of tool objects whose definitions are re-sent and therefore displayed on every call. Defaults to None.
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
                # System and user prompts are now handled natively by the Agent loop, skip them here
                continue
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

    def count_input_tokens(self, history, tools=None, label=None):
        """
        Measures the input re-sent to the model on this call, calculating and
        logging the token counts of the conversation history and the available
        tool schemas, broken down by category.

        Args:
            history (list): A collection of message objects or dictionaries representing the conversation.
            tools (list): An optional collection of tool objects available during the iteration. Defaults to None.
            label (str): An optional label for the iteration. Defaults to None.
        """
        # Begin a new iteration tracking block with the provided label
        self._start_iteration(label)
        # Iterate through each item in the provided history
        for item in history:
            # Check if the current item is formatted as a dictionary
            if isinstance(item, dict):
                # Check if the dictionary represents a system role
                if item.get("role") == "system":
                    # Add the content's token count to the system messages category
                    self._add_tokens("system_messages", item["content"])
                # Check if the dictionary represents a user role
                elif item.get("role") == "user":
                    # Add the content's token count to the user messages category
                    self._add_tokens("user_messages", item["content"])
                # Check if the dictionary represents a function call output
                elif item.get("type") == "function_call_output":
                    # Add the output's token count to the tool output category
                    self._add_tokens("tool_output", item["output"])
            # Handle the scenario where the item is an object instead of a dictionary
            else:
                # Check if the object type is a function call
                if item.type == "function_call":
                    # Add the arguments' token count to the tool input category
                    self._add_tokens("tool_input", item.arguments)
                # Check if the object type is a standard message
                elif item.type == "message":
                    # Iterate through the available parts of the message content
                    for part in getattr(item, "content", []) or []:
                        # Retrieve the text attribute from the message part
                        text = getattr(part, "text", None)
                        # Check if valid text was successfully extracted
                        if text:
                            # Add the text's token count to the agent response category
                            self._add_tokens("agent_response", text)
        # Check if any tools were provided
        if tools:
            # Iterate through each available tool
            for tool in tools:
                # Add the tool's JSON schema representation to the tool definition category
                self._add_tokens("tool_definition", json.dumps(tool.to_json_schema()))

    def count_output_tokens(self, response_output):
        """
        Measures the output the model generated on this call, logging the token
        counts of any tool calls it requested and any free-form text it produced.

        Args:
            response_output (list): A collection of output items generated by the model.
        """
        # Iterate through each item in the response output
        for item in response_output:
            # Check if the item represents a function call
            if item.type == "function_call":
                # Add the function arguments to the tool input category
                self._add_tokens("tool_input", item.arguments)
            # Check if the item represents a standard message
            elif item.type == "message":
                # Iterate through the individual components of the message content
                for part in getattr(item, "content", []) or []:
                    # Extract the text string from the component
                    text = getattr(part, "text", None)
                    # Check if the extracted text contains data
                    if text:
                        # Log the text token length into the agent response category
                        self._add_tokens("agent_response", text)

    def plot(self):
        """
        Renders a detailed HTML table and a bar visualization representing token consumption across iterations.
        """
        # Determine the total number of iterations recorded
        n_iters = len(self.iterations)
        # Check if there are zero iterations to plot
        if n_iters == 0:
            # Print a warning message to the console
            print("No iterations recorded.")
            # Exit the function early without generating visuals
            return

        # Extract raw per-call counts into a numerical matrix format
        numeric_rows = [
            [self.iterations[i].get(cat, 0) for cat in self.CATEGORIES]
            for i in range(n_iters)
        ]

        # Initialize a list to hold strings formatted for tabular display
        display_rows = []
        # Loop through each recorded iteration by index
        for i in range(n_iters):
            # Initialize a new list for the current row
            row = []
            # Loop through each category to calculate individual metrics
            for j in range(len(self.CATEGORIES)):
                # Retrieve the current token count
                current = numeric_rows[i][j]
                # Check if this is the very first iteration
                if i == 0:
                    # Append the base count as a simple string
                    row.append(str(current))
                # Handle all subsequent iterations
                else:
                    # Retrieve the previous iteration's token count
                    previous = numeric_rows[i - 1][j]
                    # Calculate the difference between current and previous counts
                    delta = current - previous
                    # Check if tokens were added or remained the same
                    if delta >= 0:
                        # Format the addition string and append it to the row
                        row.append(f"{previous} + {delta} = {current}")
                    # Handle the case where tokens were reduced
                    else:
                        # Format the subtraction string and append it to the row
                        row.append(f"{previous} - {abs(delta)} = {current}")
            # Append the completed formatted row to the main display structure
            display_rows.append(row)

        # Calculate the cumulative totals for each category column
        totals = [sum(row[j] for row in numeric_rows) for j in range(len(self.CATEGORIES))]
        # Append the calculated totals as strings to the bottom of the display table
        display_rows.append([str(t) for t in totals])

        # Generate specific row labels including the predefined iteration label or a default naming convention
        row_labels = [self.iteration_labels[i] or f"Iteration {i + 1}" for i in range(n_iters)]
        # Add the final label for the total row
        row_labels.append("Category Total")

        # Create a pandas DataFrame to structure the tabular data
        df = pd.DataFrame(display_rows, columns=self.CATEGORIES, index=row_labels)
        # Compute the absolute overall total across all categories
        overall_total = sum(totals)

        # Define HTML for the main title heading
        main_title_html = "<h1 style='text-align: center; margin-bottom: 20px;'>CONTEXT WINDOW TOKEN COUNT PER CATEGORY</h1>"
        # Define HTML for the table specific subtitle
        table_title_html = "<h3>Detailed Token Usage per Iteration</h3>"

        # Inject custom CSS to guarantee borders and header centering across different environments
        style_html = """
        <style>
            .token-table { border-collapse: collapse; width: 100%; }
            .token-table th {
                text-align: center !important;
                border: 1px solid var(--jp-border-color2, #dee2e6) !important;
            }
            .token-table td {
                border: 1px solid var(--jp-border-color2, #dee2e6) !important;
            }
        </style>
        """

        # Convert the DataFrame to an HTML table with specified classes and alignment
        df_html = df.to_html(classes="table table-striped table-hover token-table", justify="center")

        # Calculate the required column span based on categories and index
        total_cols = len(self.CATEGORIES) + 1

        # Define the HTML template for the final total row
        total_row_html = f"""
        <tr>
            <td colspan='{total_cols}' style='text-align: center; font-weight: bold; font-size: 1.1em; padding: 10px; border: 1px solid var(--jp-border-color2, #dee2e6) !important;'>
                Overall Total Tokens: {overall_total}
            </td>
        </tr>
        """
        # Inject the custom total row before the closing body tag
        df_html = df_html.replace('</tbody>', f'{total_row_html}</tbody>')

        # Encapsulate the styling and table in a responsive div container
        responsive_wrapper = f"""
        <div style='width: 100%; max-width: 100%; overflow-x: auto; max-height: 60vh; overflow-y: auto; margin-bottom: 30px;'>
            {style_html}
            {df_html}
        </div>
        """

        # Render the titles and the fully constructed table via display
        display(HTML(main_title_html + table_title_html + responsive_wrapper))

        # Assign colors imported from the console output so the bars match the
        # category colors used throughout the agent's terminal output
        bar_colors = [
            console_output.SYSTEM_MESSAGES,
            console_output.TOOL_DEFINITION,
            console_output.USER_MESSAGES,
            console_output.TOOL_INPUT,
            console_output.TOOL_OUTPUT,
            console_output.AGENT_RESPONSE,
        ]

        # Initialize the figure and axis for plotting
        fig, ax = plt.subplots(figsize=(10, 6))
        # Draw the bar chart using the tracked totals and colors
        ax.bar(list(self.CATEGORIES), totals, color=bar_colors)

        # Set the label for the Y axis
        ax.set_ylabel("Tokens")
        # Set the label for the X axis
        ax.set_xlabel("Category")
        # Apply the title to the plot with distinct styling
        ax.set_title("Overall Token Consumption Breakdown", fontsize=14, fontweight='bold', pad=15)

        # Rotate the tick labels on the X axis to prevent overlap
        plt.xticks(rotation=15)
        # Automatically adjust padding so labels do not get cut off
        plt.tight_layout()
        # Display the final plot to the user
        plt.show()

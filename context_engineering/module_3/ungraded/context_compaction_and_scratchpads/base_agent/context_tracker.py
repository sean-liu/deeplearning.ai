import html
import json
import pickle

import ipywidgets as widgets
from IPython.display import display

import console_output


###################################################
################## PANEL STYLES ###################
###################################################

# Style the panel the context is rendered on. Colours follow JupyterLab's theme
# variables where set, with fallbacks where not, and every rule is scoped under
# the panel. A block carries its category colour in --ct-cat
PANEL_CSS = """
.ct-panel {
    --ct-fg:     var(--jp-content-font-color0, #1f2328);
    --ct-fg-dim: var(--jp-content-font-color2, #656d76);
    --ct-bg:     var(--jp-layout-color0, #ffffff);
    --ct-bg-alt: var(--jp-layout-color1, #f6f8fa);
    --ct-border: var(--jp-border-color2, #d0d7de);
    --ct-accent: var(--jp-brand-color1, #2563eb);
    --ct-repeat: rgba(255, 184, 0, 0.16);
    --ct-sans:   var(--jp-ui-font-family, system-ui, -apple-system, Segoe UI, sans-serif);
    --ct-mono:   var(--jp-code-font-family, ui-monospace, SFMono-Regular, Menlo, monospace);

    box-sizing: border-box;
    width: 100%;
    max-width: 100%;
    /* Scroll the context inside the panel */
    max-height: min(70vh, 900px);
    overflow-y: auto;
    overflow-x: hidden;
    font-family: var(--ct-sans);
    /* Scale the text with the notebook's width */
    font-size: clamp(12px, 0.9vw + 8px, 14px);
    line-height: 1.5;
    color: var(--ct-fg);
    background: var(--ct-bg);
    border: 1px solid var(--ct-border);
    border-radius: 8px;
}
/* Only used where JupyterLab variables are absent, such as plain HTML exports */
@media (prefers-color-scheme: dark) {
    .ct-panel {
        --ct-fg:     var(--jp-content-font-color0, #e6edf3);
        --ct-fg-dim: var(--jp-content-font-color2, #8b949e);
        --ct-bg:     var(--jp-layout-color0, #0d1117);
        --ct-bg-alt: var(--jp-layout-color1, #161b22);
        --ct-border: var(--jp-border-color2, #30363d);
        --ct-accent: var(--jp-brand-color1, #58a6ff);
        --ct-repeat: rgba(255, 184, 0, 0.13);
    }
}
.ct-panel * { box-sizing: border-box; }

/* Pin the heading to the top of the panel as the context scrolls under it */
.ct-head {
    padding: 12px 14px 10px;
    background: var(--ct-bg-alt);
    border-bottom: 1px solid var(--ct-border);
    position: sticky;
    top: 0;
    z-index: 1;
}
.ct-title {
    font-weight: 700;
    font-size: clamp(1.15em, 2.2vw, 1.5em);
    letter-spacing: 0.02em;
    text-align: center;
    margin-bottom: 8px;
}
/* Wrap the totals and the selected view onto their own lines if narrow */
.ct-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px 12px;
}
.ct-summary { color: var(--ct-fg-dim); font-size: 0.88em; }
.ct-showing {
    /* Keep right-aligned after wrapping */
    margin-left: auto;
    font-size: 0.78em;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--ct-accent);
    color: var(--ct-accent);
    white-space: nowrap;
}

/* Draw a block shown in full, banded in its category colour */
.ct-block {
    border-left: 3px solid var(--ct-cat);
    border-radius: 0 6px 6px 0;
    background: var(--ct-bg-alt);
    padding: 10px 14px;
    margin: 10px 12px;
}
.ct-bhead {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px 10px;
    margin-bottom: 8px;
}
.ct-kind {
    font-weight: 600;
    font-size: 0.82em;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--ct-cat);
}
.ct-name {
    font-family: var(--ct-mono);
    font-size: 0.76em;
    color: var(--ct-cat);
    border: 1px solid currentColor;
    border-radius: 999px;
    padding: 1px 7px;
    white-space: nowrap;
}
.ct-size {
    margin-left: auto;
    font-size: 0.78em;
    color: var(--ct-fg-dim);
    white-space: nowrap;
}
.ct-content, .ct-fields {
    margin: 0;
    padding: 8px 10px;
    background: var(--ct-bg);
    border: 1px solid var(--ct-border);
    border-radius: 6px;
    font-family: var(--ct-mono);
    font-size: 0.92em;
    color: var(--ct-fg);
    /* Wrap long unbroken runs within the panel */
    overflow-wrap: anywhere;
}
.ct-content { white-space: pre-wrap; }

/* Set the fields of one mapping in a column of names beside a column of values */
.ct-map {
    display: grid;
    grid-template-columns: minmax(0, max-content) minmax(0, 1fr);
    gap: 4px 12px;
    align-items: start;
}
.ct-key { color: var(--ct-fg-dim); }
.ct-val {
    min-width: 0;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}
/* Run a name and the fields beneath it across both columns */
.ct-span, .ct-nest { grid-column: 1 / -1; }
/* Step a field holding further fields in from the name above it */
.ct-nest {
    padding-left: 12px;
    margin: 2px 0 6px 4px;
    border-left: 1px solid var(--ct-border);
}
/* Set each entry of a list apart from the ones around it */
.ct-item {
    padding-left: 12px;
    margin: 8px 0;
    border-left: 2px solid var(--ct-border);
}
.ct-item:first-child { margin-top: 2px; }
.ct-item:last-child { margin-bottom: 2px; }
/* Wash a document a search returned more than once */
.ct-repeat {
    background: var(--ct-repeat);
    border-radius: 0 4px 4px 0;
}

/* Tally how often each document reached the context window */
.ct-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.95em;
}
.ct-table th, .ct-table td {
    text-align: left;
    padding: 8px 14px;
    border-top: 1px solid var(--ct-border);
    vertical-align: top;
    overflow-wrap: anywhere;
}
.ct-table th {
    width: 200px;
    font-size: 0.82em;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--ct-fg-dim);
    font-weight: 600;
}
.ct-total { font-size: 1.15em; font-weight: 700; }
.ct-lookup { font-family: var(--ct-mono); font-size: 0.92em; }
.ct-times { color: var(--ct-fg-dim); }
.ct-none { color: var(--ct-fg-dim); font-style: italic; }

/* Name the row of buttons choosing which category is read in full */
.ct-section {
    font-weight: 700;
    font-size: 0.82em;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--jp-content-font-color2, #656d76);
    font-family: var(--jp-ui-font-family, system-ui, sans-serif);
    margin: 16px 0 6px;
}

/* Draw a block held out of the view, marking where it sits in the context */
.ct-mark {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    margin: 4px 12px;
    border-left: 3px solid var(--ct-cat);
    border-radius: 0 6px 6px 0;
    background: var(--ct-bg-alt);
    color: var(--ct-fg-dim);
    font-size: 0.8em;
    opacity: 0.7;
}
.ct-dot {
    flex: none;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ct-cat);
}
.ct-mark-kind {
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.ct-mark-name { font-family: var(--ct-mono); }
"""

###################################################
############## CONTEXT TRACKER CLASS ##############
###################################################

class ContextTracker:
    """
    A class designed to capture the content of the agent's context window, the
    counterpart to the token counts recorded by TokensTracker.

    Each piece of the context is stored as a block tagged with the kind of context it
    holds and the category it displays under, kept in the order the model received it.
    """

    # Define the core categories the context is displayed under
    CATEGORIES = (
        "system_messages",
        "tool_definition",
        "user_messages",
        "tool_input",
        "tool_output",
        "agent_response",
    )

    # Map each kind of captured context onto the category it displays under
    KIND_CATEGORIES = {
        "system_message": "system_messages",
        "user_message": "user_messages",
        "tool_input": "tool_input",
        "tool_output": "tool_output",
        "tool_schema": "tool_definition",
        "agent_notes": "agent_response",
        "answer": "agent_response",
    }

    # Map each kind of captured context onto the label it is displayed under
    KIND_LABELS = {
        "system_message": "System Message",
        "user_message": "User Message",
        "tool_input": "Tool Input",
        "tool_output": "Tool Output",
        "tool_schema": "Tool Definition",
        "agent_notes": "Agent Notes",
        "answer": "Answer",
    }

    # Map each category onto the colour it is displayed in
    CATEGORY_COLORS = {
        "system_messages": console_output.SYSTEM_MESSAGES,
        "tool_definition": console_output.TOOL_DEFINITION,
        "user_messages": console_output.USER_MESSAGES,
        "tool_input": console_output.TOOL_INPUT,
        "tool_output": console_output.TOOL_OUTPUT,
        "agent_response": console_output.AGENT_RESPONSE,
    }

    # Pair each button label with the category it displays, the first showing everything
    BUTTON_CATEGORIES = (
        ("Full Context", None),
        ("System Messages", "system_messages"),
        ("Tool Definitions", "tool_definition"),
        ("User Messages", "user_messages"),
        ("Tool Input", "tool_input"),
        ("Tool Output", "tool_output"),
        ("Agent Response", "agent_response"),
    )

    def __init__(self):
        """
        Initializes the ContextTracker instance with an empty, ordered record of blocks.
        """
        # Initialize the list holding one block per piece of captured context
        self.blocks = []
        # Record the category schema on the instance
        self.categories = list(self.CATEGORIES)

    def _add_block(self, kind, content, name=None):
        """
        Appends a single piece of the context to the ordered record.

        Args:
            kind (str): The kind of context this block holds.
            content (str): The full text of this piece of the context.
            name (str): The tool this block belongs to, for tool related blocks.
                        Defaults to None.
        """
        # Store the block alongside the category its kind displays under
        self.blocks.append(
            {
                "category": self.KIND_CATEGORIES[kind],
                "kind": kind,
                "name": name,
                "content": content,
            }
        )

    def capture_context_window(self, context, tools=None):
        """
        Captures the agent's whole context window as an ordered record of blocks,
        once the agent has an answer.

        Args:
            context (list): The conversation the agent holds, as message objects and
                            dictionaries.
            tools (list): An optional collection of tool objects whose schemas are
                          captured with the context. Defaults to None.
        """
        # Start from an empty record
        self.blocks = []

        # Resolve which tool produced each output from its call_id
        tool_names_by_call_id = {
            item.call_id: item.name
            for item in context
            if not isinstance(item, dict) and item.type == "function_call"
        }

        # Store the tool schemas first
        if tools:
            for tool in tools:
                self._add_block(
                    "tool_schema", json.dumps(tool.to_json_schema()), name=tool.name
                )

        # Walk the context and store each item under the kind of context it holds
        for item in context:
            # Handle dictionary-based context items
            if isinstance(item, dict):
                # Store the system prompt guiding the agent
                if item.get("role") == "system":
                    self._add_block("system_message", item["content"])
                # Store the user query and any prompt injected later in the run
                elif item.get("role") == "user":
                    self._add_block("user_message", item["content"])
                # Store the result a tool handed back, under the tool that produced it
                elif item.get("type") == "function_call_output":
                    self._add_block(
                        "tool_output",
                        item["output"],
                        name=tool_names_by_call_id.get(item["call_id"]),
                    )
            # Handle object-based context items (model response items)
            else:
                # Store the arguments the model called a tool with
                if item.type == "function_call":
                    self._add_block("tool_input", item.arguments, name=item.name)
                # Store any free-form text the model wrote alongside its tool calls
                elif item.type == "message":
                    for part in getattr(item, "content", []) or []:
                        text = getattr(part, "text", None)
                        if text:
                            self._add_block("agent_notes", text)

        # Mark the closing model message as the answer when the run ends on a reply
        if self.blocks and self.blocks[-1]["kind"] == "agent_notes":
            self.blocks[-1]["kind"] = "answer"
            self.blocks[-1]["category"] = self.KIND_CATEGORIES["answer"]

    def save(self, filename):
        """
        Writes the captured blocks and their category schema into a pickle file.

        Args:
            filename (str): The path of the output .pkl file to write.
        """
        # Gather the captured context into a plain dictionary of strings and lists
        state = {
            "format_version": 1,
            "categories": list(self.categories),
            "blocks": self.blocks,
        }

        # Open the target file for binary writing
        with open(filename, "wb") as f:
            # Serialize the assembled state dictionary into the open file
            pickle.dump(state, f)

    def load(self, filename):
        """
        Restores a context window previously written by save().

        Args:
            filename (str): The path of the .pkl file to read.
        """
        # Open the source file for binary reading
        with open(filename, "rb") as f:
            # Deserialize the previously stored state dictionary
            state = pickle.load(f)

        # Restore the category schema
        self.categories = state.get("categories", list(self.CATEGORIES))
        # Restore the ordered record of captured context
        self.blocks = state["blocks"]

    def _json_html(self, value, repeated=()):
        """
        Builds the HTML for a parsed JSON value, setting each field beside its name.

        Args:
            value (Any): The parsed JSON value to lay out.
            repeated (set): The text of every document returned more than once,
                            washed wherever it appears. Defaults to ().

        Returns:
            value_html (str): The HTML snippet for the value.
        """
        # Set out a mapping as a column of names beside a column of values
        if isinstance(value, dict):
            cells = []
            for key, item in value.items():
                name = html.escape(str(key))
                # Run a field holding further fields underneath its name
                if isinstance(item, (dict, list)):
                    cells.append(
                        f"<div class='ct-key ct-span'>{name}</div>"
                        f"<div class='ct-nest'>{self._json_html(item, repeated)}</div>"
                    )
                # Set a plain field beside its name, washing text the window holds twice
                else:
                    mark = " ct-repeat" if item in repeated else ""
                    cells.append(
                        f"<div class='ct-key'>{name}</div>"
                        f"<div class='ct-val{mark}'>{self._json_html(item, repeated)}</div>"
                    )
            return f"<div class='ct-map'>{''.join(cells)}</div>"

        # Set out each entry of a list on its own
        if isinstance(value, list):
            cells = []
            for item in value:
                cells.append(
                    f"<div class='ct-item'>{self._json_html(item, repeated)}</div>"
                )
            return "".join(cells)

        # Write a string out as the text it holds
        if isinstance(value, str):
            return html.escape(value)

        # Write every other value the way JSON writes it
        return html.escape(json.dumps(value))

    def _content_html(self, block, repeated=()):
        """
        Builds the HTML for a block's content, setting the tool blocks out as named
        fields and leaving every other block as the text it holds.

        Args:
            block (dict): The block whose content is being drawn.
            repeated (set): The text of every document returned more than once,
                            washed wherever it appears. Defaults to ().

        Returns:
            content_html (str): The HTML snippet for the block's content.
        """
        # Set the tool blocks out as fields
        if block["kind"] in ("tool_input", "tool_output"):
            # Leave the text as it stands should it not parse
            try:
                value = json.loads(block["content"])
                return f"<div class='ct-fields'>{self._json_html(value, repeated)}</div>"
            except ValueError:
                pass

        # Write every other block out as the text it holds
        return f"<pre class='ct-content'>{html.escape(block['content'])}</pre>"

    def _repeated_content(self):
        """
        Finds the text a search returned more than once in the captured window.

        Returns:
            repeated (set): The text returned by more than one search.
        """
        # Tally how many searches returned each piece of text
        counts = {}
        for block in self.blocks:
            # Read only the results a search sent back
            if block["kind"] != "tool_output":
                continue

            # Leave a result that does not parse out of the tally
            try:
                results = json.loads(block["content"]).get("results", [])
            except ValueError:
                continue

            # Count the text each returned document carried
            for result in results:
                if isinstance(result, dict) and isinstance(result.get("content"), str):
                    counts[result["content"]] = counts.get(result["content"], 0) + 1

        # Keep the text more than one search returned
        return {content for content, count in counts.items() if count > 1}

    def _footprint_html(self):
        """
        Builds the HTML for the retrieval footprint, tallying how often each document
        appears in the captured window.

        Returns:
            footprint_html (str): The HTML snippet for the footprint table.
        """
        # Tally how many times each document reached the context window
        counts = {}
        for block in self.blocks:
            # Read only the results a search sent back
            if block["kind"] != "tool_output":
                continue

            # Leave a result that does not parse out of the tally
            try:
                results = json.loads(block["content"]).get("results", [])
            except ValueError:
                continue

            # Count each document this search returned
            for result in results:
                if isinstance(result, dict) and "doc_id" in result:
                    counts[result["doc_id"]] = counts.get(result["doc_id"], 0) + 1

        # Order the documents by how often they reached the context window
        ordered = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))

        # Write one line per document, or a marker when the window holds none
        lines = "".join(
            f"<div class='ct-lookup'>{html.escape(doc_id)} "
            f"<span class='ct-times'>(x{count} returns)</span></div>"
            for doc_id, count in ordered
        ) or "<span class='ct-none'>no documents in the context window</span>"

        # Lay the total above the document by document breakdown
        return (
            f"<style>{PANEL_CSS}</style>"
            f"<div class='ct-panel'>"
            f"<div class='ct-head'><div class='ct-title'>Retrieval Footprint</div></div>"
            f"<table class='ct-table'>"
            f"<tr><th>Documents in the Context Window</th>"
            f"<td class='ct-total'>{sum(counts.values())}</td></tr>"
            f"<tr><th>Breakdown</th><td>{lines}</td></tr>"
            f"</table>"
            f"</div>"
        )

    def _display_order(self):
        """
        Orders the blocks for reading.

        The tool schemas sit after the messages opening the context. A turn that called
        several tools at once is laid out as each call beside the result it produced.

        Returns:
            ordered (list): The blocks in the order they are displayed.
        """
        # Sit the tool schemas after the run of messages opening the context
        schemas = [b for b in self.blocks if b["kind"] == "tool_schema"]
        rest = [b for b in self.blocks if b["kind"] != "tool_schema"]
        opening = next(
            (i for i, b in enumerate(rest)
             if b["kind"] not in ("system_message", "user_message")),
            len(rest),
        )
        blocks = rest[:opening] + schemas + rest[opening:]

        # Open the list holding the blocks in the order they are read
        ordered = []

        # Walk the blocks, pairing the calls of a turn with the results they produced
        position = 0
        while position < len(blocks):
            # Read the run of calls the model made in this turn
            calls = []
            while position < len(blocks) and blocks[position]["kind"] == "tool_input":
                calls.append(blocks[position])
                position += 1

            # Read the results those calls returned, held in the order the calls were made
            results = []
            while position < len(blocks) and blocks[position]["kind"] == "tool_output":
                results.append(blocks[position])
                position += 1

            # Keep any other block where it sits
            if not calls and not results:
                ordered.append(blocks[position])
                position += 1
                continue

            # Set each call beside the result it produced
            for index in range(max(len(calls), len(results))):
                if index < len(calls):
                    ordered.append(calls[index])
                if index < len(results):
                    ordered.append(results[index])

        # Return the blocks in the order they are displayed
        return ordered

    def _blocks_html(self, category):
        """
        Builds the HTML for the whole context, showing the chosen category in full and
        marking where every other block sits.

        Args:
            category (str): The category to show in full, or None to show them all.

        Returns:
            context_html (str): The HTML snippet for the whole context.
        """
        # Open the list holding one HTML snippet per block
        pieces = []

        # Count the blocks the chosen view opens up
        shown = 0

        # Read the documents more than one search returned, washed wherever they appear
        repeated = self._repeated_content()

        # Build a snippet for every block, in the order the context is read
        for block in self._display_order():
            # Read the colour and label this block is displayed under
            color = self.CATEGORY_COLORS[block["category"]]
            label = self.KIND_LABELS[block["kind"]]

            # Name the tool on the blocks that belong to one
            name = block["name"]

            # Show the block in full when its category is the one being viewed
            if category is None or block["category"] == category:
                shown += 1

                # Badge the tool this block belongs to
                tool = f"<span class='ct-name'>{html.escape(name)}</span>" if name else ""

                pieces.append(
                    f"<div class='ct-block' style='--ct-cat: {color}'>"
                    f"<div class='ct-bhead'>"
                    f"<span class='ct-kind'>{html.escape(label)}</span>"
                    f"{tool}"
                    f"<span class='ct-size'>{len(block['content']):,} chars</span>"
                    f"</div>"
                    f"{self._content_html(block, repeated)}"
                    f"</div>"
                )
            # Mark where the block sits when another category is being viewed
            else:
                # Name the tool alongside the marker
                tool = f"<span class='ct-mark-name'>{html.escape(name)}</span>" if name else ""

                pieces.append(
                    f"<div class='ct-mark' style='--ct-cat: {color}'>"
                    f"<span class='ct-dot'></span>"
                    f"<span class='ct-mark-kind'>{html.escape(label)}</span>"
                    f"{tool}"
                    f"</div>"
                )

        # Read the name of the view being shown
        view_name = next(
            name for name, cat in self.BUTTON_CATEGORIES if cat == category
        )

        # Build the heading, which stays pinned as the context scrolls under it
        head = (
            f"<div class='ct-head'>"
            f"<div class='ct-title'>Agent Context Window</div>"
            f"<div class='ct-meta'>"
            f"<span class='ct-summary'>"
            f"{len(self.blocks)} block{'' if len(self.blocks) == 1 else 's'}"
            f"</span>"
            f"<span class='ct-showing'>"
            f"{html.escape(view_name)} &middot; {shown} of {len(self.blocks)}"
            f"</span>"
            f"</div>"
            f"</div>"
        )

        # Assemble the panel, carrying the stylesheet the blocks are drawn on
        context_html = (
            f"<style>{PANEL_CSS}</style>"
            f"<div class='ct-panel'>{head}{''.join(pieces)}</div>"
        )

        # Return the assembled context HTML
        return context_html

    def view(self):
        """
        Renders the captured context in a scrollable window, with a button per category.

        The chosen category is shown in full while every other block is marked in place.
        """
        # Check if there is no captured context to show
        if not self.blocks:
            # Print a warning message to the console
            print("No context captured.")
            # Exit the function early without generating visuals
            return

        # Initialize the panel the selected view renders into
        context_display = widgets.HTML(
            value="",
            layout=widgets.Layout(width='100%', margin='10px 0 0 0')
        )

        # Open the list holding one button per view
        buttons = []

        # Define a helper function to visually update the active button state
        def set_active_button(clicked_btn):
            # Reset all buttons to their default, inactive state
            for button in buttons:
                button.button_style = ''
                button.icon = ''

            # Apply active styling and an icon to the clicked button
            clicked_btn.button_style = 'primary'
            clicked_btn.icon = 'check'

        # Define the event handler for a view button click
        def on_view_clicked(clicked_btn, category):
            set_active_button(clicked_btn)
            context_display.value = self._blocks_html(category)

        # Create one button per view, with the full context active by default
        for label, category in self.BUTTON_CATEGORIES:
            button = widgets.Button(
                description=label,
                button_style='primary' if category is None else '',
                icon='check' if category is None else '',
                tooltip=f"View {label.lower()}",
                layout=widgets.Layout(width='170px')
            )

            # Attach the click event handler, binding the view this button selects
            button.on_click(
                lambda clicked_btn, category=category: on_view_clicked(clicked_btn, category)
            )

            buttons.append(button)

        # Group the view buttons horizontally
        button_box = widgets.HBox(buttons)

        # Populate the initial view with the whole context
        context_display.value = self._blocks_html(None)

        # Draw the retrieval footprint and the heading the view buttons sit under
        footprint = widgets.HTML(
            value=f"{self._footprint_html()}<div class='ct-section'>Display Type</div>"
        )

        # Combine the footprint, the buttons and the display widgets into a vertical layout
        ui = widgets.VBox([footprint, button_box, context_display])

        # Render the combined UI in the notebook cell
        display(ui)

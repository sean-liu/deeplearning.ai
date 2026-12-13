import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax


# --- Global Theme Configuration ---
THEME_SYNTAX = "fruity"

# --- Global Color Configuration ---

# --- SYSTEM_MESSAGES: ---
SYSTEM_MESSAGES = "#327EFF"
# Being used in function "print_system_message"
COLOR_SYSTEM_PROMPT = SYSTEM_MESSAGES

# --- USER_MESSAGES: ---
USER_MESSAGES = "#FFB800"
# Being used in function "print_user_message"
COLOR_USER_PROMPT = USER_MESSAGES

# --- TOOL_INPUT: ---
TOOL_INPUT = "#FF5534"
# Being used in function "print_tool_input"
COLOR_TOOL_INPUT = TOOL_INPUT

# --- TOOL_OUTPUT: ---
TOOL_OUTPUT = "#00855D"
# Being used in function "print_tool_output"
COLOR_TOOL_OUTPUT = TOOL_OUTPUT

# --- AGENT_RESPONSE: ---
AGENT_RESPONSE = "#FF00FF"
# Being used in function "print_agent_response"
COLOR_AGENT_RESPONSE = AGENT_RESPONSE

# --- OTHERS ---

# Being used in function "print_agent_response"
COLOR_FINAL_ANSWER_BANNER = "black on " + AGENT_RESPONSE

# Being used in function "print_tool_error"
COLOR_TOOL_ERROR = "red"

# Being used in function "print_tool_output"
# Max characters of any single string value shown in a tool-output display
DISPLAY_CONTENT_LIMIT = 2000



class ConsoleOutput:
    """
    Handles all formatted terminal output for the agent execution.
    """

    @property
    def console(self):
        """
        Configures and returns the rich console instance.

        Returns:
            console_instance (Console): The configured rich console object.
        """
        # Initialize the console object with specific configurations
        console_instance = Console(force_terminal=True, force_jupyter=False, file=sys.stdout, width=85)
        
        # Return the configured console instance
        return console_instance

    
    def print_system_message(self, prompt):
        """
        Prints the system message to the console.

        Args:
            prompt (str): The text content of the system message.
        """
        # Output a blank line for visual spacing
        self.console.print()
        
        # Encapsulate the prompt text within a styled panel
        panel = Panel(
            prompt,
            title=f"[bold {COLOR_SYSTEM_PROMPT}]System Message[/bold {COLOR_SYSTEM_PROMPT}]",
            border_style=COLOR_SYSTEM_PROMPT
        )
        
        # Display the panel on the console
        self.console.print(panel)

        
    def print_user_message(self, prompt):
        """
        Prints the user query to the console.

        Args:
            prompt (str): The text content of the user message.
        """
        # Output a blank line for visual spacing
        self.console.print()
        
        # Encapsulate the user query within a styled panel
        panel = Panel(
            prompt,
            title=f"[bold {COLOR_USER_PROMPT}]User Message[/bold {COLOR_USER_PROMPT}]",
            border_style=COLOR_USER_PROMPT
        )
        
        # Display the panel on the console
        self.console.print(panel)

        
    def print_tool_input(self, tool_name, args):
        """
        Renders tool inputs as a formatted block.

        Args:
            tool_name (str): The identifier of the tool being executed.
            args (str or dict): The input arguments provided to the tool.
        """
        # Check if args is a JSON string and parse it for pretty printing
        if isinstance(args, str):
            # Attempt to parse the string arguments as JSON
            try:
                # Load the JSON string into a dictionary structure
                args = json.loads(args)
            # Handle cases where the string is not valid JSON
            except json.JSONDecodeError:
                # Proceed without modifying the original arguments
                pass
        
        # Format the arguments if they are currently a dictionary
        if isinstance(args, dict):
            # Serialize the dictionary to a formatted JSON string
            json_str = json.dumps(args, indent=2)
            
            # Apply syntax highlighting to the resulting JSON string
            content = Syntax(json_str, "json", theme=THEME_SYNTAX, background_color="default", line_numbers=False, word_wrap=True)
        # Handle the arguments if they are not a dictionary
        else:
            # Convert the arguments directly into a standard string
            content = str(args)

        # Wrap the formatted content within a visual panel component
        panel = Panel(
            content,
            title=f"[bold {COLOR_TOOL_INPUT}]Tool Input:[/bold {COLOR_TOOL_INPUT}] [{COLOR_TOOL_INPUT}]{tool_name}[/{COLOR_TOOL_INPUT}]",
            border_style=COLOR_TOOL_INPUT,
            expand=False
        )
        
        # Output a blank line for visual spacing
        self.console.print()
        
        # Render the constructed panel to the console
        self.console.print(panel)
        
        
    def _truncate_for_display(self, data, limit=DISPLAY_CONTENT_LIMIT):
        """
        Recursively truncates long string values for display only, returning a
        new structure. Any string longer than the limit is clipped and prefixed
        with a tag noting the original length. The passed object is never
        modified, so the agent still receives the full, untruncated output. This
        is generic: it applies to any string field of any tool output shape.

        Args:
            data (Any): The extracted output data (dict, list, or scalar).
            limit (int): The maximum characters to display per string value.

        Returns:
            truncated (Any): A copy of the data with long strings truncated.
        """
        # Recurse into dictionaries, rebuilding each value
        if isinstance(data, dict):
            return {key: self._truncate_for_display(value, limit) for key, value in data.items()}
        # Recurse into lists, rebuilding each element
        if isinstance(data, list):
            return [self._truncate_for_display(value, limit) for value in data]
        # Clip overly long strings and prepend a clear, generic truncation tag
        if isinstance(data, str) and len(data) > limit:
            return f"<--- DISPLAY TRUNCATED FOR USER ONLY: SHOWING FIRST {limit} OF {len(data)} CHARS SENT TO AGENT ---> {data[:limit]}"
        # Leave short strings and non-string values unchanged
        return data


    def print_tool_output(self, tool_name, output, truncate=False):
        """
        Renders the tool output as a formatted block.

        Args:
            tool_name (str): The identifier of the tool that was executed.
            output (Any): The resulting output from the executed tool.
            truncate (bool): Whether to truncate long string values for display. Defaults to False.
        """
        # Attempt to extract dictionary if it's a Pydantic model
        if hasattr(output, 'model_dump'):
            # Extract the dictionary data using the model_dump method
            output_data = output.model_dump()
        # Attempt to extract dictionary using the legacy dict method
        elif hasattr(output, 'dict'):
            # Extract the dictionary data using the dict method
            output_data = output.dict()
        # Handle standard outputs without special extraction needs
        else:
            # Assign the raw output directly to the data variable
            output_data = output

        # Truncate any overly long string values for display only if requested; the untouched
        # original output is what the agent actually receives (fed via model_dump_json)
        if truncate:
            output_data = self._truncate_for_display(output_data)

        # Check if the output data is a dictionary or a list
        if isinstance(output_data, (dict, list)):
            # Serialize the structure to a formatted JSON string
            json_str = json.dumps(output_data, indent=2)
            
            # Apply syntax highlighting to the JSON output string
            content = Syntax(json_str, "json", theme=THEME_SYNTAX, background_color="default", line_numbers=False, word_wrap=True)
        # Handle other types of output data
        else:
            # Convert the output data directly into a standard string
            content = str(output_data)

        # Enclose the formatted content within a visual panel component
        panel = Panel(
            content,
            title=f"[bold {COLOR_TOOL_OUTPUT}]Tool Output:[/bold {COLOR_TOOL_OUTPUT}] [{COLOR_TOOL_OUTPUT}]{tool_name}[/{COLOR_TOOL_OUTPUT}]",
            border_style=COLOR_TOOL_OUTPUT,
            expand=False
        )
        
        # Output a blank line for visual spacing
        self.console.print()
        
        # Render the constructed panel to the console
        self.console.print(panel)

        
    def print_tool_error(self, error_msg):
        """
        Prints an error message from a failed tool execution.

        Args:
            error_msg (str): The description of the error to be displayed.
        """
        # Output a blank line to provide visual separation
        self.console.print()
        
        # Print the styled error message text to the console
        self.console.print(f"    [bold {COLOR_TOOL_ERROR}]⚠ Tool Error:[/bold {COLOR_TOOL_ERROR}] {error_msg}")


    def print_agent_response(self, answer):
        """
        Prints the conclusive response from the agent.

        Args:
            answer (str): The text of the final generated response.
        """
        # Output a blank line for visual spacing
        self.console.print()

        # Center the banner label across the full console width
        banner_text = "AGENT'S FINAL RESPONSE".center(self.console.width)

        # Display the banner as a solid, color-filled block
        self.console.print(
            f"[bold {COLOR_FINAL_ANSWER_BANNER}]{banner_text}[/bold {COLOR_FINAL_ANSWER_BANNER}]"
        )

        # Enclose the answer within a pink rectangle (the banner serves as its label)
        panel = Panel(
            answer,
            border_style=COLOR_AGENT_RESPONSE
        )

        # Display the panel on the console
        self.console.print(panel)


# Instantiate the global console output object
out = ConsoleOutput()
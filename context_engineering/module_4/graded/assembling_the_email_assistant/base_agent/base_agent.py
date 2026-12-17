import time

from pydantic import BaseModel

import console_output
from . import context_tracker, tokens_tracker


class ToolError(BaseModel):
    """
    Represents any error encountered during the execution of a tool.

    Args:
        message (str): A descriptive message detailing the specific error that occurred.
    """

    # Define a string attribute to hold the error message details
    message: str


class Agent:
    """
    Manages the interaction between a language model and a set of tools
    to accomplish tasks based on a system prompt and user queries, while
    tracking token usage through a TokensTracker object.
    """

    def __init__(self, system_prompt, tools, client, model, max_iterations=10,
                 on_run_start=None, on_iteration_start=None, on_run_end=None):
        """
        Initializes the Agent instance with core settings and dependencies.

        Args:
            system_prompt (str): The foundational instructions guiding the
                                 behavior of the agent.
            tools (list): A collection of tool objects the agent starts every
                          run with. A tool_search tool can add more during a
                          run, just-in-time.
            client (object): The API client for communicating with the
                             language model backend.
            model (str): The specific language model identifier to utilize.
            max_iterations (int): The upper limit on the number of action
                                  cycles the agent can perform. Defaults to 10.
            on_run_start (callable): Optional pre hook run once before the agent
                                     starts. It may return a list of messages,
                                     which are placed right after the system
                                     prompt. Defaults to None.
            on_iteration_start (callable): Optional pre hook run at the start of
                                           each iteration, returning the context
                                           that iteration's model call is made
                                           with. Defaults to None.
            on_run_end (callable): Optional post hook run once the agent has an
                                   answer. It receives the user query, the
                                   answer, and the run's context tracker.
                                   Defaults to None.
        """
        # Store the guiding instructions for the agent
        self.system_prompt = system_prompt
        # Assign the provided client
        self.openai_client = client
        # Set the designated language model to be used for generation
        self.model = model
        # Store the list of available tools for execution. Copied because the
        # toolset can grow mid-run (tool_search loading tools just-in-time), and
        # that growth must not mutate the list the caller passed in.
        self.tools = list(tools)
        # Snapshot of the construction-time toolset, so every run (and reset())
        # starts from the tools the agent was built with.
        self._initial_tools = list(self.tools)
        # Define the maximum number of interaction loops allowed
        self.max_iterations = max_iterations
        # Store the optional pre hook run once before the agent starts
        self.on_run_start = on_run_start
        # Store the optional pre hook run at the start of each iteration
        self.on_iteration_start = on_iteration_start
        # Store the optional post hook run once the agent has an answer
        self.on_run_end = on_run_end
        # Initialize the token tracker as None
        self.tokens_tracker = None
        # Initialize the context tracker as None
        self.context_tracker = None


    def reset(self):
        """
        Restores the toolset to its construction-time state, undoing any
        just-in-time tool loading from a previous run.
        """
        self.tools = list(self._initial_tools)


    def run(self, user_query, show_resend=False):
        """
        Executes the agent loop, processing the user query, invoking tools
        as necessary, tracking token usage, and returning the final response.

        Should the loop exhaust its iterations without producing an answer, a
        final fallback call instructs the model to stop calling tools and
        synthesize the best answer it can from everything gathered so far.

        Every run starts from the tools the agent was built with. Tools that a
        tool_search call loads during the run are added just-in-time, and they
        stay available until the run ends.

        When an on_run_start hook is attached, it runs once before the loop begins.
        Any messages it returns are placed right after the system prompt.

        When an on_iteration_start hook is attached, it runs at the start of each
        iteration and returns the context that iteration's model call is made with.

        When an on_run_end hook is attached, it receives the user query, the
        agent's synthesized answer, and the context tracker holding the whole
        run, and whatever the hook returns becomes the final answer.

        Args:
            user_query (str): The input prompt or task description from
                              the user.
            show_resend (bool): A flag to display the whole context re-sent
                                on every call, rather than printing the
                                prompts once. Defaults to False.

        Returns:
            final_response (str): The final answer, returned by the on_run_end
                                  hook when one is attached, otherwise the
                                  agent's own answer from the main loop or the
                                  fallback synthesis call.
            tokens_tracker (TokensTracker): The tracker holding the recorded
                                            token counts, returned alongside
                                            the response.
            context_tracker (ContextTracker): The tracker holding the captured
                                              context window, returned alongside
                                              the response.
        """
        # Start from the tools the agent was built with
        self.reset()

        # Run the optional pre hook before the agent starts, keeping any messages it returns
        startup_messages = (self.on_run_start() if self.on_run_start else None) or []

        # Create a fresh token tracker for this run
        self.tokens_tracker = tokens_tracker.TokensTracker()

        # Create a fresh context tracker for this run
        self.context_tracker = context_tracker.ContextTracker()

        # Display the system prompt, any startup messages, and the user prompt once
        # when not showing the resend
        if not show_resend:
            console_output.out.print_system_message(self.system_prompt)
            for message in startup_messages:
                if message["role"] == "system":
                    console_output.out.print_system_message(message["content"])
                else:
                    console_output.out.print_user_message(message["content"])
            console_output.out.print_user_message(user_query)

        # Initialize the conversation context with the system prompt, any startup
        # messages, and the user message
        context = (
            [{"role": "system", "content": self.system_prompt}]
            + startup_messages
            + [{"role": "user", "content": user_query}]
        )

        # Iterate up to the maximum permitted number of action cycles
        for iteration in range(self.max_iterations):
            console_output.out.print_iteration(iteration + 1, self.max_iterations)

            # Map tool names to their instances. Rebuilt every iteration because
            # the toolset can grow mid-run: tool_search loads tool definitions
            # just-in-time, and the newly loaded tools have to be dispatchable.
            tools_by_name = {t.name: t for t in self.tools}

            # Run the optional pre hook, which returns the context this call is made with
            if self.on_iteration_start:
                context = self.on_iteration_start(
                    context, tracker=self.tokens_tracker, model=self.model,
                )

            # Display the whole context being re-sent on this call
            if show_resend:
                self.tokens_tracker.display_accumulated_input(context, tools=self.tools)

            # Count the re-sent context, flagged as part of the agent's context window
            self.tokens_tracker.count_input_tokens(
                context, model=self.model, tools=self.tools, in_context=True,
            )

            # Request a completion from the language model backend
            response = self.openai_client.responses.create(
                model=self.model,
                tools=[t.to_json_schema() for t in self.tools],
                input=context,
            )

            # Record the token usage of the generated response output
            self.tokens_tracker.count_output_tokens(
                response.output, model=self.model, in_context=True,
            )

            # Append the model's generated output to the ongoing context
            context.extend(response.output)

            # Extract any tool invocation requests from the model output
            tool_calls = [item for item in response.output if item.type == 'function_call']

            # Check if the model decided not to call any tools
            if not tool_calls:
                # Assign the answer the agent arrived at to a designated variable
                agent_answer = response.output_text

                # Capture the context window as it stood when the agent stopped
                self.context_tracker.capture_context_window(context, tools=self.tools)

                # Display the response the agent arrived at
                console_output.out.print_agent_response(agent_answer)

                # Hand the answer to the post hook when one is attached
                if self.on_run_end:
                    # Run the hook, handing it the run's context
                    final_response = self.on_run_end(
                        user_query, agent_answer, context_tracker=self.context_tracker
                    )
                # Take the agent's own answer as final when no hook is attached
                else:
                    # Use the agent's answer unchanged
                    final_response = agent_answer

                # Return the final response together with both trackers
                return final_response, self.tokens_tracker, self.context_tracker

            # Process each tool invocation requested by the model
            for tool_call in tool_calls:
                # Retrieve the specific tool instance using its name
                tool = tools_by_name.get(tool_call.name)

                # Display the tool input
                console_output.out.print_tool_input(tool_call.name, tool_call.arguments)

                # Check if the requested tool does not exist
                if tool is None:
                    # Generate an error object for the missing tool
                    output = ToolError(message=f"Error: no such tool {tool_call.name}")
                    # Display the tool error
                    console_output.out.print_tool_error(f"Error: no such tool {tool_call.name}")
                # Handle the case where the tool is valid and available
                else:
                    # Execute the tool with the provided arguments
                    output = tool(tool_call.arguments)
                    # Display the tool output
                    console_output.out.print_tool_output(tool_call.name, output)

                    # Just-in-time tool loading: a tool_search call exposes the
                    # tools it retrieved on `.last_results`. Fold them into the
                    # toolset so their definitions reach the model on the next
                    # turn and it can call them. Any tool without `.last_results`
                    # (every email tool) is left untouched.
                    for loaded in getattr(tool, "last_results", []):
                        if loaded.name not in tools_by_name:
                            self.tools.append(loaded)
                            tools_by_name[loaded.name] = loaded

                # Add the result of the tool execution back into the context
                context.append(
                    {
                        "type": "function_call_output",
                        "call_id": tool_call.call_id,
                        "output": output.model_dump_json(),
                    }
                )

            # ⏳ Pause execution briefly before the next iteration
            time.sleep(2)

        # Alert for reaching maximum iterations
        console_output.out.print_alert(
            "TIMEOUT",
            (
                f"Agent Loop Terminated - Maximum iterations ({self.max_iterations}) "
                "reached. Synthesizing best possible answer..."
            )
        )

        # Announce the fallback call that forces the model to answer
        console_output.out.print_fallback_iteration()

        # Instruct the model to stop calling tools and synthesize its best answer
        synthesis_prompt = (
            "Do not call any more tools. Based on everything gathered so "
            "far, provide your best possible answer to the user's original query."
        )

        # Append the synthesis instruction to the ongoing context
        context.append({"role": "user", "content": synthesis_prompt})

        # Display the re-sent context without the tool schemas
        if show_resend:
            self.tokens_tracker.display_accumulated_input(context, tools=None)

        # Otherwise display just the synthesis prompt
        else:
            console_output.out.print_user_message(synthesis_prompt)

        # Count the re-sent context, without the tool schemas
        self.tokens_tracker.count_input_tokens(
            context, model=self.model, tools=None, in_context=True,
        )

        # ⏳ Pause execution briefly before the synthesis call
        time.sleep(2)

        # Request the synthesized answer from the backend
        response = self.openai_client.responses.create(
            model=self.model,
            input=context,
        )

        # Record the token usage of the generated synthesis output
        self.tokens_tracker.count_output_tokens(
            response.output, model=self.model, in_context=True,
        )

        # Append the model's generated output to the ongoing context
        context.extend(response.output)

        # Assign the answer the agent arrived at to a designated variable
        agent_answer = response.output_text

        # Capture the context window as it stood when the agent stopped
        self.context_tracker.capture_context_window(context, tools=self.tools)

        # Display the response the agent arrived at
        console_output.out.print_agent_response(agent_answer)

        # Hand the answer to the post hook when one is attached
        if self.on_run_end:
            # Run the hook, handing it the run's context
            final_response = self.on_run_end(
                user_query, agent_answer, context_tracker=self.context_tracker
            )
        # Take the agent's own answer as final when no hook is attached
        else:
            # Use the agent's answer unchanged
            final_response = agent_answer

        # Return the final response together with both trackers
        return final_response, self.tokens_tracker, self.context_tracker

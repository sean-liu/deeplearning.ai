import console_output


###################################################
################# ANSWER FINALIZER ################
###################################################

class AnswerFinalizer:
    """
    The finalization component invoked once at the end of an agent's 
    execution cycle to reduce the agent's synthesized answer into a 
    single, direct final output.
    """

    # The system prompt guiding the finalizer
    FINALIZER_SYSTEM_PROMPT = (
        "You are given a user's query and the synthesized answer an agent arrived "
        "at. From that synthesized answer, give the single most direct, "
        "best-supported answer to the query, using only the information it "
        "contains. Do not introduce new facts, and do not include extra "
        "explanation, reasoning, or tables — return only the direct answer."
    )

    def __init__(self, client, model):
        """
        Initializes the answer finalizer with its own model configuration.

        Args:
            client (object): The OpenAI client used for the finalize call.
            model (str): The model identifier used for finalization.
        """
        # Store the client used for this component's isolated model call
        self.client = client
        # Store the model identifier used for finalization
        self.model = model

    def finalize(self, user_query, synthesized_answer, tracker):
        """
        Reduces the agent's synthesized answer to a single, direct answer.

        Args:
            user_query (str): The original user query.
            synthesized_answer (str): The synthesized answer to finalize.
            tracker (object): The token tracker handed over by the agent, used to
                              count this hook's own call.

        Returns:
            final_answer (str): A direct, best-supported answer to the query.
        """
        # Announce the on_run_end hook has taken over
        console_output.out.print_alert(
            "INITIATING ANSWER FINALIZATION",
            ("Reducing the synthesized answer into a single, direct answer to "
             "the user's original query..."),
            color="yellow"
        )

        # Build the isolated input this hook sends, seeing only the query and the
        # answer under review rather than the agent's whole context
        finalize_input = [
            {"role": "system", "content": self.FINALIZER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Original query:\n{user_query}\n\n"
                    f"Synthesized answer:\n{synthesized_answer}"
                ),
            },
        ]

        # Display the system message this hook sends on its own call
        console_output.out.print_system_message(self.FINALIZER_SYSTEM_PROMPT)

        # Display the user message this hook sends on its own call
        console_output.out.print_user_message(finalize_input[1]["content"])

        # 🔢 TOKEN COUNTING: record the tokens this call sends, flagged out of
        # context because the hook runs isolated from the agent's conversation
        tracker.count_input_tokens(
            finalize_input, model=self.model, in_context=False,
        )

        # Make an isolated, tool-free call asking for the single direct answer
        response = self.client.responses.create(
            model=self.model,
            input=finalize_input,
        )

        # 🔢 TOKEN COUNTING: record what this call generated in reply, flagged
        # out of context as well
        tracker.count_output_tokens(
            response.output, model=self.model, in_context=False,
        )

        # Capture the direct answer returned by the finalizing call
        final_answer = response.output_text

        # Announce the on_run_end hook has finished its work
        console_output.out.print_alert(
            "ANSWER FINALIZATION COMPLETE",
            ("The synthesized answer has been reduced to a single, direct "
             "answer, which is what the agent now hands back."),
            color="green"
        )

        # Display the on_run_end hook's output
        console_output.out.print_hook_output(
            "Agent on_run_end Hook", 
            "Final Answer", 
            final_answer
        )

        # Return the finalized, direct answer
        return final_answer

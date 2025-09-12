"""
Data formatters for converting function calling datasets to Llama 3.1 chat format.
"""

import json
from typing import Dict, List, Any, Optional


class Llama31ChatFormatter:
    """Format function calling data for Llama 3.1 Instruct model."""

    # Llama 3.1 special tokens
    BOS_TOKEN = "<|begin_of_text|>"
    EOT_TOKEN = "<|eot_id|>"
    START_HEADER = "<|start_header_id|>"
    END_HEADER = "<|end_header_id|>"

    def __init__(self, system_prompt: Optional[str] = None):
        """
        Initialize formatter.

        Args:
            system_prompt: Custom system prompt. If None, uses default.
        """
        self.system_prompt = system_prompt or (
            "You are a helpful assistant with access to the following functions. "
            "Use them if required to answer the user's query."
        )

    def format_functions(self, functions: List[Dict[str, Any]]) -> str:
        """
        Format function definitions as JSON string.

        Args:
            functions: List of function definitions (OpenAI format)

        Returns:
            JSON string of function definitions
        """
        return json.dumps(functions, indent=2)

    def format_function_call(self, function_call: Dict[str, Any]) -> str:
        """
        Format a function call as JSON string.

        Args:
            function_call: Dictionary with 'name' and 'arguments' keys

        Returns:
            JSON string of function call
        """
        return json.dumps(function_call, indent=2)

    def create_chat_message(
        self,
        user_message: str,
        functions: List[Dict[str, Any]],
        assistant_response: str,
        function_call: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Create a complete Llama 3.1 formatted chat message.

        Args:
            user_message: The user's query
            functions: List of available functions
            assistant_response: Assistant's text response (can be empty if function call)
            function_call: Optional function call dict with 'name' and 'arguments'

        Returns:
            Formatted string ready for training
        """
        # Build system message with functions
        system_content = self.system_prompt
        if functions:
            system_content += "\n\n" + self.format_functions(functions)

        # Start with BOS and system message
        formatted = f"{self.BOS_TOKEN}"
        formatted += f"{self.START_HEADER}system{self.END_HEADER}\n\n"
        formatted += f"{system_content}{self.EOT_TOKEN}"

        # Add user message
        formatted += f"{self.START_HEADER}user{self.END_HEADER}\n\n"
        formatted += f"{user_message}{self.EOT_TOKEN}"

        # Add assistant response
        formatted += f"{self.START_HEADER}assistant{self.END_HEADER}\n\n"

        # If there's a function call, format it
        if function_call:
            formatted += self.format_function_call(function_call)
        elif assistant_response:
            formatted += assistant_response

        formatted += self.EOT_TOKEN

        return formatted

    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """
        Format a single training example.

        Args:
            example: Dictionary with keys:
                - user_message (str): User's query
                - functions (List[Dict]): Available functions
                - assistant_response (str, optional): Text response
                - function_call (Dict, optional): Function call details

        Returns:
            Dictionary with 'text' key containing formatted message
        """
        formatted_text = self.create_chat_message(
            user_message=example.get("user_message", ""),
            functions=example.get("functions", []),
            assistant_response=example.get("assistant_response", ""),
            function_call=example.get("function_call")
        )

        return {"text": formatted_text}

    @staticmethod
    def convert_from_glaive(example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert Glaive function calling format to standard format.

        Args:
            example: Glaive formatted example

        Returns:
            Standardized example dictionary
        """
        # Glaive format: {"system": str, "chat": str}
        # Parse the chat field which contains the conversation
        chat = example.get("chat", "")

        # Extract user message, functions, and assistant response
        # This is simplified - actual implementation would need robust parsing
        lines = chat.split("\n")

        user_message = ""
        functions = []
        assistant_response = ""
        function_call = None

        # Parse the conversation (simplified)
        for i, line in enumerate(lines):
            if "USER:" in line:
                user_message = lines[i + 1] if i + 1 < len(lines) else ""
            elif "ASSISTANT:" in line:
                assistant_response = lines[i + 1] if i + 1 < len(lines) else ""

        # Extract functions from system message if present
        system = example.get("system", "")
        if "functions" in system:
            try:
                # Simple extraction - real implementation would be more robust
                import re
                func_match = re.search(r'\{.*\}', system, re.DOTALL)
                if func_match:
                    functions = json.loads(func_match.group())
            except:
                pass

        return {
            "user_message": user_message.strip(),
            "functions": functions if isinstance(functions, list) else [functions],
            "assistant_response": assistant_response.strip(),
            "function_call": function_call
        }

    @staticmethod
    def convert_from_xlam(example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert xLAM function calling format to standard format.

        Args:
            example: xLAM formatted example

        Returns:
            Standardized example dictionary
        """
        # xLAM format typically has: query, tools, answers
        return {
            "user_message": example.get("query", ""),
            "functions": example.get("tools", []),
            "assistant_response": "",
            "function_call": example.get("answers", {})
        }


def create_formatter(template_type: str = "llama-3.1-chat", **kwargs) -> Llama31ChatFormatter:
    """
    Factory function to create formatters.

    Args:
        template_type: Type of template to use
        **kwargs: Additional arguments for formatter

    Returns:
        Formatter instance
    """
    if template_type == "llama-3.1-chat":
        return Llama31ChatFormatter(**kwargs)
    else:
        raise ValueError(f"Unknown template type: {template_type}")

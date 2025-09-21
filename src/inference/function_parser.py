"""
Function call parsing and validation utilities.
"""

import json
import re
from typing import Dict, List, Any, Optional


class FunctionCallParser:
    """Parse and validate function calls from model outputs."""

    @staticmethod
    def extract_json(text: str) -> Optional[str]:
        """
        Extract JSON from text, handling various formats.

        Args:
            text: Text potentially containing JSON

        Returns:
            Extracted JSON string or None
        """
        # Try to find JSON object or array
        patterns = [
            r'\{[^{}]*\}',  # Simple object
            r'\{.*?\}',  # Object with nesting
            r'\[.*?\]',  # Array
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                try:
                    # Validate it's actually JSON
                    json.loads(match.group())
                    return match.group()
                except json.JSONDecodeError:
                    continue

        return None

    @staticmethod
    def parse_function_call(text: str) -> Optional[Dict[str, Any]]:
        """
        Parse function call from model output.

        Args:
            text: Model output text

        Returns:
            Dictionary with 'name' and 'arguments' or None
        """
        # Try to parse as direct JSON
        try:
            data = json.loads(text.strip())

            if isinstance(data, dict):
                # OpenAI format: {"name": "...", "arguments": {...}}
                if 'name' in data:
                    return {
                        'name': data['name'],
                        'arguments': data.get('arguments', {})
                    }

                # Alternative format: {"function": {"name": "...", "arguments": {...}}}
                if 'function' in data and isinstance(data['function'], dict):
                    return {
                        'name': data['function'].get('name'),
                        'arguments': data['function'].get('arguments', {})
                    }

            return None

        except json.JSONDecodeError:
            # Try to extract JSON from text
            json_str = FunctionCallParser.extract_json(text)
            if json_str:
                try:
                    data = json.loads(json_str)
                    if isinstance(data, dict) and 'name' in data:
                        return {
                            'name': data['name'],
                            'arguments': data.get('arguments', {})
                        }
                except:
                    pass

        return None

    @staticmethod
    def validate_function_call(
        function_call: Dict[str, Any],
        available_functions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Validate function call against available functions.

        Args:
            function_call: Parsed function call
            available_functions: List of function definitions

        Returns:
            Dictionary with 'valid' bool and 'errors' list
        """
        errors = []

        # Check if function exists
        function_name = function_call.get('name')
        if not function_name:
            errors.append("Missing function name")
            return {'valid': False, 'errors': errors}

        # Find function definition
        function_def = None
        for func in available_functions:
            if func.get('name') == function_name:
                function_def = func
                break

        if not function_def:
            errors.append(f"Unknown function: {function_name}")
            return {'valid': False, 'errors': errors}

        # Validate arguments
        arguments = function_call.get('arguments', {})
        if not isinstance(arguments, dict):
            try:
                arguments = json.loads(arguments)
            except:
                errors.append("Arguments must be a valid JSON object")
                return {'valid': False, 'errors': errors}

        # Check required parameters
        parameters = function_def.get('parameters', {})
        required_params = parameters.get('required', [])

        for param in required_params:
            if param not in arguments:
                errors.append(f"Missing required parameter: {param}")

        # Check parameter types (basic validation)
        properties = parameters.get('properties', {})
        for param, value in arguments.items():
            if param in properties:
                expected_type = properties[param].get('type')
                # Basic type checking
                if expected_type == 'string' and not isinstance(value, str):
                    errors.append(f"Parameter '{param}' should be string")
                elif expected_type == 'integer' and not isinstance(value, int):
                    errors.append(f"Parameter '{param}' should be integer")
                elif expected_type == 'number' and not isinstance(value, (int, float)):
                    errors.append(f"Parameter '{param}' should be number")
                elif expected_type == 'boolean' and not isinstance(value, bool):
                    errors.append(f"Parameter '{param}' should be boolean")
                elif expected_type == 'array' and not isinstance(value, list):
                    errors.append(f"Parameter '{param}' should be array")
                elif expected_type == 'object' and not isinstance(value, dict):
                    errors.append(f"Parameter '{param}' should be object")

        return {
            'valid': len(errors) == 0,
            'errors': errors
        }

    @staticmethod
    def format_function_response(
        function_call: Dict[str, Any],
        validation_result: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Format function call for API response.

        Args:
            function_call: Parsed function call
            validation_result: Optional validation result

        Returns:
            Formatted response dictionary
        """
        response = {
            'function_call': {
                'name': function_call.get('name'),
                'arguments': function_call.get('arguments', {})
            }
        }

        if validation_result:
            response['valid'] = validation_result['valid']
            if not validation_result['valid']:
                response['errors'] = validation_result['errors']

        return response


class FunctionRegistry:
    """Registry for managing available functions."""

    def __init__(self):
        self.functions = {}

    def register(self, function_def: Dict[str, Any]):
        """Register a function definition."""
        name = function_def.get('name')
        if not name:
            raise ValueError("Function definition must have a name")

        self.functions[name] = function_def

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        """Get function definition by name."""
        return self.functions.get(name)

    def list_all(self) -> List[Dict[str, Any]]:
        """List all registered functions."""
        return list(self.functions.values())

    def clear(self):
        """Clear all registered functions."""
        self.functions.clear()

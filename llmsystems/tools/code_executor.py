"""
Code executor tool (sandboxed Python execution)

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict
import sys
from io import StringIO
import contextlib

from llmsystems.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class CodeExecutorTool(BaseTool):
    """
    Tool for executing Python code

    WARNING: This is a basic implementation. For production use,
    implement proper sandboxing (Docker, restricted execution, etc.)
    """

    def __init__(self, timeout: int = 5):
        """
        Initialize code executor

        Args:
            timeout: Execution timeout in seconds
        """
        super().__init__(
            name="PythonREPL",
            description="Execute Python code and return the output. Input should be valid Python code."
        )
        self.timeout = timeout

    async def run(self, input_data: Any, **kwargs) -> str:
        """
        Execute Python code

        Args:
            input_data: Python code to execute
            **kwargs: Additional parameters

        Returns:
            Execution output or error
        """
        code = str(input_data).strip()
        logger.info(f"Executing code:\n{code[:100]}...")

        try:
            output = self._execute_code(code)
            return output if output else "Code executed successfully (no output)"
        except Exception as e:
            logger.error(f"Error executing code: {e}")
            return f"Error: {str(e)}"

    def _execute_code(self, code: str) -> str:
        """
        Execute code in a restricted environment

        Args:
            code: Python code to execute

        Returns:
            Captured output
        """
        # Capture stdout and stderr
        stdout = StringIO()
        stderr = StringIO()

        # Restricted globals (remove dangerous builtins)
        safe_globals = {
            '__builtins__': {
                'print': print,
                'len': len,
                'range': range,
                'str': str,
                'int': int,
                'float': float,
                'bool': bool,
                'list': list,
                'dict': dict,
                'set': set,
                'tuple': tuple,
                'abs': abs,
                'min': min,
                'max': max,
                'sum': sum,
                'sorted': sorted,
                'enumerate': enumerate,
                'zip': zip,
            }
        }

        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                # Execute code
                exec(code, safe_globals, {})

            # Get output
            output = stdout.getvalue()
            errors = stderr.getvalue()

            if errors:
                return f"Output:\n{output}\n\nWarnings/Errors:\n{errors}"
            return output

        except Exception as e:
            return f"Execution error: {str(e)}\n{stderr.getvalue()}"

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get parameters schema"""
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute"
                }
            },
            "required": ["code"]
        }

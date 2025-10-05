"""
Calculator tool for mathematical operations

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
import ast
import operator

from llmsystems.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class CalculatorTool(BaseTool):
    """
    Tool for performing mathematical calculations

    Safely evaluates mathematical expressions
    """

    # Allowed operators for safe evaluation
    ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg,
    }

    # Allowed functions
    ALLOWED_FUNCTIONS = {
        'abs': abs,
        'round': round,
        'min': min,
        'max': max,
    }

    def __init__(self):
        """Initialize calculator tool"""
        super().__init__(
            name="Calculator",
            description="Perform mathematical calculations. Input should be a mathematical expression."
        )

    async def run(self, input_data: Any, **kwargs) -> str:
        """
        Execute calculation

        Args:
            input_data: Mathematical expression
            **kwargs: Additional parameters

        Returns:
            Calculation result
        """
        expression = str(input_data).strip()
        logger.info(f"Calculating: {expression}")

        try:
            result = self._safe_eval(expression)
            return f"{expression} = {result}"
        except Exception as e:
            logger.error(f"Error calculating {expression}: {e}")
            return f"Error: {str(e)}"

    def _safe_eval(self, expr: str) -> float:
        """
        Safely evaluate a mathematical expression

        Args:
            expr: Expression string

        Returns:
            Evaluation result

        Raises:
            ValueError: If expression contains unsafe operations
        """
        try:
            node = ast.parse(expr, mode='eval').body
            return self._eval_node(node)
        except Exception as e:
            raise ValueError(f"Invalid expression: {str(e)}")

    def _eval_node(self, node):
        """
        Recursively evaluate AST node

        Args:
            node: AST node

        Returns:
            Evaluated value
        """
        if isinstance(node, ast.Constant):
            # Constant value (Python 3.8+)
            return node.value

        elif isinstance(node, ast.BinOp):
            # Binary operation
            op_type = type(node.op)
            if op_type not in self.ALLOWED_OPERATORS:
                raise ValueError(f"Operator {op_type.__name__} not allowed")

            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            return self.ALLOWED_OPERATORS[op_type](left, right)

        elif isinstance(node, ast.UnaryOp):
            # Unary operation
            op_type = type(node.op)
            if op_type not in self.ALLOWED_OPERATORS:
                raise ValueError(f"Operator {op_type.__name__} not allowed")

            operand = self._eval_node(node.operand)
            return self.ALLOWED_OPERATORS[op_type](operand)

        elif isinstance(node, ast.Call):
            # Function call
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only named functions allowed")

            func_name = node.func.id
            if func_name not in self.ALLOWED_FUNCTIONS:
                raise ValueError(f"Function {func_name} not allowed")

            args = [self._eval_node(arg) for arg in node.args]
            return self.ALLOWED_FUNCTIONS[func_name](*args)

        else:
            raise ValueError(f"Node type {type(node).__name__} not allowed")

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get parameters schema"""
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to evaluate (e.g., '2 + 2', '10 * 3.5')"
                }
            },
            "required": ["expression"]
        }

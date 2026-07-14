# src/weather_service/tools/calculator.py
import ast
import operator

# Map AST tokens to safe Python operators
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,  # Handles negative numbers like -5
    ast.UAdd: operator.pos,  # Handles positive signs like +5
}

def _eval_node(node: ast.AST) -> float | int:
    """Recursively evaluates abstract syntax tree nodes safely."""
    if isinstance(node, ast.Num):  # Supported in older Python versions
        return node.n
    elif isinstance(node, ast.Constant):  # Python 3.8+ compatibility
        if isinstance(node.value, (int, float)):
            return node.value
        raise TypeError(f"Unsupported constant type: {type(node.value)}")
        
    elif isinstance(node, ast.BinOp):  # Binary Operations (e.g., 25 * 4)
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op_type = type(node.op)
        if op_type in SAFE_OPERATORS:
            # Prevent DivisionByZero errors from crashing the agent loop
            if op_type == ast.Div and right == 0:
                raise ZeroDivisionError("Cannot divide by zero.")
            return SAFE_OPERATORS[op_type](left, right)
        raise ValueError(f"Unsupported operator: {op_type.__name__}")
        
    elif isinstance(node, ast.UnaryOp):  # Unary Operations (e.g., -5)
        operand = _eval_node(node.operand)
        op_type = type(node.op)
        if op_type in SAFE_OPERATORS:
            return SAFE_OPERATORS[op_type](operand)
        raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        
    raise ValueError(f"Malicious or unsupported expression structure: {type(node).__name__}")

def evaluate_math_expression(expression: str) -> str:
    """
    Safely calculates math expression strings without using risky eval() blocks.
    
    Returns a string representation of the result or a clean error message.
    """
    # Clean up whitespace formatting anomalies
    cleaned_expr = "".join(expression.split())
    
    try:
        # Parse into a syntax tree shell
        tree = ast.parse(cleaned_expr, mode='eval')
        result = _eval_node(tree.body)
        return str(result)
    except ZeroDivisionError:
        return "Error: Division by zero is mathematically undefined."
    except Exception as exc:
        # Logs the parsing exception silently and sends an actionable response to the LLM
        return f"Error: Failed to process calculation. Details: {str(exc)}"


"""A tiny, safe calculator for the agent's `calculate` tool.

The model sends us text like "2 * (3 + 4)". We never hand that text to Python's own
run-this-string functions, because that would let a prompt-injected document run code.
Instead we parse it into a tree (a structured form of the expression) and only accept a
short list of harmless node types: numbers, + - * / // % ** and unary + and -.
Anything else (names, calls, attributes, lists, strings...) is refused.

Limits keep a hostile expression from eating CPU or memory, for example 9**9**9.
"""

import ast
import math
import operator

MAX_EXPRESSION_CHARS = 100
MAX_NODES = 50
MAX_EXPONENT = 100
MAX_INT_BITS = 4000

Number = int | float


class CalculatorError(ValueError):
    """The expression was refused or could not be computed. The message is short and safe."""


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _check_number(value: object) -> Number:
    """Make sure a value is a plain, bounded int or float."""
    # type() and not isinstance(): bool is a subclass of int and must not slip through.
    if type(value) is int:
        if value.bit_length() > MAX_INT_BITS:
            raise CalculatorError("number too large")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise CalculatorError("result is not a finite number")
        return value
    # For example complex numbers from (-8) ** 0.5.
    raise CalculatorError("result is not a real number")


def _eval_node(node: ast.AST) -> Number:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise CalculatorError("only numbers are allowed")
        return _check_number(node.value)

    if isinstance(node, ast.UnaryOp):
        unary = _UNARY_OPS.get(type(node.op))
        if unary is None:
            raise CalculatorError("operator not allowed")
        return _check_number(unary(_eval_node(node.operand)))

    if isinstance(node, ast.BinOp):
        binary = _BIN_OPS.get(type(node.op))
        if binary is None:
            raise CalculatorError("operator not allowed")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            # Check the exponent BEFORE computing, so 9**9**9 never starts to run.
            if abs(right) > MAX_EXPONENT:
                raise CalculatorError("exponent too large (max 100)")
            # Cheap size guess for int powers, so a huge base cannot build a huge number first.
            if type(left) is int and type(right) is int and right > 0:
                bits_needed = left.bit_length() * right
                if bits_needed > MAX_INT_BITS + MAX_EXPONENT:
                    raise CalculatorError("number too large")
        return _check_number(binary(left, right))

    # Names, calls, attributes, subscripts, lambdas, comprehensions and everything else.
    raise CalculatorError("expression not allowed")


def safe_eval(expression: str) -> Number:
    """Compute a plain arithmetic expression, or raise CalculatorError."""
    if not isinstance(expression, str):
        raise CalculatorError("expression must be text")
    if not 1 <= len(expression) <= MAX_EXPRESSION_CHARS:
        raise CalculatorError("expression must be 1 to 100 characters")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError):
        raise CalculatorError("not a valid expression") from None
    except (RecursionError, MemoryError):
        raise CalculatorError("expression too complex") from None

    # ast.walk is a loop, not recursion, so counting first is safe for any tree size.
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalculatorError("expression too complex")

    try:
        return _eval_node(tree)
    except CalculatorError:
        raise
    except ZeroDivisionError:
        raise CalculatorError("division by zero") from None
    except OverflowError:
        raise CalculatorError("number too large") from None
    except (RecursionError, MemoryError):
        raise CalculatorError("expression too complex") from None


def format_result(value: Number) -> str:
    """Ints print as ints. Floats print with up to 12 significant digits."""
    if type(value) is int:
        return str(value)
    return f"{value:.12g}"

"""Safe arithmetic evaluator.

The LLM is never trusted to do arithmetic. It only writes an expression built
from numbers in the book (e.g. "40 + 2.1*70 - 1.5*5"); this module evaluates it
in Python with a whitelist-based AST walker (no eval(), no names except a few
math functions).
"""
import ast
import math
import operator

_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sigmoid": lambda z: 1.0 / (1.0 + math.exp(-z)),
}
_CONSTS = {"e": math.e, "pi": math.pi}


class CalcError(ValueError):
    pass


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalcError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        if node.keywords:
            raise CalcError("keyword arguments not allowed")
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise CalcError(f"unsupported expression element: {ast.dump(node)[:60]}")


def evaluate(expression: str) -> float:
    expr = (
        expression.replace("×", "*").replace("−", "-").replace("÷", "/").replace("^", "**").strip()
    )
    if len(expr) > 300:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"invalid expression: {expression}") from e
    try:
        value = _eval(tree)
    except (ZeroDivisionError, OverflowError, TypeError, ValueError) as e:
        raise CalcError(str(e)) from e
    return float(value)


def fmt(x: float) -> str:
    """Readable number: integers without decimals, others to 4 significant decimals."""
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}"
    return f"{x:,.4f}".rstrip("0").rstrip(".")

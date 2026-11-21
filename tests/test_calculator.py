from pathlib import Path

import pytest

from app.calculator import CalculatorError, format_result, safe_eval


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2+3*4", 14),
        ("(1+2)**3", 27),
        ("-5+2", -3),
        ("+5", 5),
        ("7//2", 3),
        ("7%3", 1),
        ("10/4", 2.5),
        ("2**100", 2**100),
        ("2**-1", 0.5),
        ("1.5*2", 3.0),
    ],
)
def test_valid_expressions(expression, expected):
    result = safe_eval(expression)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "2**101",
        "9**9**9",
        "10**10**10",
        "__import__('os')",
        "a+1",
        "1/0",
        "1//0",
        "1%0",
        "0**-1",
        "open('x')",
        "().__class__",
        "lambda: 1",
        "'a'",
        "b'a'",
        "None",
        "True+1",
        "1j",
        "[1]",
        "(1, 2)",
        "{1: 2}",
        "[x for x in (1,)]",
        "1 if 1 else 2",
        "1 < 2",
        "~1",
        "not 1",
        "1 << 2",
        "(-8)**0.5",
        "1e999",
        "1e308*10",
        "1 +",
        "",
        "   ",
        "x" * 101,
        "1+" * 60 + "1",
        "-(" * 30 + "1" + ")" * 30,
        "-" * 60 + "1",
        "99999999999999**100",
        "1\x00",
    ],
)
def test_bad_expressions_fail_cleanly(expression):
    # Only CalculatorError may come out, never ZeroDivisionError, RecursionError and so on.
    with pytest.raises(CalculatorError):
        safe_eval(expression)


def test_exponent_checked_before_computing():
    with pytest.raises(CalculatorError, match="exponent"):
        safe_eval("9**9**9")


def test_non_string_rejected():
    with pytest.raises(CalculatorError):
        safe_eval(5)  # type: ignore[arg-type]


def test_format_result():
    assert format_result(14) == "14"
    assert format_result(2.5) == "2.5"
    assert format_result(0.1 + 0.2) == "0.3"


def test_no_builtin_eval_or_exec_under_app():
    # Tokens are built by joining pieces so this file does not contain the forbidden calls.
    forbidden = ["ev" + "al(", "ex" + "ec("]
    app_dir = Path(__file__).resolve().parent.parent / "app"
    offenders = []
    for path in app_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            for line in text.splitlines():
                # Names like safe_eval( or _eval_node( are fine: only the bare builtin is banned.
                idx = line.find(token)
                while idx != -1:
                    before = line[idx - 1] if idx > 0 else " "
                    if not (before.isalnum() or before == "_"):
                        offenders.append(f"{path.name}: {line.strip()}")
                    idx = line.find(token, idx + 1)
    # Comments and docstrings that only mention the words are allowed if they are not calls.
    assert offenders == []

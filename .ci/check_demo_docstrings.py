#!/usr/bin/env python3
# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Check that no line in the help texts of the demos starts with an RST role.

cyclopts parses help texts using :func:`docstring_parser.parse` with automatic style
detection. A line at the base indentation of the help text that starts with an RST role
(e.g., ``:math:`` or ``:class:``) is interpreted as a reST field. If there are at least as many
such lines as there are numpydoc parameters, the reST style is chosen and the description gets
cut off in the output of `--help` and in the online documentation.

The help texts checked are the docstrings of functions decorated with ``@app.<...>`` and
string literals passed as ``help`` to ``App(...)``.
"""

import ast
import re
import sys

ROLE_RE = re.compile(r':[\w-]+:')


def help_strings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                _is_app_decorator(d) for d in node.decorator_list):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                yield node.body[0].value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'App':
            for kw in node.keywords:
                if kw.arg != 'help':
                    continue
                value = kw.value.value if isinstance(kw.value, ast.Subscript) else kw.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    yield value


def _is_app_decorator(decorator):
    if isinstance(decorator, ast.Call):
        decorator = decorator.func
    return (isinstance(decorator, ast.Attribute) and isinstance(decorator.value, ast.Name)
            and decorator.value.id == 'app')


def check_string(node):
    lines = node.value.expandtabs().splitlines()
    indents = [len(line) - len(line.lstrip()) for line in lines[1:] if line.strip()]
    margin = min(indents, default=0)
    for i, line in enumerate(lines):
        stripped = line.lstrip() if i == 0 else line[margin:]
        if ROLE_RE.match(stripped):
            yield node.lineno + i, stripped


def main(filenames):
    failed = False
    for filename in filenames:
        with open(filename) as f:
            tree = ast.parse(f.read(), filename=filename)
        for node in help_strings(tree):
            for lineno, line in check_string(node):
                failed = True
                role = ROLE_RE.match(line).group(0)
                print(f'{filename}:{lineno}: help text line starts with RST role {role}: {line}')
    if failed:
        print('\nLines in the help texts of demos must not start with an RST role, since cyclopts might '
              'interpret them as reST fields and cut off the description. Rewrap the affected lines, '
              'e.g., by moving the preceding word to the beginning of the line.')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

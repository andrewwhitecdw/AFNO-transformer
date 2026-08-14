import ast
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
AFNONET = REPO_ROOT / 'classification' / 'afnonet.py'


def test_no_workstation_specific_sys_path():
    source = AFNONET.read_text()
    assert '/home/dcg-adlr-mmardani-source.cosmos1164/afno-transformer' not in source


def test_repo_root_added_to_sys_path():
    tree = ast.parse(AFNONET.read_text())
    found = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ('insert', 'append')
        and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == 'path'
        and isinstance(node.func.value.value, ast.Name) and node.func.value.value.id == 'sys'
        and any(
            isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute)
            and arg.func.attr in ('abspath', 'realpath')
            for arg in node.args[node.func.attr == 'insert':]
        )
        for node in ast.walk(tree)

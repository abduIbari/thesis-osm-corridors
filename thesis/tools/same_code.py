"""Check that a cleanup changed no code: compare Python files before and after, ignoring comments and docstrings.

Each file is parsed into its syntax tree (comments are not part of it), docstrings are removed, and the trees
are compared top-level statement by top-level statement, and the order of those statements too. A file whose trees match behaves the same. Where they
differ, the script names the functions, classes or assignments that changed, so each one can be read by hand.

Run from the repository root, with any Python 3.11+ (standard library only):

    python3 -I thesis/tools/same_code.py BASE [OLD=NEW ...] [--all]

Only .py files: shell scripts (*.sh) are compared by hand with git diff.

BASE is a git revision (e.g. cbc74b8). OLD=NEW maps a file's path at BASE to its path now, for moved files.
Without mappings, every .py file under src/ and thesis/ at BASE is compared with the same path now. --all also
lists the files that are the same. Exit code 1 if any file differs or is missing.
"""
import ast
import subprocess
import sys
from pathlib import Path


def strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove the docstring of the module and of every function and class."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def top_level(source: str) -> dict:
    """Name -> dump of each top-level statement (imports and expressions get a numbered name)."""
    tree = strip_docstrings(ast.parse(source))
    out = {}
    for i, node in enumerate(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            name = "import " + ", ".join(a.name for a in node.names)
        else:
            # Unnamed statements (sys.path inserts, `if __name__ == ...`) are matched by their content, so a
            # statement that only moved up or down the file is not reported as changed.
            name = f"{type(node).__name__}: {ast.unparse(node).splitlines()[0][:70]}"
        while name in out:
            name += "'"
        out[name] = ast.dump(node, include_attributes=False)
    return out


def old_source(base: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{base}:{path}"], capture_output=True, text=True, check=True).stdout


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--all"]
    show_all = "--all" in sys.argv
    if not args:
        print(__doc__)
        return 2
    base, maps = args[0], args[1:]
    if maps:
        pairs = [m.split("=", 1) for m in maps]
    else:
        files = subprocess.run(["git", "ls-tree", "-r", "--name-only", base, "src", "thesis"],
                               capture_output=True, text=True, check=True).stdout.split()
        pairs = [[f, f] for f in files if f.endswith(".py")]
    bad = 0
    for old, new in pairs:
        if not Path(new).exists():
            print(f"MISSING  {old} -> {new}")
            bad += 1
            continue
        a, b = top_level(old_source(base, old)), top_level(Path(new).read_text())
        changed = [k for k in a if k in b and a[k] != b[k]]
        gone = [k for k in a if k not in b]
        added = [k for k in b if k not in a]
        shared = [k for k in a if k in b]
        moved = shared != [k for k in b if k in a]  # same statements, other order (can change behaviour)
        label = old if old == new else f"{old} -> {new}"
        if not (changed or gone or added or moved):
            if show_all:
                print(f"same     {label}")
            continue
        bad += 1
        print(f"DIFFERS  {label}")
        for k in changed:
            print(f"           changed: {k}")
        for k in gone:
            print(f"           removed: {k}")
        for k in added:
            print(f"           added:   {k}")
        if moved:
            print("           order of top-level statements changed")
    print(f"{len(pairs) - bad} of {len(pairs)} files have identical code" + ("" if bad else " (all)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

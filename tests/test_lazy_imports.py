"""Imports inside functions name things that exist.

ruff checks only module-level imports, and an import inside a function fails only when that function runs. Part 1
once halted at its second-to-last stage, after about 18 minutes, because `predicted_scores.main()` imported a constant
another commit had removed. This test reads the source instead of importing it, so it needs no data.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ["fpl_model", "research", "tools"]


def _module_path(module):
    """The .py file (or package __init__.py) for a dotted module name inside the repository, else None."""
    base = ROOT.joinpath(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def _top_level_names(path):
    """Names a module defines or imports at its top level, plus submodules when it is a package."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.If | ast.Try | ast.With):
            # Names bound inside top-level if/try/with blocks still count.
            for sub in ast.walk(node):
                if isinstance(sub, ast.FunctionDef | ast.ClassDef):
                    names.add(sub.name)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    names.add(sub.id)
                elif isinstance(sub, ast.Import | ast.ImportFrom):
                    names.update((a.asname or a.name).split(".")[0] for a in sub.names)
    if path.name == "__init__.py":
        names.update(p.stem for p in path.parent.glob("*.py"))
        names.update(p.name for p in path.parent.iterdir() if (p / "__init__.py").exists())
    return names


def _function_level_imports():
    """(file, line, module, name) for every `from <repo module> import name` inside a function."""
    found = []
    for folder in SOURCE_DIRS:
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for func in ast.walk(tree):
                if not isinstance(func, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                for node in ast.walk(func):
                    if (isinstance(node, ast.ImportFrom) and node.module and node.level == 0
                            and _module_path(node.module) is not None):
                        found.extend((path, node.lineno, node.module, a.name) for a in node.names if a.name != "*")
    return found


def test_function_level_imports_resolve():
    missing = []
    for path, line, module, name in _function_level_imports():
        if name not in _top_level_names(_module_path(module)):
            missing.append(f"{path.relative_to(ROOT).as_posix()}:{line}: {module} has no {name}")
    assert not missing, "\n".join(missing)

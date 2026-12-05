"""Static import checker (standard library only; never imports project modules).

Parses every .py file with ``ast`` and checks that local imports resolve, so the code
can be sanity-checked without installing PyTorch.

Checks:
1. every local module import (``import models.x`` / ``from data.split import ...``) maps to a file;
2. for ``from X import Y``, Y is defined at the top level of X (def/class/assignment/import) or is a submodule;
3. local package directories contain ``__init__.py``;
4. an import that is neither local nor stdlib but shares its name with a .py file in the
   repository is reported as a probably stale import path.
Other third-party packages are listed but not treated as errors.

Usage (from the repository root): ``python3 tools/check_imports.py``; exits with 1 on errors.
"""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Directories to skip: data, weights, logs, VCS
SKIP_DIRS = {"dataset", "weights", "runs", ".git", "__pycache__", ".claude"}


def iter_py_files():
    for path in sorted(ROOT.rglob("*.py")):
        if not SKIP_DIRS.intersection(path.relative_to(ROOT).parts):
            yield path


def module_file(dotted):
    """Resolve a dotted module name to a file in the repository, or None."""
    base = ROOT.joinpath(*dotted.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def top_level_names(path):
    """Names defined at the top level of a module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
    return names


def main():
    py_files = list(iter_py_files())
    # Local top-level names: root .py files plus first-level directories containing .py files
    local_tops = {p.stem for p in ROOT.glob("*.py")}
    local_tops |= {p.relative_to(ROOT).parts[0] for p in py_files if len(p.relative_to(ROOT).parts) > 1}
    # File stems of every .py file, used to detect stale imports
    all_stems = {p.stem for p in py_files}
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)

    errors, third_party = [], set()

    # Check 3: package directories need __init__.py
    for pkg_dir in ("models", "models/modules", "models/baselines", "data", "common"):
        if (ROOT / pkg_dir).is_dir() and not (ROOT / pkg_dir / "__init__.py").is_file():
            errors.append(f"{pkg_dir}/: missing __init__.py")

    for path in py_files:
        rel = path.relative_to(ROOT)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                targets = [(alias.name, None) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative import: convert to an absolute module name
                    pkg_parts = list(rel.parent.parts)
                    pkg_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    mod = ".".join(pkg_parts + ([node.module] if node.module else []))
                else:
                    mod = node.module
                targets = [(mod, [a.name for a in node.names])]
            else:
                continue

            for mod, names in targets:
                top = mod.split(".")[0]
                where = f"{rel}:{node.lineno}"
                if top in local_tops:
                    target = module_file(mod)
                    if target is None:  # check 1
                        errors.append(f"{where}: local module not found: {mod}")
                        continue
                    if names:  # check 2
                        defined = top_level_names(target)
                        for name in names:
                            if name == "*" or name in defined or module_file(f"{mod}.{name}"):
                                continue
                            errors.append(f"{where}: {name} is not defined in {mod}")
                elif top in stdlib:
                    continue
                elif top in all_stems:  # check 4
                    errors.append(f"{where}: '{mod}' matches a file name in the repository; probably a stale import path")
                else:
                    third_party.add(top)

    print(f"Checked {len(py_files)} .py files")
    print("Third-party packages: " + ", ".join(sorted(third_party)))
    if errors:
        print(f"\nFound {len(errors)} problem(s):")
        for err in errors:
            print("  " + err)
        return 1
    print("All local imports resolve.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

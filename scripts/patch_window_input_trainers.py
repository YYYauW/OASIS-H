#!/usr/bin/env python3
"""Give train_ppo.py / train_qmix.py / train_dqn.py the --visibility-window-input switch.

train_oasis.py already has it.  This script copies its exact argparse definition and
its EnvConfig keyword into the other trainers, so the baselines can be trained with
the same access-window input as OASIS-H.  Nothing else in the trainers changes.

    python scripts/patch_window_input_trainers.py            # show the diff only
    python scripts/patch_window_input_trainers.py --apply    # write (backup: <file>.bak_window_input)
"""
from __future__ import annotations

import argparse
import ast
import difflib
import sys
from pathlib import Path

FLAG = "--visibility-window-input"
FIELD = "visibility_window_input"


def find_add_argument(tree: ast.AST, flag: str) -> ast.Call | None:
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument" and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == flag):
            return node
    return None


def find_env_config_call(tree: ast.AST) -> tuple[ast.FunctionDef, ast.Call] | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "make_config":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and getattr(inner.func, "id", None) == "EnvConfig":
                    return node, inner
    return None


def reindent(segment: str, old: int, new: int) -> list[str]:
    lines = segment.splitlines()
    out = [" " * new + lines[0].lstrip()]
    for line in lines[1:]:
        stripped = line[old:] if line[:old].strip() == "" else line.lstrip()
        out.append(" " * new + stripped if stripped.strip() else "")
    return out


def source_definitions(source_path: Path) -> tuple[str, int, str, str]:
    text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    call = find_add_argument(tree, FLAG)
    if call is None:
        raise SystemExit(f"{source_path} has no {FLAG} argument to copy")
    segment = ast.get_source_segment(text, call)
    receiver = call.func.value.id if isinstance(call.func.value, ast.Name) else "parser"
    found = find_env_config_call(tree)
    if found is None:
        raise SystemExit(f"{source_path}: make_config/EnvConfig(...) not found")
    func, env_call = found
    keyword = next((k for k in env_call.keywords if k.arg == FIELD), None)
    if keyword is None:
        raise SystemExit(f"{source_path}: EnvConfig(...) in make_config does not set {FIELD}")
    value = ast.get_source_segment(text, keyword.value)
    param = func.args.args[0].arg if func.args.args else "args"
    if value.startswith(param + "."):
        value = value[len(param) + 1:]
    return segment, call.col_offset, receiver, value


def patch(target: Path, definitions) -> tuple[str, str] | None:
    segment, source_col, source_receiver, value_attr = definitions
    text = target.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)

    found = find_env_config_call(tree)
    if found is None or not found[1].keywords:
        raise SystemExit(f"{target}: make_config/EnvConfig(...) with keyword arguments not found")
    func, env_call = found
    param = func.args.args[0].arg if func.args.args else "args"
    last = env_call.keywords[-1]
    need_flag = find_add_argument(tree, FLAG) is None
    need_keyword = not any(k.arg == FIELD for k in env_call.keywords)
    if not need_flag and not need_keyword:
        return None

    anchor = find_add_argument(tree, "--satellites")
    if anchor is None:
        raise SystemExit(f"{target}: no --satellites argument to anchor the new flag")
    receiver = anchor.func.value.id if isinstance(anchor.func.value, ast.Name) else "parser"
    statement_end = anchor.end_lineno
    for node in ast.walk(tree):  # end of the statement that contains the --satellites call
        if isinstance(node, ast.Expr) and node.value is anchor:
            statement_end = node.end_lineno

    flag_lines = reindent(segment, source_col, anchor.col_offset)
    if receiver != source_receiver:
        flag_lines[0] = flag_lines[0].replace(source_receiver + ".", receiver + ".", 1)

    insertions = []  # (after_line_index, [lines]) applied bottom-up
    if need_flag:
        insertions.append((statement_end, [line + "\n" for line in flag_lines]))
    if need_keyword:
        end_line = last.value.end_lineno
        end_col = last.value.end_col_offset
        tail = lines[end_line - 1][end_col:]
        if not tail.lstrip().startswith(","):
            lines[end_line - 1] = lines[end_line - 1][:end_col] + "," + lines[end_line - 1][end_col:]
        insertions.append((end_line, [" " * last.col_offset + f"{FIELD}={param}.{value_attr},\n"]))
    for after, new in sorted(insertions, key=lambda item: item[0], reverse=True):
        lines[after:after] = new
    patched = "".join(lines)

    new_tree = ast.parse(patched)
    if find_add_argument(new_tree, FLAG) is None:
        raise SystemExit(f"{target}: patch check failed (flag missing)")
    new_call = find_env_config_call(new_tree)[1]
    if not any(k.arg == FIELD for k in new_call.keywords):
        raise SystemExit(f"{target}: patch check failed (EnvConfig keyword missing)")
    return text, patched


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scripts-dir", type=Path, default=here)
    parser.add_argument("--source", default="train_oasis.py")
    parser.add_argument("--targets", default="train_ppo.py,train_qmix.py,train_dqn.py")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    definitions = source_definitions(args.scripts_dir / args.source)
    print(f"copying from {args.source}:\n{definitions[0]}\n  EnvConfig keyword: {FIELD}=args.{definitions[3]}\n")
    changed = 0
    for name in [n.strip() for n in args.targets.split(",") if n.strip()]:
        target = args.scripts_dir / name
        result = patch(target, definitions)
        if result is None:
            print(f"{name}: already has {FLAG} and EnvConfig({FIELD}=...), unchanged")
            continue
        old, new = result
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                                   fromfile=f"a/{name}", tofile=f"b/{name}"))
        if args.apply:
            backup = target.with_name(target.name + ".bak_window_input")
            if not backup.exists():
                backup.write_text(old, encoding="utf-8")
            target.write_text(new, encoding="utf-8")
            print(f"{name}: patched (backup {backup.name})\n")
        changed += 1
    if changed and not args.apply:
        print("\nDiff only. Re-run with --apply to write the files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

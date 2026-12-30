"""SKILL.md 符合 Agent Skills 规范，文档和命令保持一致。"""
import re

import run
from conftest import SKILL
from skills_ref import validate

COMMANDS = run.build_parser()._subparsers._group_actions[0].choices
OPTIONS = {o for name in ("inspect", "train", "predict") for a in COMMANDS[name]._actions for o in a.option_strings}


def test_follows_the_specification():
    assert validate(SKILL) == []


def test_linked_files_exist():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", text)
    assert {"references/commands.md", "references/data-prep.md"} <= set(links) and all((SKILL / link).is_file() for link in links)


def test_documented_options_match_the_program():
    text = (SKILL / "references/commands.md").read_text(encoding="utf-8")
    mentioned = set(re.findall(r"(--[a-z][a-z-]+)", text))
    assert mentioned <= OPTIONS
    assert OPTIONS - mentioned == {"-h", "--help", "--seed", "--jobs"}
    assert {"--run", "--trust-model", "--confirm-scale"} <= mentioned

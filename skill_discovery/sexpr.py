"""
S-Expression parser, serializer, and tree manipulation.

Grammar:
    <sexpr>  ::= <atom> | (<tag> <sexpr>*)
    <atom>   ::= <string> | <number> | <boolean> | <symbol>
    <tag>    ::= <symbol>
    <symbol> ::= alphanumeric + hyphens, no spaces
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Union


# ---------------------------------------------------------------------------
# AST types
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Symbol:
    """An unquoted identifier like `opus-planner` or `high`."""
    name: str

    def __repr__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Symbol):
            return self.name == other.name
        if isinstance(other, str):
            return self.name == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.name)


Atom = Union[str, int, float, bool, Symbol]


@dataclass
class SExpr:
    """A tagged S-expression node: (tag child1 child2 ...)."""
    tag: str
    children: list[Union[Atom, "SExpr"]] = field(default_factory=list)

    # ---- tree query helpers ------------------------------------------------

    def find(self, tag: str) -> "SExpr | None":
        """Find first direct child with the given tag."""
        for c in self.children:
            if isinstance(c, SExpr) and c.tag == tag:
                return c
        return None

    def find_deep(self, tag: str) -> "SExpr | None":
        """Recursively find first descendant with the given tag."""
        for c in self.children:
            if isinstance(c, SExpr):
                if c.tag == tag:
                    return c
                hit = c.find_deep(tag)
                if hit is not None:
                    return hit
        return None

    def find_all(self, tag: str) -> list["SExpr"]:
        """Find all direct children with the given tag."""
        return [c for c in self.children if isinstance(c, SExpr) and c.tag == tag]

    def find_all_deep(self, tag: str) -> list["SExpr"]:
        """Recursively find all descendants with the given tag."""
        out: list[SExpr] = []
        for c in self.children:
            if isinstance(c, SExpr):
                if c.tag == tag:
                    out.append(c)
                out.extend(c.find_all_deep(tag))
        return out

    def atom_value(self) -> Atom | None:
        """If node has a single atom child, return it."""
        if len(self.children) == 1 and not isinstance(self.children[0], SExpr):
            return self.children[0]
        return None

    def atom_values(self) -> list[Atom]:
        """Return all direct atom children."""
        return [c for c in self.children if not isinstance(c, SExpr)]

    def symbol_values(self) -> list[str]:
        """Return names of all direct Symbol children."""
        return [c.name for c in self.children if isinstance(c, Symbol)]

    # ---- tree manipulation -------------------------------------------------

    def graft(self, path: str, node: "SExpr") -> "SExpr":
        """
        Insert `node` as a child at the dotted path.
        Example: expr.graft("instruction.analyze-task-type", new_child)
        """
        parts = path.split(".")
        target = self
        for part in parts:
            found = target.find(part)
            if found is None:
                new = SExpr(tag=part)
                target.children.append(new)
                target = new
            else:
                target = found
        target.children.append(node)
        return self

    def strip(self, keep: set[str] | None = None, drop: set[str] | None = None) -> "SExpr":
        """Return a copy keeping only specified tags or dropping specified tags."""
        new_children = []
        for c in self.children:
            if isinstance(c, SExpr):
                if drop and c.tag in drop:
                    continue
                if keep and c.tag not in keep:
                    continue
                new_children.append(c)
            else:
                new_children.append(c)
        return SExpr(tag=self.tag, children=new_children)

    def merge(self, other: "SExpr") -> "SExpr":
        """Merge children of `other` into this node (union by tag)."""
        existing_tags = {c.tag for c in self.children if isinstance(c, SExpr)}
        for c in other.children:
            if isinstance(c, SExpr) and c.tag not in existing_tags:
                self.children.append(c)
        return self

    def __repr__(self) -> str:
        return serialize(self)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
      \s*(?:
        (?P<OPEN>\()
      | (?P<CLOSE>\))
      | (?P<STRING>"(?:[^"\\]|\\.)*")
      | (?P<NUMBER>-?(?:\d+\.\d*|\.\d+|\d+)(?![a-zA-Z\-]))
      | (?P<BOOL>true|false)(?![a-zA-Z\-])
      | (?P<SYMBOL>[a-zA-Z_][a-zA-Z0-9_\-*+./?!]*)
      )
    """,
    re.VERBOSE,
)


class ParseError(Exception):
    pass


def _tokenize(text: str):
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            # skip whitespace
            if text[pos].isspace():
                pos += 1
                continue
            raise ParseError(f"Unexpected character at position {pos}: {text[pos:pos+20]!r}")
        kind = m.lastgroup
        value = m.group()
        pos = m.end()
        yield kind, value.strip()


def parse(text: str) -> SExpr | Atom:
    """Parse an S-expression string into an AST."""
    tokens = list(_tokenize(text))
    if not tokens:
        raise ParseError("Empty input")
    result, idx = _parse_expr(tokens, 0)
    return result


def parse_multi(text: str) -> list[SExpr | Atom]:
    """Parse multiple top-level S-expressions."""
    tokens = list(_tokenize(text))
    results = []
    idx = 0
    while idx < len(tokens):
        result, idx = _parse_expr(tokens, idx)
        results.append(result)
    return results


def _parse_expr(tokens: list, idx: int) -> tuple[SExpr | Atom, int]:
    if idx >= len(tokens):
        raise ParseError("Unexpected end of input")

    kind, value = tokens[idx]

    if kind == "OPEN":
        idx += 1
        if idx >= len(tokens):
            raise ParseError("Expected tag after '('")

        tag_kind, tag_value = tokens[idx]
        if tag_kind != "SYMBOL":
            raise ParseError(f"Expected symbol as tag, got {tag_kind}: {tag_value}")
        tag = tag_value
        idx += 1

        children: list[SExpr | Atom] = []
        while idx < len(tokens):
            if tokens[idx][0] == "CLOSE":
                idx += 1
                return SExpr(tag=tag, children=children), idx
            child, idx = _parse_expr(tokens, idx)
            children.append(child)

        raise ParseError("Unclosed parenthesis")

    if kind == "CLOSE":
        raise ParseError("Unexpected ')'")

    idx += 1
    return _parse_atom(kind, value), idx


def _parse_atom(kind: str, value: str) -> Atom:
    if kind == "STRING":
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if kind == "NUMBER":
        return float(value) if "." in value else int(value)
    if kind == "BOOL":
        return value == "true"
    if kind == "SYMBOL":
        return Symbol(value)
    raise ParseError(f"Unknown token kind: {kind}")


# ---------------------------------------------------------------------------
# Serializer
# ---------------------------------------------------------------------------

def serialize(node: SExpr | Atom, indent: int = 0, compact: bool = False) -> str:
    """Serialize an AST back to S-expression text."""
    if isinstance(node, SExpr):
        return _serialize_sexpr(node, indent, compact)
    return _serialize_atom(node)


def _serialize_atom(atom: Atom) -> str:
    if isinstance(atom, bool):
        return "true" if atom else "false"
    if isinstance(atom, str):
        escaped = atom.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(atom, (int, float)):
        return str(atom)
    if isinstance(atom, Symbol):
        return atom.name
    raise TypeError(f"Cannot serialize: {type(atom)}")


def _serialize_sexpr(node: SExpr, indent: int, compact: bool) -> str:
    if not node.children:
        return f"({node.tag})"

    # For simple nodes with a single atom child, keep inline
    if len(node.children) == 1 and not isinstance(node.children[0], SExpr):
        return f"({node.tag} {_serialize_atom(node.children[0])})"

    # For compact mode or all-atom children, inline
    if compact or all(not isinstance(c, SExpr) for c in node.children):
        parts = " ".join(
            serialize(c, indent, compact) for c in node.children
        )
        line = f"({node.tag} {parts})"
        if len(line) <= 80 or compact:
            return line

    # Multi-line formatting
    inner_indent = indent + 2
    prefix = " " * inner_indent
    parts = []
    for c in node.children:
        parts.append(prefix + serialize(c, inner_indent, compact))
    body = "\n".join(parts)
    return f"({node.tag}\n{body})"


# ---------------------------------------------------------------------------
# Helpers for building common envelopes
# ---------------------------------------------------------------------------

def make_prompt_envelope(
    agent: str,
    phase: str,
    thinking: bool,
    plan: bool,
    context: SExpr,
    instruction: SExpr,
    output_spec: SExpr,
    prompt_id: str | None = None,
) -> SExpr:
    """Build a (prompt-envelope ...) node per the protocol."""
    return SExpr("prompt-envelope", [
        SExpr("id", [prompt_id or str(uuid.uuid4())]),
        SExpr("agent", [Symbol(agent)]),
        SExpr("phase", [Symbol(phase)]),
        SExpr("thinking", [thinking]),
        SExpr("plan", [plan]),
        context,
        instruction,
        output_spec,
    ])


def make_response_envelope(
    prompt_id: str,
    agent: str,
    status: str,
    payload: SExpr,
    confidence: float,
    trace: SExpr | None = None,
    response_id: str | None = None,
) -> SExpr:
    """Build a (response-envelope ...) node per the protocol."""
    children = [
        SExpr("id", [response_id or str(uuid.uuid4())]),
        SExpr("prompt-id", [prompt_id]),
        SExpr("agent", [Symbol(agent)]),
        SExpr("status", [Symbol(status)]),
        payload,
        SExpr("confidence", [confidence]),
    ]
    if trace:
        children.append(trace)
    return SExpr("response-envelope", children)

"""Tests for the S-expression parser, serializer, and tree operations."""

import pytest
from skill_discovery.sexpr import (
    parse, serialize, SExpr, Symbol,
    make_prompt_envelope, make_response_envelope,
)


class TestParser:
    def test_simple_atom_symbol(self):
        result = parse("hello")
        assert isinstance(result, Symbol)
        assert result.name == "hello"

    def test_simple_atom_string(self):
        result = parse('"hello world"')
        assert result == "hello world"

    def test_simple_atom_int(self):
        result = parse("42")
        assert result == 42

    def test_simple_atom_float(self):
        result = parse("3.14")
        assert result == 3.14

    def test_simple_atom_bool(self):
        assert parse("true") is True
        assert parse("false") is False

    def test_simple_node(self):
        result = parse("(tag)")
        assert isinstance(result, SExpr)
        assert result.tag == "tag"
        assert result.children == []

    def test_node_with_atom_children(self):
        result = parse('(name "Alice" 42 true)')
        assert result.tag == "name"
        assert result.children == ["Alice", 42, True]

    def test_nested_nodes(self):
        result = parse("(a (b (c 1)))")
        assert result.tag == "a"
        b = result.children[0]
        assert isinstance(b, SExpr)
        assert b.tag == "b"
        c = b.children[0]
        assert isinstance(c, SExpr)
        assert c.tag == "c"
        assert c.children == [1]

    def test_prompt_envelope(self):
        text = """
        (prompt-envelope
          (id "plan-001")
          (agent opus-planner)
          (phase planning)
          (thinking true)
          (plan false))
        """
        result = parse(text)
        assert result.tag == "prompt-envelope"
        assert result.find("id").children[0] == "plan-001"
        assert result.find("agent").children[0] == Symbol("opus-planner")
        assert result.find("thinking").children[0] is True
        assert result.find("plan").children[0] is False

    def test_symbol_with_hyphens(self):
        result = parse("(skill error-handling)")
        assert result.tag == "skill"
        assert result.children[0] == Symbol("error-handling")


class TestSerializer:
    def test_roundtrip_simple(self):
        original = "(tag 42)"
        result = parse(original)
        assert serialize(result) == "(tag 42)"

    def test_roundtrip_nested(self):
        original = '(a (b "hello") (c true))'
        result = parse(original)
        text = serialize(result, compact=True)
        reparsed = parse(text)
        assert reparsed.tag == "a"

    def test_serialize_empty_node(self):
        node = SExpr("empty")
        assert serialize(node) == "(empty)"


class TestTreeOperations:
    def test_find(self):
        tree = parse("(root (a 1) (b 2) (c 3))")
        assert tree.find("b").children[0] == 2
        assert tree.find("x") is None

    def test_find_deep(self):
        tree = parse("(root (a (b (target 42))))")
        result = tree.find_deep("target")
        assert result is not None
        assert result.children[0] == 42

    def test_find_all(self):
        tree = parse("(root (item 1) (item 2) (item 3))")
        items = tree.find_all("item")
        assert len(items) == 3

    def test_atom_value(self):
        tree = parse("(name 42)")
        assert tree.atom_value() == 42

    def test_graft(self):
        tree = parse("(instruction (analyze-task-type (identify-required-skills)))")
        tree.graft(
            "instruction.analyze-task-type",
            SExpr("exclude-skills", [Symbol("deprecated-proc-format")]),
        )
        target = tree.find_deep("exclude-skills")
        assert target is not None
        assert target.children[0] == Symbol("deprecated-proc-format")

    def test_strip_keep(self):
        tree = parse("(envelope (payload 1) (trace 2) (id 3))")
        stripped = tree.strip(keep={"payload", "id"})
        assert stripped.find("payload") is not None
        assert stripped.find("id") is not None
        assert stripped.find("trace") is None

    def test_strip_drop(self):
        tree = parse("(envelope (payload 1) (trace 2) (id 3))")
        stripped = tree.strip(drop={"trace"})
        assert stripped.find("payload") is not None
        assert stripped.find("trace") is None

    def test_merge(self):
        a = parse("(root (x 1) (y 2))")
        b = parse("(root (y 99) (z 3))")
        a.merge(b)
        assert a.find("x") is not None
        assert a.find("y") is not None
        assert a.find("z") is not None
        # y keeps original value (merge doesn't overwrite)
        assert a.find("y").children[0] == 2


class TestEnvelopeBuilders:
    def test_make_prompt_envelope(self):
        env = make_prompt_envelope(
            agent="opus-planner",
            phase="planning",
            thinking=True,
            plan=False,
            context=SExpr("context", [SExpr("task-type", [Symbol("test")])]),
            instruction=SExpr("instruction", []),
            output_spec=SExpr("output-spec", []),
            prompt_id="test-001",
        )
        assert env.tag == "prompt-envelope"
        assert env.find("id").children[0] == "test-001"
        assert env.find("agent").children[0] == Symbol("opus-planner")
        assert env.find("thinking").children[0] is True
        assert env.find("plan").children[0] is False

    def test_make_response_envelope(self):
        env = make_response_envelope(
            prompt_id="test-001",
            agent="opus-planner",
            status="ok",
            payload=SExpr("result", [42]),
            confidence=0.85,
            response_id="resp-001",
        )
        assert env.tag == "response-envelope"
        assert env.find("prompt-id").children[0] == "test-001"
        assert env.find("confidence").children[0] == 0.85

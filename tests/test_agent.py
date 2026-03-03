"""Tests for the agent pipeline components."""

import json

import pytest

from src.agent.nodes import _parse_json
from src.agent.edges import should_generate_or_rewrite, should_return_or_regenerate
from src.config.settings import AppSettings


class TestParseJson:
    def test_valid_json(self):
        assert _parse_json('{"key": "value"}') == {"key": "value"}

    def test_json_in_markdown(self):
        text = '```json\n{"search_mode": "vector"}\n```'
        assert _parse_json(text) == {"search_mode": "vector"}

    def test_json_with_surrounding_text(self):
        text = 'Here is the result: {"relevant": true} based on analysis.'
        assert _parse_json(text) == {"relevant": True}

    def test_invalid_json_returns_empty(self):
        assert _parse_json("not json at all") == {}

    def test_empty_string(self):
        assert _parse_json("") == {}


class TestEdges:
    def test_generate_when_relevant(self):
        settings = AppSettings()
        state = {"documents_relevant": True, "retrieval_attempts": 1}
        assert should_generate_or_rewrite(state, settings) == "generate"

    def test_rewrite_when_not_relevant(self):
        settings = AppSettings()
        state = {"documents_relevant": False, "retrieval_attempts": 1}
        assert should_generate_or_rewrite(state, settings) == "rewrite"

    def test_generate_after_max_retries(self):
        settings = AppSettings()
        state = {"documents_relevant": False, "retrieval_attempts": 3}
        assert should_generate_or_rewrite(state, settings) == "generate"

    def test_end_when_grounded(self):
        settings = AppSettings()
        state = {"answer_grounded": True}
        assert should_return_or_regenerate(state, settings) == "end"

    def test_regenerate_when_hallucinated(self):
        settings = AppSettings()
        state = {"answer_grounded": False}
        assert should_return_or_regenerate(state, settings) == "regenerate"

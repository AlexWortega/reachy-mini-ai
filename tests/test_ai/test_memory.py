"""Tests for memory module."""

import pytest

from reachy_mini_ai.memory import MemoryStore


@pytest.fixture
def memory(config):
    store = MemoryStore(config)
    store.start()
    yield store
    store.stop()


def test_store_and_retrieve(memory):
    memory.store_fact("alice", "Любит кофе")
    facts = memory.get_facts_about("alice")
    assert len(facts) == 1
    assert facts[0].fact == "Любит кофе"
    assert facts[0].subject == "alice"


def test_store_multiple_facts(memory):
    memory.store_fact("bob", "Программист")
    memory.store_fact("bob", "Живёт в Москве")
    memory.store_fact("bob", "Любит собак")
    facts = memory.get_facts_about("bob")
    assert len(facts) == 3


def test_search_facts(memory):
    memory.store_fact("alice", "Любит кофе по утрам")
    memory.store_fact("bob", "Пьёт чай вечером")
    memory.store_fact("alice", "Работает дизайнером")

    results = memory.search_facts("кофе")
    assert len(results) >= 1
    assert any("кофе" in f.fact for f in results)


def test_search_empty_query(memory):
    memory.store_fact("alice", "Факт")
    results = memory.search_facts("")
    assert results == []


def test_get_recent_facts(memory):
    memory.store_fact("a", "fact1")
    memory.store_fact("b", "fact2")
    memory.store_fact("c", "fact3")
    recent = memory.get_recent_facts(limit=2)
    assert len(recent) == 2
    assert recent[0].fact == "fact3"  # Most recent first


def test_delete_fact(memory):
    fact_id = memory.store_fact("test", "to delete")
    assert memory.count_facts() == 1
    memory.delete_fact(fact_id)
    assert memory.count_facts() == 0


def test_count_facts(memory):
    assert memory.count_facts() == 0
    memory.store_fact("a", "1")
    memory.store_fact("b", "2")
    assert memory.count_facts() == 2


def test_case_insensitive_subject(memory):
    memory.store_fact("Alice", "Fact about Alice")
    # Subject is lowered on store, so "ALICE" -> "alice" and matches
    facts = memory.get_facts_about("ALICE")
    assert len(facts) == 1
    facts = memory.get_facts_about("alice")
    assert len(facts) == 1

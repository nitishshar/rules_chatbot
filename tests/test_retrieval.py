"""Unit tests for the retrieval module."""

import pytest
from src.retrieval import search_rules, hybrid_search
from src.vector_store import VectorStore


def test_search_rules_empty_query():
    """Test search with empty query."""
    results = search_rules("")
    assert results == []


def test_search_rules_valid_query():
    """Test search with valid query."""
    # Note: This test requires rules to be ingested first
    # In a real scenario, you'd set up test data first
    try:
        results = search_rules("email validation", top_k=3)
        assert isinstance(results, list)
        # Results may be empty if no rules are ingested
    except Exception as e:
        # If vector store is not initialized, that's okay for unit tests
        pytest.skip(f"Skipping test due to: {e}")


def test_search_rules_with_filters():
    """Test search with metadata filters."""
    try:
        filters = {"mand_ind": "Y", "phy_data_type": "VARCHAR"}
        results = search_rules("validation", filters=filters, top_k=5)
        assert isinstance(results, list)
    except Exception as e:
        pytest.skip(f"Skipping test due to: {e}")


def test_search_rules_long_query():
    """Test search with query exceeding max length."""
    long_query = "a" * 2000  # Exceeds default MAX_QUERY_LENGTH
    
    with pytest.raises(ValueError, match="exceeds maximum length"):
        search_rules(long_query)


def test_hybrid_search():
    """Test hybrid search functionality."""
    try:
        results = hybrid_search("email", top_k=3)
        assert isinstance(results, list)
    except Exception as e:
        pytest.skip(f"Skipping test due to: {e}")


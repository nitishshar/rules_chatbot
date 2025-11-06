"""Unit tests for the ingestion module."""

import pytest
from src.ingestion import ingest_rules, validate_rule, get_ingestion_stats
from src.data_models import Rule
from src.vector_store import VectorStore


def test_validate_rule_valid():
    """Test validation of a valid rule."""
    rule_dict = {
        "rule_name": "Test Rule",
        "rule_text": "This is a test rule",
        "applicable_versions": ["v1"],
        "mand_ind": "Y",
        "phy_data_type": "VARCHAR",
        "response": {"sql": "SELECT * FROM test"}
    }
    
    is_valid, error = validate_rule(rule_dict)
    assert is_valid is True
    assert error is None


def test_validate_rule_invalid():
    """Test validation of an invalid rule."""
    rule_dict = {
        "rule_name": "",  # Invalid: empty name
        "rule_text": "This is a test rule",
        "applicable_versions": ["v1"],
        "mand_ind": "Y",
        "phy_data_type": "VARCHAR",
        "response": {"sql": "SELECT * FROM test"}
    }
    
    is_valid, error = validate_rule(rule_dict)
    assert is_valid is False
    assert error is not None


def test_validate_rule_missing_required():
    """Test validation with missing required field."""
    rule_dict = {
        "rule_name": "Test Rule",
        # Missing required fields
    }
    
    is_valid, error = validate_rule(rule_dict)
    assert is_valid is False
    assert error is not None


def test_ingest_rules_empty_list():
    """Test ingestion with empty list."""
    result = ingest_rules([])
    assert result["total"] == 0
    assert result["success_count"] == 0
    assert result["failure_count"] == 0


def test_ingest_rules_valid():
    """Test ingestion of valid rules."""
    rules = [
        {
            "rule_name": "Test Rule 1",
            "rule_text": "This is test rule 1",
            "applicable_versions": ["v1"],
            "mand_ind": "Y",
            "phy_data_type": "VARCHAR",
            "response": {"sql": "SELECT * FROM test1"}
        },
        {
            "rule_name": "Test Rule 2",
            "rule_text": "This is test rule 2",
            "applicable_versions": ["v2"],
            "mand_ind": "N",
            "phy_data_type": "INTEGER",
            "response": {"sql": "SELECT * FROM test2"}
        }
    ]
    
    result = ingest_rules(rules)
    assert result["total"] == 2
    assert result["success_count"] == 2
    assert result["failure_count"] == 0


def test_ingest_rules_with_duplicates():
    """Test ingestion with duplicate rule names."""
    rules = [
        {
            "rule_name": "Duplicate Rule",
            "rule_text": "First instance",
            "applicable_versions": ["v1"],
            "mand_ind": "Y",
            "phy_data_type": "VARCHAR",
            "response": {"sql": "SELECT 1"}
        },
        {
            "rule_name": "Duplicate Rule",  # Duplicate
            "rule_text": "Second instance",
            "applicable_versions": ["v1"],
            "mand_ind": "Y",
            "phy_data_type": "VARCHAR",
            "response": {"sql": "SELECT 2"}
        }
    ]
    
    result = ingest_rules(rules)
    assert result["total"] == 2
    assert result["duplicate_count"] == 1
    assert result["success_count"] == 1


def test_ingest_rules_mixed_valid_invalid():
    """Test ingestion with mix of valid and invalid rules."""
    rules = [
        {
            "rule_name": "Valid Rule",
            "rule_text": "This is valid",
            "applicable_versions": ["v1"],
            "mand_ind": "Y",
            "phy_data_type": "VARCHAR",
            "response": {"sql": "SELECT * FROM valid"}
        },
        {
            "rule_name": "",  # Invalid
            "rule_text": "This is invalid",
            "applicable_versions": ["v1"],
            "mand_ind": "Y",
            "phy_data_type": "VARCHAR",
            "response": {"sql": "SELECT * FROM invalid"}
        }
    ]
    
    result = ingest_rules(rules)
    assert result["total"] == 2
    assert result["success_count"] == 1
    assert result["failure_count"] == 1


def test_get_ingestion_stats():
    """Test getting ingestion statistics."""
    stats = get_ingestion_stats()
    assert isinstance(stats, dict)
    assert "count" in stats or "error" in stats


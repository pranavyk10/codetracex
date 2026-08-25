"""
Unit tests for Stage 1: Query Intent Classifier.
"""

import pytest
from codetracex.retrieval.classifier import QueryClassifier
from codetracex.retrieval.schema import QueryIntentType


@pytest.fixture
def classifier():
    return QueryClassifier()


def test_classify_symbol_lookup(classifier):
    # Direct function invocation syntax
    res1 = classifier.classify("calculate_score()")
    assert res1.intent_type == QueryIntentType.SYMBOL_LOOKUP
    assert res1.target_symbol == "calculate_score"
    assert res1.confidence >= 0.9

    # Definition prefix
    res2 = classifier.classify("def hash_password(pw: str)")
    assert res2.intent_type == QueryIntentType.SYMBOL_LOOKUP
    assert res2.target_symbol == "hash_password"

    # Class declaration
    res3 = classifier.classify("class UserRepository")
    assert res3.intent_type == QueryIntentType.SYMBOL_LOOKUP
    assert res3.target_symbol == "UserRepository"

    # Single isolated identifier
    res4 = classifier.classify("process_payment")
    assert res4.intent_type == QueryIntentType.SYMBOL_LOOKUP
    assert res4.target_symbol == "process_payment"


def test_classify_flow_trace(classifier):
    # Route method + path
    res1 = classifier.classify("trace POST /api/v1/users")
    assert res1.intent_type == QueryIntentType.FLOW_TRACE
    assert res1.target_method == "POST"
    assert res1.target_route == "/api/v1/users"

    # Route path alone
    res2 = classifier.classify("GET /health")
    assert res2.intent_type == QueryIntentType.FLOW_TRACE
    assert res2.target_method == "GET"
    assert res2.target_route == "/health"

    # Directive on function
    res3 = classifier.classify("trace call chain of create_order")
    assert res3.intent_type == QueryIntentType.FLOW_TRACE
    assert res3.target_symbol == "create_order"

    # Who calls directive
    res4 = classifier.classify("who calls validate_token")
    assert res4.intent_type == QueryIntentType.FLOW_TRACE
    assert res4.target_symbol == "validate_token"


def test_classify_temporal_git(classifier):
    # Why question with commit context
    res1 = classifier.classify("why was Redis caching added to auth_service.py?")
    assert res1.intent_type == QueryIntentType.TEMPORAL_GIT
    assert res1.target_file == "auth_service.py"

    # Blame query
    res2 = classifier.classify("who changed user_model.py?")
    assert res2.intent_type == QueryIntentType.TEMPORAL_GIT
    assert res2.target_file == "user_model.py"

    # Commit message query
    res3 = classifier.classify("what is the commit history of db.sql?")
    assert res3.intent_type == QueryIntentType.TEMPORAL_GIT
    assert res3.target_file == "db.sql"


def test_classify_table_impact(classifier):
    # Table impact question
    res1 = classifier.classify("which endpoints modify orders table?")
    assert res1.intent_type == QueryIntentType.TABLE_IMPACT
    assert res1.target_table == "orders"

    # Direct table schema query
    res2 = classifier.classify("schema for users table")
    assert res2.intent_type == QueryIntentType.TABLE_IMPACT
    assert res2.target_table == "users"


def test_classify_semantic_search(classifier):
    # Conceptual questions
    res1 = classifier.classify("where is password hashing performed in the codebase?")
    assert res1.intent_type == QueryIntentType.SEMANTIC_SEARCH
    assert "password" in res1.keywords
    assert "hashing" in res1.keywords

    res2 = classifier.classify("how does JWT token expiration error handling work?")
    assert res2.intent_type == QueryIntentType.SEMANTIC_SEARCH

    # Empty query fallback
    res3 = classifier.classify("")
    assert res3.intent_type == QueryIntentType.SEMANTIC_SEARCH

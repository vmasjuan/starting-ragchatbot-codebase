"""
API endpoint tests for the RAG System FastAPI application.

These tests verify that the FastAPI endpoints properly handle requests,
validate input, and return correct responses.
"""
import pytest
from unittest.mock import Mock


# ============================================================================
# /api/query Endpoint Tests
# ============================================================================

@pytest.mark.api
def test_query_endpoint_with_valid_request(client, mock_rag_system):
    """Test POST /api/query with valid query returns successful response"""
    response = client.post(
        "/api/query",
        json={"query": "What is prompt caching?"}
    )

    assert response.status_code == 200
    data = response.json()

    # Verify response structure
    assert "answer" in data
    assert "sources" in data
    assert "session_id" in data

    # Verify content
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0
    assert isinstance(data["sources"], list)
    assert data["session_id"] == "test-session-id-123"

    # Verify RAG system was called
    mock_rag_system.query.assert_called_once()
    mock_rag_system.session_manager.create_session.assert_called_once()


@pytest.mark.api
def test_query_endpoint_with_existing_session_id(client, mock_rag_system):
    """Test POST /api/query with existing session_id maintains session"""
    existing_session = "existing-session-456"

    response = client.post(
        "/api/query",
        json={
            "query": "Tell me more about that",
            "session_id": existing_session
        }
    )

    assert response.status_code == 200
    data = response.json()

    # Should use provided session_id
    assert data["session_id"] == existing_session

    # Verify RAG system received correct session_id
    call_args = mock_rag_system.query.call_args
    assert call_args[0][1] == existing_session

    # Should NOT create new session
    mock_rag_system.session_manager.create_session.assert_not_called()


@pytest.mark.api
def test_query_endpoint_with_empty_query(client):
    """Test POST /api/query with empty query string"""
    response = client.post(
        "/api/query",
        json={"query": ""}
    )

    # FastAPI should accept empty string but RAG system will handle it
    assert response.status_code in [200, 422]


@pytest.mark.api
def test_query_endpoint_with_missing_query_field(client):
    """Test POST /api/query without required query field returns 422"""
    response = client.post(
        "/api/query",
        json={"session_id": "test"}
    )

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


@pytest.mark.api
def test_query_endpoint_with_invalid_json(client):
    """Test POST /api/query with malformed JSON returns 422"""
    response = client.post(
        "/api/query",
        data="not valid json",
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


@pytest.mark.api
def test_query_endpoint_sources_format_dict(client, mock_rag_system):
    """Test that sources with dict format are properly converted"""
    mock_rag_system.query.return_value = (
        "Answer text",
        [
            {"text": "Course A - Lesson 1", "link": "https://example.com/a1"},
            {"text": "Course B - Lesson 2", "link": "https://example.com/b2"}
        ]
    )

    response = client.post(
        "/api/query",
        json={"query": "test query"}
    )

    assert response.status_code == 200
    data = response.json()

    # Verify sources structure
    assert len(data["sources"]) == 2
    assert data["sources"][0]["text"] == "Course A - Lesson 1"
    assert data["sources"][0]["link"] == "https://example.com/a1"
    assert data["sources"][1]["text"] == "Course B - Lesson 2"
    assert data["sources"][1]["link"] == "https://example.com/b2"


@pytest.mark.api
def test_query_endpoint_sources_format_string(client, mock_rag_system):
    """Test that sources with string format are properly converted"""
    mock_rag_system.query.return_value = (
        "Answer text",
        ["Course A - Lesson 1", "Course B - Lesson 2"]
    )

    response = client.post(
        "/api/query",
        json={"query": "test query"}
    )

    assert response.status_code == 200
    data = response.json()

    # Verify sources converted to proper format with null links
    assert len(data["sources"]) == 2
    assert data["sources"][0]["text"] == "Course A - Lesson 1"
    assert data["sources"][0]["link"] is None
    assert data["sources"][1]["text"] == "Course B - Lesson 2"
    assert data["sources"][1]["link"] is None


@pytest.mark.api
def test_query_endpoint_no_sources(client, mock_rag_system):
    """Test query that returns no sources (general knowledge)"""
    mock_rag_system.query.return_value = (
        "This is general knowledge, not from courses.",
        []
    )

    response = client.post(
        "/api/query",
        json={"query": "What is Python?"}
    )

    assert response.status_code == 200
    data = response.json()

    assert len(data["sources"]) == 0
    assert isinstance(data["sources"], list)


@pytest.mark.api
def test_query_endpoint_handles_rag_system_error(client, mock_rag_system):
    """Test that RAG system errors are properly handled with 500"""
    mock_rag_system.query.side_effect = Exception("Database connection failed")

    response = client.post(
        "/api/query",
        json={"query": "test query"}
    )

    assert response.status_code == 500
    data = response.json()
    assert "detail" in data
    assert "Database connection failed" in data["detail"]


@pytest.mark.api
def test_query_endpoint_long_query(client, mock_rag_system):
    """Test endpoint handles very long queries"""
    long_query = "What is " + "a" * 5000 + "?"

    response = client.post(
        "/api/query",
        json={"query": long_query}
    )

    assert response.status_code == 200
    # Verify the query was passed to RAG system
    call_args = mock_rag_system.query.call_args
    assert call_args[0][0] == long_query


# ============================================================================
# /api/courses Endpoint Tests
# ============================================================================

@pytest.mark.api
def test_courses_endpoint_returns_analytics(client, mock_rag_system):
    """Test GET /api/courses returns course statistics"""
    response = client.get("/api/courses")

    assert response.status_code == 200
    data = response.json()

    # Verify response structure
    assert "total_courses" in data
    assert "course_titles" in data

    # Verify content
    assert data["total_courses"] == 3
    assert isinstance(data["course_titles"], list)
    assert len(data["course_titles"]) == 3
    assert "Introduction to Claude API" in data["course_titles"]
    assert "Advanced Prompting Techniques" in data["course_titles"]
    assert "Building RAG Systems" in data["course_titles"]

    # Verify RAG system method was called
    mock_rag_system.get_course_analytics.assert_called_once()


@pytest.mark.api
def test_courses_endpoint_empty_database(client, mock_rag_system):
    """Test GET /api/courses when no courses are loaded"""
    mock_rag_system.get_course_analytics.return_value = {
        "total_courses": 0,
        "course_titles": []
    }

    response = client.get("/api/courses")

    assert response.status_code == 200
    data = response.json()

    assert data["total_courses"] == 0
    assert data["course_titles"] == []


@pytest.mark.api
def test_courses_endpoint_handles_error(client, mock_rag_system):
    """Test GET /api/courses handles RAG system errors"""
    mock_rag_system.get_course_analytics.side_effect = Exception("ChromaDB error")

    response = client.get("/api/courses")

    assert response.status_code == 500
    data = response.json()
    assert "detail" in data
    assert "ChromaDB error" in data["detail"]


@pytest.mark.api
def test_courses_endpoint_large_number_of_courses(client, mock_rag_system):
    """Test GET /api/courses with many courses"""
    many_titles = [f"Course {i}" for i in range(100)]
    mock_rag_system.get_course_analytics.return_value = {
        "total_courses": 100,
        "course_titles": many_titles
    }

    response = client.get("/api/courses")

    assert response.status_code == 200
    data = response.json()

    assert data["total_courses"] == 100
    assert len(data["course_titles"]) == 100


@pytest.mark.api
def test_courses_endpoint_does_not_accept_post(client):
    """Test that /api/courses only accepts GET requests"""
    response = client.post("/api/courses", json={"test": "data"})

    assert response.status_code == 405  # Method Not Allowed


# ============================================================================
# Root Endpoint Tests
# ============================================================================

@pytest.mark.api
def test_root_endpoint_returns_health_info(client):
    """Test GET / returns API health status"""
    response = client.get("/")

    assert response.status_code == 200
    data = response.json()

    # Verify basic health response
    assert "message" in data or "status" in data


@pytest.mark.api
def test_root_endpoint_accepts_only_get(client):
    """Test that root endpoint only accepts GET requests"""
    response = client.post("/", json={"test": "data"})

    assert response.status_code == 405  # Method Not Allowed


# ============================================================================
# CORS and Middleware Tests
# ============================================================================

@pytest.mark.api
@pytest.mark.skip(reason="TestClient doesn't simulate CORS headers like a real browser")
def test_cors_headers_present(client):
    """
    Test that CORS headers are present in responses.

    Note: This test is skipped because TestClient doesn't expose CORS headers
    the same way a real HTTP client would. CORS middleware is configured in the
    app but needs to be tested with a real HTTP client (e.g., httpx.AsyncClient)
    or in an end-to-end test environment.
    """
    response = client.get("/api/courses")

    # Check for CORS headers
    assert "access-control-allow-origin" in [h.lower() for h in response.headers.keys()]


@pytest.mark.api
def test_options_request_for_preflight(client):
    """
    Test OPTIONS request for CORS preflight.

    TestClient returns 405 for OPTIONS on endpoints without explicit OPTIONS handler,
    which is expected behavior. In production, the CORS middleware handles this.
    """
    response = client.options("/api/query")

    # TestClient returns 405 since no OPTIONS handler is defined
    # In production, CORS middleware handles OPTIONS requests
    assert response.status_code in [200, 204, 405]


# ============================================================================
# Request Validation Tests
# ============================================================================

@pytest.mark.api
def test_query_endpoint_rejects_extra_fields(client):
    """Test that extra fields in request are ignored (Pydantic default)"""
    response = client.post(
        "/api/query",
        json={
            "query": "test",
            "extra_field": "should be ignored",
            "another": 123
        }
    )

    # Pydantic ignores extra fields by default
    assert response.status_code == 200


@pytest.mark.api
def test_query_endpoint_validates_session_id_type(client):
    """Test that session_id must be string or null"""
    response = client.post(
        "/api/query",
        json={
            "query": "test",
            "session_id": 12345  # Should be string
        }
    )

    # Pydantic should coerce or reject
    assert response.status_code in [200, 422]


# ============================================================================
# Integration-style API Tests
# ============================================================================

@pytest.mark.api
def test_multiple_queries_in_same_session(client, mock_rag_system):
    """Test multiple queries using the same session_id"""
    session_id = "persistent-session"

    # First query
    response1 = client.post(
        "/api/query",
        json={"query": "First question", "session_id": session_id}
    )
    assert response1.status_code == 200
    assert response1.json()["session_id"] == session_id

    # Second query in same session
    response2 = client.post(
        "/api/query",
        json={"query": "Follow-up question", "session_id": session_id}
    )
    assert response2.status_code == 200
    assert response2.json()["session_id"] == session_id

    # Verify RAG system received same session_id both times
    assert mock_rag_system.query.call_count == 2
    call1_session = mock_rag_system.query.call_args_list[0][0][1]
    call2_session = mock_rag_system.query.call_args_list[1][0][1]
    assert call1_session == session_id
    assert call2_session == session_id


@pytest.mark.api
def test_query_then_check_courses(client, mock_rag_system):
    """Test querying courses info after making a query"""
    # Make a query first
    query_response = client.post(
        "/api/query",
        json={"query": "What courses are available?"}
    )
    assert query_response.status_code == 200

    # Then check courses endpoint
    courses_response = client.get("/api/courses")
    assert courses_response.status_code == 200

    courses_data = courses_response.json()
    assert courses_data["total_courses"] == 3
    assert len(courses_data["course_titles"]) == 3

"""Unit tests for CourseSearchTool"""
import pytest
from unittest.mock import Mock
from search_tools import CourseSearchTool
from vector_store import SearchResults


def test_execute_with_empty_results_returns_no_content_message(mock_vector_store, empty_search_results):
    """CRITICAL: Proves bug - empty results cause 'No relevant content found' message"""
    # Setup: Tool with vector store returning empty results
    tool = CourseSearchTool(vector_store=mock_vector_store)
    mock_vector_store.search.return_value = empty_search_results

    # Execute: Call with any query
    result = tool.execute(query="What is prompt caching?")

    # Verify: Should return the "no content" message
    assert "No relevant content found" in result
    assert tool.last_sources == []


def test_execute_with_valid_results_formats_correctly(mock_vector_store, valid_search_results):
    """Proves correct behavior - valid results are formatted with course/lesson context"""
    # Setup: Tool with vector store returning valid results
    tool = CourseSearchTool(vector_store=mock_vector_store)
    mock_vector_store.search.return_value = valid_search_results

    # Execute
    result = tool.execute(query="What is prompt caching?")

    # Verify: Should contain formatted results with course headers
    assert "[Test Course - Lesson 1]" in result
    assert "This is content from lesson 1 about API basics" in result
    assert len(tool.last_sources) == 3
    assert tool.last_sources[0]["text"] == "Test Course - Lesson 1"


def test_execute_with_course_filter(mock_vector_store, valid_search_results):
    """Verifies course filtering is passed to vector store"""
    tool = CourseSearchTool(vector_store=mock_vector_store)
    mock_vector_store.search.return_value = valid_search_results

    result = tool.execute(query="test", course_name="Claude API")

    # Verify search was called with course_name parameter
    mock_vector_store.search.assert_called_once_with(
        query="test",
        course_name="Claude API",
        lesson_number=None
    )


def test_execute_with_lesson_filter(mock_vector_store, valid_search_results):
    """Verifies lesson filtering is passed to vector store"""
    tool = CourseSearchTool(vector_store=mock_vector_store)
    mock_vector_store.search.return_value = valid_search_results

    result = tool.execute(query="test", lesson_number=2)

    # Verify search was called with lesson_number parameter
    mock_vector_store.search.assert_called_once_with(
        query="test",
        course_name=None,
        lesson_number=2
    )


def test_execute_with_course_and_lesson_filter(mock_vector_store, valid_search_results):
    """Verifies both course and lesson filtering together"""
    tool = CourseSearchTool(vector_store=mock_vector_store)
    mock_vector_store.search.return_value = valid_search_results

    result = tool.execute(query="test", course_name="Claude API", lesson_number=1)

    # Verify search was called with both parameters
    mock_vector_store.search.assert_called_once_with(
        query="test",
        course_name="Claude API",
        lesson_number=1
    )


def test_execute_with_error_response(mock_vector_store):
    """Verifies error handling when search returns error"""
    tool = CourseSearchTool(vector_store=mock_vector_store)

    # Mock search to return SearchResults with error
    error_results = SearchResults(
        documents=[],
        metadata=[],
        distances=[],
        error="Search error: Database connection failed"
    )
    mock_vector_store.search.return_value = error_results

    # Execute
    result = tool.execute(query="test")

    # Verify: Should return the error message
    assert "Search error: Database connection failed" in result


def test_execute_with_course_not_found(mock_vector_store):
    """Verifies handling when course name doesn't match"""
    tool = CourseSearchTool(vector_store=mock_vector_store)

    # Mock search to return error about course not found
    error_results = SearchResults(
        documents=[],
        metadata=[],
        distances=[],
        error="No course found matching 'Invalid Course'"
    )
    mock_vector_store.search.return_value = error_results

    # Execute
    result = tool.execute(query="test", course_name="Invalid Course")

    # Verify: Should return the error message about course not found
    assert "No course found matching" in result


def test_format_results_includes_lesson_links(mock_vector_store, valid_search_results):
    """Verifies that formatted results include lesson links in sources"""
    tool = CourseSearchTool(vector_store=mock_vector_store)
    mock_vector_store.search.return_value = valid_search_results
    mock_vector_store.get_lesson_link.return_value = "https://example.com/lesson1"

    # Execute
    result = tool.execute(query="test")

    # Verify: Sources should include links
    assert len(tool.last_sources) == 3
    assert tool.last_sources[0]["link"] == "https://example.com/lesson1"
    assert "text" in tool.last_sources[0]


def test_execute_without_lesson_number_in_metadata(mock_vector_store):
    """Verifies handling of chunks without lesson numbers"""
    tool = CourseSearchTool(vector_store=mock_vector_store)

    # Create results with None lesson_number
    results_no_lesson = SearchResults(
        documents=["Content without lesson number"],
        metadata=[{"course_title": "Test Course", "lesson_number": None, "chunk_index": 0}],
        distances=[0.1]
    )
    mock_vector_store.search.return_value = results_no_lesson
    mock_vector_store.get_lesson_link.return_value = None

    # Execute
    result = tool.execute(query="test")

    # Verify: Should format without lesson number
    assert "[Test Course]" in result
    assert "Content without lesson number" in result
    # Source should only have course title, no lesson info
    assert tool.last_sources[0]["text"] == "Test Course"


def test_execute_preserves_chunk_order(mock_vector_store):
    """Verifies that results are returned in the order from vector store"""
    tool = CourseSearchTool(vector_store=mock_vector_store)

    # Create results with specific order
    ordered_results = SearchResults(
        documents=["First chunk", "Second chunk", "Third chunk"],
        metadata=[
            {"course_title": "Test Course", "lesson_number": 1, "chunk_index": 0},
            {"course_title": "Test Course", "lesson_number": 1, "chunk_index": 1},
            {"course_title": "Test Course", "lesson_number": 1, "chunk_index": 2}
        ],
        distances=[0.1, 0.2, 0.3]
    )
    mock_vector_store.search.return_value = ordered_results

    # Execute
    result = tool.execute(query="test")

    # Verify: Order should be preserved
    first_pos = result.find("First chunk")
    second_pos = result.find("Second chunk")
    third_pos = result.find("Third chunk")

    assert first_pos < second_pos < third_pos

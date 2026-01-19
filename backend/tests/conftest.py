"""Shared fixtures for pytest tests"""

from unittest.mock import Mock

import pytest
from models import Course, CourseChunk, Lesson
from vector_store import SearchResults


@pytest.fixture
def empty_search_results():
    """Empty SearchResults simulating MAX_RESULTS=0 bug"""
    return SearchResults(documents=[], metadata=[], distances=[])


@pytest.fixture
def valid_search_results():
    """SearchResults with 3 documents for valid behavior"""
    return SearchResults(
        documents=[
            "This is content from lesson 1 about API basics.",
            "This is content from lesson 1 about authentication.",
            "This is content from lesson 2 about advanced features.",
        ],
        metadata=[
            {"course_title": "Test Course", "lesson_number": 1, "chunk_index": 0},
            {"course_title": "Test Course", "lesson_number": 1, "chunk_index": 1},
            {"course_title": "Test Course", "lesson_number": 2, "chunk_index": 2},
        ],
        distances=[0.1, 0.2, 0.3],
    )


@pytest.fixture
def mock_vector_store(empty_search_results):
    """Mock VectorStore that returns empty results by default"""
    store = Mock()
    store.search.return_value = empty_search_results
    store.get_lesson_link.return_value = "https://example.com/lesson1"
    store._resolve_course_name.return_value = "Test Course"
    return store


@pytest.fixture
def sample_course():
    """Sample Course object for testing"""
    return Course(
        title="Introduction to Claude API",
        course_link="https://example.com/course",
        instructor="Test Instructor",
        lessons=[
            Lesson(
                lesson_number=1, title="Getting Started", lesson_link="https://example.com/lesson1"
            ),
            Lesson(
                lesson_number=2,
                title="Advanced Features",
                lesson_link="https://example.com/lesson2",
            ),
        ],
    )


@pytest.fixture
def sample_course_chunks():
    """Sample CourseChunk objects for testing"""
    return [
        CourseChunk(
            content="Course Introduction to Claude API Lesson 1 content: This is the first chunk.",
            course_title="Introduction to Claude API",
            lesson_number=1,
            chunk_index=0,
        ),
        CourseChunk(
            content="Course Introduction to Claude API Lesson 1 content: This is the second chunk.",
            course_title="Introduction to Claude API",
            lesson_number=1,
            chunk_index=1,
        ),
        CourseChunk(
            content="Course Introduction to Claude API Lesson 2 content: This is the third chunk.",
            course_title="Introduction to Claude API",
            lesson_number=2,
            chunk_index=2,
        ),
    ]


@pytest.fixture
def mock_anthropic_tool_use_response():
    """Mock Anthropic response with tool_use for testing"""
    mock_response = Mock()
    mock_response.stop_reason = "tool_use"

    mock_tool_block = Mock()
    mock_tool_block.type = "tool_use"
    mock_tool_block.name = "search_course_content"
    mock_tool_block.id = "tool_123"
    mock_tool_block.input = {"query": "What is prompt caching?"}

    mock_response.content = [mock_tool_block]
    return mock_response


@pytest.fixture
def mock_anthropic_text_response():
    """Mock Anthropic response with direct text (no tool use)"""
    mock_response = Mock()
    mock_response.stop_reason = "end_turn"

    mock_text_block = Mock()
    mock_text_block.text = "This is a direct response from Claude."

    mock_response.content = [mock_text_block]
    return mock_response


@pytest.fixture
def mock_anthropic_final_response():
    """Mock Anthropic final response after tool execution"""
    mock_response = Mock()
    mock_response.stop_reason = "end_turn"

    mock_text_block = Mock()
    mock_text_block.text = "Based on the search results, I don't have information about that topic."

    mock_response.content = [mock_text_block]
    return mock_response


@pytest.fixture
def mock_tool_manager():
    """Mock ToolManager for testing"""
    manager = Mock()
    manager.execute_tool.return_value = "No relevant content found."
    manager.get_last_sources.return_value = []
    manager.reset_sources.return_value = None
    return manager

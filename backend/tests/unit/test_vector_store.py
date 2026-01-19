"""Unit tests for VectorStore"""

from unittest.mock import MagicMock, Mock, patch

import pytest
from vector_store import SearchResults, VectorStore


def test_search_uses_max_results_zero_when_initialized():
    """CRITICAL: Proves VectorStore uses MAX_RESULTS=0 from config"""
    # Setup: Mock ChromaDB
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            mock_collection = Mock()
            mock_collection.query.return_value = {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

            mock_client = Mock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            # Initialize VectorStore with max_results=0 (simulating bug)
            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=0)

            # Execute search without explicit limit
            store.search(query="test query")

            # Verify: ChromaDB query was called with n_results=0
            mock_collection.query.assert_called_once()
            call_kwargs = mock_collection.query.call_args.kwargs
            assert call_kwargs["n_results"] == 0  # This proves the bug!
            assert call_kwargs["query_texts"] == ["test query"]


def test_search_with_explicit_limit_overrides_max_results():
    """Proves providing explicit limit bypasses the bug"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            mock_collection = Mock()
            mock_collection.query.return_value = {
                "documents": [["doc1", "doc2", "doc3", "doc4", "doc5"]],
                "metadatas": [
                    [
                        {"course_title": "test", "lesson_number": 1, "chunk_index": i}
                        for i in range(5)
                    ]
                ],
                "distances": [[0.1, 0.2, 0.3, 0.4, 0.5]],
            }

            mock_client = Mock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=0)

            # Execute with explicit limit=5
            results = store.search(query="test", limit=5)

            # Verify: n_results=5 is used instead of max_results=0
            call_kwargs = mock_collection.query.call_args.kwargs
            assert call_kwargs["n_results"] == 5
            # Verify results are not empty
            assert len(results.documents) == 5


def test_search_with_valid_max_results():
    """Test with max_results=5 (correct configuration)"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            mock_collection = Mock()
            mock_collection.query.return_value = {
                "documents": [["doc1", "doc2", "doc3", "doc4", "doc5"]],
                "metadatas": [
                    [
                        {"course_title": "test", "lesson_number": 1, "chunk_index": i}
                        for i in range(5)
                    ]
                ],
                "distances": [[0.1, 0.2, 0.3, 0.4, 0.5]],
            }

            mock_client = Mock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            # Initialize with max_results=5 (the fix)
            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=5)

            # Execute search
            results = store.search(query="test")

            # Verify: n_results=5 is used
            call_kwargs = mock_collection.query.call_args.kwargs
            assert call_kwargs["n_results"] == 5
            # Verify results contain data
            assert len(results.documents) == 5
            assert results.documents[0] == "doc1"


def test_search_with_course_name_filter():
    """Test search with course name filtering"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            # Setup mocks
            catalog_collection = Mock()
            catalog_collection.query.return_value = {
                "documents": [["Test Course"]],
                "metadatas": [[{"title": "Test Course"}]],
                "distances": [[0.1]],
            }

            content_collection = Mock()
            content_collection.query.return_value = {
                "documents": [["doc1"]],
                "metadatas": [[{"course_title": "Test Course", "lesson_number": 1}]],
                "distances": [[0.1]],
            }

            mock_client = Mock()

            def get_collection_side_effect(name, embedding_function=None):
                if name == "course_catalog":
                    return catalog_collection
                else:
                    return content_collection

            mock_client.get_or_create_collection.side_effect = get_collection_side_effect
            mock_client_class.return_value = mock_client

            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=5)

            # Execute search with course name
            results = store.search(query="test", course_name="Test Course")

            # Verify: Course name resolution was called
            catalog_collection.query.assert_called_once()

            # Verify: Content search included course filter
            call_kwargs = content_collection.query.call_args.kwargs
            assert call_kwargs["where"] == {"course_title": "Test Course"}


def test_search_with_lesson_number_filter():
    """Test search with lesson number filtering"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            mock_collection = Mock()
            mock_collection.query.return_value = {
                "documents": [["doc1"]],
                "metadatas": [[{"course_title": "test", "lesson_number": 2}]],
                "distances": [[0.1]],
            }

            mock_client = Mock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=5)

            # Execute search with lesson number
            results = store.search(query="test", lesson_number=2)

            # Verify: Search included lesson filter
            call_kwargs = mock_collection.query.call_args.kwargs
            assert call_kwargs["where"] == {"lesson_number": 2}


def test_search_with_course_and_lesson_filter():
    """Test search with both course and lesson filtering"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            # Setup mocks
            catalog_collection = Mock()
            catalog_collection.query.return_value = {
                "documents": [["Test Course"]],
                "metadatas": [[{"title": "Test Course"}]],
                "distances": [[0.1]],
            }

            content_collection = Mock()
            content_collection.query.return_value = {
                "documents": [["doc1"]],
                "metadatas": [[{"course_title": "Test Course", "lesson_number": 1}]],
                "distances": [[0.1]],
            }

            mock_client = Mock()

            def get_collection_side_effect(name, embedding_function=None):
                if name == "course_catalog":
                    return catalog_collection
                else:
                    return content_collection

            mock_client.get_or_create_collection.side_effect = get_collection_side_effect
            mock_client_class.return_value = mock_client

            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=5)

            # Execute search with both filters
            results = store.search(query="test", course_name="Test Course", lesson_number=1)

            # Verify: Search included combined filter
            call_kwargs = content_collection.query.call_args.kwargs
            expected_filter = {"$and": [{"course_title": "Test Course"}, {"lesson_number": 1}]}
            assert call_kwargs["where"] == expected_filter


def test_search_handles_exception():
    """Test that search handles exceptions gracefully"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            mock_collection = Mock()
            mock_collection.query.side_effect = Exception("Database connection failed")

            mock_client = Mock()
            mock_client.get_or_create_collection.return_value = mock_collection
            mock_client_class.return_value = mock_client

            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=5)

            # Execute search
            results = store.search(query="test")

            # Verify: Returns SearchResults with error
            assert results.error is not None
            assert "Database connection failed" in results.error
            assert results.is_empty()


def test_resolve_course_name_returns_matched_title():
    """Test course name resolution returns the matched title"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            catalog_collection = Mock()
            catalog_collection.query.return_value = {
                "documents": [["Introduction to Claude API"]],
                "metadatas": [[{"title": "Introduction to Claude API"}]],
                "distances": [[0.05]],
            }

            content_collection = Mock()

            mock_client = Mock()

            def get_collection_side_effect(name, embedding_function=None):
                if name == "course_catalog":
                    return catalog_collection
                else:
                    return content_collection

            mock_client.get_or_create_collection.side_effect = get_collection_side_effect
            mock_client_class.return_value = mock_client

            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=5)

            # Test course name resolution directly
            resolved = store._resolve_course_name("Claude API")

            # Verify: Should return the full course title
            assert resolved == "Introduction to Claude API"


def test_resolve_course_name_returns_none_when_no_match():
    """Test course name resolution returns None when no courses exist"""
    with patch("chromadb.PersistentClient") as mock_client_class:
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
            catalog_collection = Mock()
            catalog_collection.query.return_value = {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

            content_collection = Mock()

            mock_client = Mock()

            def get_collection_side_effect(name, embedding_function=None):
                if name == "course_catalog":
                    return catalog_collection
                else:
                    return content_collection

            mock_client.get_or_create_collection.side_effect = get_collection_side_effect
            mock_client_class.return_value = mock_client

            store = VectorStore(chroma_path="./test", embedding_model="test", max_results=5)

            # Test course name resolution with no match
            resolved = store._resolve_course_name("Nonexistent Course")

            # Verify: Should return None
            assert resolved is None

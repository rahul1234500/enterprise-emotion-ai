# tests/test_memory.py

import pytest
import shutil
from pathlib import Path
from core.memory import VectorMemory
from utils.config import config

@pytest.fixture(scope="module")
def temp_memory_dir(tmp_path_factory):
    # Create a temporary directory for test FAISS index
    tmp_dir = tmp_path_factory.mktemp("memory_test")
    # Override config paths for testing
    old_index_path = config.MEMORY_INDEX_PATH
    config.MEMORY_INDEX_PATH = tmp_dir
    yield tmp_dir
    # Restore configuration
    config.MEMORY_INDEX_PATH = old_index_path

def test_vector_memory_lifecycle(temp_memory_dir):
    # Initialize
    memory = VectorMemory()
    
    # Check blank query
    blank_results = memory.query_memory("test query", top_k=2)
    assert len(blank_results) == 0
    
    # Store some emotion contexts
    memory.add_memory(
        text="The client was extremely frustrated with the server downtime.",
        emotion_context={"dominant_emotion": "angry", "confidence": 0.92}
    )
    memory.add_memory(
        text="Had a great team celebration after a successful release.",
        emotion_context={"dominant_emotion": "happy", "confidence": 0.98}
    )
    
    # Search happy context
    happy_matches = memory.query_memory("celebrate success release", top_k=1)
    assert len(happy_matches) == 1
    assert "celebration" in happy_matches[0]["text"]
    assert happy_matches[0]["emotion_context"]["dominant_emotion"] == "happy"
    assert happy_matches[0]["score"] > 0.0
    
    # Search angry context
    angry_matches = memory.query_memory("server crashed angry customer", top_k=1)
    assert len(angry_matches) == 1
    assert "downtime" in angry_matches[0]["text"]
    assert angry_matches[0]["emotion_context"]["dominant_emotion"] == "angry"

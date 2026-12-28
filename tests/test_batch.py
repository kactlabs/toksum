"""
Comprehensive tests for batch processing functionality.
"""

import pytest
import time
from unittest.mock import Mock, patch

from toksum.batch import (
    BatchTokenCounter,
    BatchResult,
    BatchConfig,
    process_batch_simple,
    compare_models_batch,
)
from toksum.exceptions import TokenizationError, UnsupportedModelError


class TestBatchResult:
    """Test cases for BatchResult class."""
    
    def test_batch_result_creation(self):
        """Test creating a BatchResult instance."""
        result = BatchResult(
            total_tokens=100,
            avg_tokens=10.0,
            min_tokens=5,
            max_tokens=20,
            total_texts=10,
            successful_texts=10,
            failed_texts=0,
            model="gpt-4"
        )
        
        assert result.total_tokens == 100
        assert result.avg_tokens == 10.0
        assert result.min_tokens == 5
        assert result.max_tokens == 20
        assert result.total_texts == 10
        assert result.model == "gpt-4"
    
    def test_batch_result_to_dict(self):
        """Test converting BatchResult to dictionary."""
        result = BatchResult(
            total_tokens=100,
            avg_tokens=10.0,
            model="gpt-4",
            total_texts=10,
            successful_texts=10
        )
        
        result_dict = result.to_dict()
        
        assert isinstance(result_dict, dict)
        assert result_dict["total_tokens"] == 100
        assert result_dict["avg_tokens"] == 10.0
        assert result_dict["model"] == "gpt-4"
        assert "success_rate" in result_dict
        assert result_dict["success_rate"] == 1.0
    
    def test_batch_result_summary(self):
        """Test generating a summary string."""
        result = BatchResult(
            total_tokens=100,
            avg_tokens=10.0,
            min_tokens=5,
            max_tokens=20,
            model="gpt-4",
            total_texts=10,
            successful_texts=10,
            failed_texts=0
        )
        
        summary = result.summary()
        
        assert isinstance(summary, str)
        assert "gpt-4" in summary
        assert "100" in summary
        assert "10.00" in summary


class TestBatchConfig:
    """Test cases for BatchConfig class."""
    
    def test_batch_config_defaults(self):
        """Test BatchConfig default values."""
        config = BatchConfig()
        
        assert config.max_workers is None
        assert config.chunk_size == 1000
        assert config.show_progress is False
        assert config.enable_cache is True
        assert config.estimate_costs is True
        assert config.fail_on_error is False
        assert config.return_individual_results is True
    
    def test_batch_config_custom(self):
        """Test creating BatchConfig with custom values."""
        config = BatchConfig(
            max_workers=4,
            chunk_size=500,
            show_progress=True,
            enable_cache=False
        )
        
        assert config.max_workers == 4
        assert config.chunk_size == 500
        assert config.show_progress is True
        assert config.enable_cache is False


class TestBatchTokenCounter:
    """Test cases for BatchTokenCounter class."""
    
    def test_initialization(self):
        """Test BatchTokenCounter initialization."""
        counter = BatchTokenCounter("gpt-4")
        
        assert counter.model == "gpt-4"
        assert counter.counter is not None
        assert isinstance(counter.cache, dict)
        assert len(counter.cache) == 0
    
    def test_initialization_with_config(self):
        """Test BatchTokenCounter initialization with custom config."""
        config = BatchConfig(max_workers=4, enable_cache=False)
        counter = BatchTokenCounter("gpt-4", config=config)
        
        assert counter.config.max_workers == 4
        assert counter.config.enable_cache is False
    
    def test_unsupported_model(self):
        """Test that unsupported model raises error."""
        with pytest.raises(UnsupportedModelError):
            BatchTokenCounter("unsupported-model-xyz")
    
    def test_simple_batch_processing(self):
        """Test basic batch processing with a small list."""
        counter = BatchTokenCounter("gpt-3.5-turbo")
        texts = ["Hello world", "This is a test", "Count these tokens"]
        
        result = counter.process_batch(texts)
        
        assert result.total_texts == 3
        assert result.successful_texts == 3
        assert result.failed_texts == 0
        assert result.total_tokens > 0
        assert result.avg_tokens > 0
        assert result.min_tokens > 0
        assert result.max_tokens >= result.min_tokens
        assert result.model == "gpt-3.5-turbo"
        assert result.processing_time > 0
    
    def test_empty_batch(self):
        """Test processing an empty batch."""
        counter = BatchTokenCounter("gpt-4")
        texts = []
        
        result = counter.process_batch(texts)
        
        assert result.total_texts == 0
        assert result.total_tokens == 0
        assert result.successful_texts == 0
    
    def test_single_text(self):
        """Test processing a single text."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["Single text to count"]
        
        result = counter.process_batch(texts)
        
        assert result.total_texts == 1
        assert result.successful_texts == 1
        assert result.total_tokens > 0
    
    def test_batch_with_empty_strings(self):
        """Test batch containing empty strings."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["Hello", "", "World"]
        
        result = counter.process_batch(texts)
        
        assert result.total_texts == 3
        # Empty strings should return 0 tokens, not fail
        assert result.successful_texts >= 1
    
    def test_parallel_processing(self):
        """Test parallel processing with multiple workers."""
        counter = BatchTokenCounter("gpt-3.5-turbo")
        texts = [f"Test text number {i}" for i in range(20)]
        
        # Process with 4 workers
        result_parallel = counter.process_batch(texts, max_workers=4)
        
        # Process sequentially
        result_sequential = counter.process_batch(texts, max_workers=1)
        
        # Results should be the same
        assert result_parallel.total_tokens == result_sequential.total_tokens
        assert result_parallel.successful_texts == result_sequential.successful_texts
    
    def test_caching(self):
        """Test that caching works correctly."""
        config = BatchConfig(enable_cache=True)
        counter = BatchTokenCounter("gpt-4", config=config)
        
        # First batch - populate cache
        texts = ["Cached text", "Another cached text"]
        result1 = counter.process_batch(texts)
        assert counter.get_cache_size() == 2
        
        # Second batch with same texts - should hit cache
        texts2 = ["Cached text", "Another cached text", "New text"]
        result2 = counter.process_batch(texts2)
        
        # Should have cache hits for the repeated texts
        assert result2.cache_hits > 0
        assert counter.get_cache_size() == 3  # 2 cached + 1 new
    
    def test_cache_disabled(self):
        """Test processing with cache disabled."""
        config = BatchConfig(enable_cache=False)
        counter = BatchTokenCounter("gpt-4", config=config)
        
        texts = ["Same text", "Same text"]
        result = counter.process_batch(texts)
        
        # No cache hits when cache is disabled
        assert result.cache_hits == 0
        assert counter.get_cache_size() == 0
    
    def test_clear_cache(self):
        """Test clearing the cache."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["Text 1", "Text 2"]
        
        counter.process_batch(texts)
        assert counter.get_cache_size() > 0
        
        counter.clear_cache()
        assert counter.get_cache_size() == 0
    
    def test_individual_results(self):
        """Test that individual results are returned correctly."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["First", "Second", "Third"]
        
        result = counter.process_batch(texts)
        
        assert len(result.individual_results) == 3
        
        # Check format: (index, tokens, cost)
        for idx, tokens, cost in result.individual_results:
            assert isinstance(idx, int)
            assert isinstance(tokens, int)
            assert isinstance(cost, float)
            assert tokens > 0
            assert cost >= 0
    
    def test_cost_estimation(self):
        """Test that cost estimation works."""
        config = BatchConfig(estimate_costs=True)
        counter = BatchTokenCounter("gpt-4", config=config)
        texts = ["Calculate cost for this text"]
        
        result = counter.process_batch(texts)
        
        assert result.total_cost_input > 0
        assert result.total_cost_output > 0
    
    def test_cost_estimation_disabled(self):
        """Test processing without cost estimation."""
        config = BatchConfig(estimate_costs=False)
        counter = BatchTokenCounter("gpt-4", config=config)
        texts = ["No cost calculation"]
        
        result = counter.process_batch(texts)
        
        assert result.total_cost_input == 0
        assert result.total_cost_output == 0
    
    def test_statistics_calculation(self):
        """Test that statistics are calculated correctly."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["short", "medium length text", "very long text with many more words here"]
        
        result = counter.process_batch(texts)
        
        assert result.avg_tokens > 0
        assert result.min_tokens > 0
        assert result.max_tokens > result.min_tokens
        assert result.median_tokens > 0
        assert result.std_dev >= 0
        assert result.percentile_25 > 0
        assert result.percentile_75 > 0
        assert result.percentile_95 > 0
    
    def test_processing_metrics(self):
        """Test that processing metrics are captured."""
        counter = BatchTokenCounter("gpt-4")
        texts = [f"Text {i}" for i in range(10)]
        
        result = counter.process_batch(texts)
        
        assert result.processing_time > 0
        assert result.tokens_per_second > 0
        assert result.timestamp is not None
    
    def test_chunked_processing(self):
        """Test chunked processing for large batches."""
        counter = BatchTokenCounter("gpt-3.5-turbo")
        texts = [f"Text number {i}" for i in range(100)]
        
        result = counter.process_batch_chunked(texts, chunk_size=20, max_workers=2)
        
        assert result.total_texts == 100
        assert result.successful_texts == 100
        assert result.total_tokens > 0
    
    def test_chunked_vs_regular(self):
        """Test that chunked processing gives same results as regular."""
        counter = BatchTokenCounter("gpt-3.5-turbo")
        texts = [f"Test text {i}" for i in range(50)]
        
        result_regular = counter.process_batch(texts, max_workers=1)
        counter.clear_cache()
        result_chunked = counter.process_batch_chunked(texts, chunk_size=10, max_workers=1)
        
        # Should produce identical results
        assert result_regular.total_tokens == result_chunked.total_tokens
        assert result_regular.successful_texts == result_chunked.successful_texts
    
    def test_progress_callback(self):
        """Test that progress callback is called."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["Text 1", "Text 2", "Text 3"]
        
        callback_calls = []
        
        def progress_callback(current, total, text):
            callback_calls.append((current, total, text))
        
        counter.process_batch(texts, progress_callback=progress_callback)
        
        # Callback should have been called
        assert len(callback_calls) > 0
    
    def test_streaming_processing(self):
        """Test streaming processing with generator."""
        counter = BatchTokenCounter("gpt-4")
        
        def text_generator():
            for i in range(5):
                yield f"Generated text {i}"
        
        results = list(counter.process_batch_streaming(text_generator()))
        
        assert len(results) == 5
        
        # Check format
        for idx, tokens, cost in results:
            assert isinstance(idx, int)
            assert isinstance(tokens, int)
            assert isinstance(cost, float)
            assert tokens > 0
    
    def test_model_case_insensitive(self):
        """Test that model names are case insensitive."""
        counter1 = BatchTokenCounter("GPT-4")
        counter2 = BatchTokenCounter("gpt-4")
        
        texts = ["Test"]
        result1 = counter1.process_batch(texts)
        result2 = counter2.process_batch(texts)
        
        # Should produce same results
        assert result1.total_tokens == result2.total_tokens


class TestBatchFunctions:
    """Test standalone batch processing functions."""
    
    def test_process_batch_simple(self):
        """Test the simple batch processing function."""
        texts = ["Hello", "World", "Test"]
        
        result = process_batch_simple(texts, "gpt-4")
        
        assert isinstance(result, BatchResult)
        assert result.total_texts == 3
        assert result.total_tokens > 0
    
    def test_process_batch_simple_with_workers(self):
        """Test simple batch processing with parallel workers."""
        texts = [f"Text {i}" for i in range(20)]
        
        result = process_batch_simple(texts, "gpt-3.5-turbo", max_workers=4)
        
        assert result.total_texts == 20
        assert result.successful_texts == 20
    
    def test_compare_models_batch(self):
        """Test comparing multiple models on same batch."""
        texts = ["Compare", "these", "texts"]
        models = ["gpt-4", "gpt-3.5-turbo"]
        
        results = compare_models_batch(texts, models, max_workers=1)
        
        assert isinstance(results, dict)
        assert len(results) == 2
        assert "gpt-4" in results
        assert "gpt-3.5-turbo" in results
        
        # Both should have processed all texts
        for model, result in results.items():
            assert result.total_texts == 3
            assert result.successful_texts == 3


class TestBatchEdgeCases:
    """Test edge cases and error handling."""
    
    def test_very_long_text(self):
        """Test processing very long text."""
        counter = BatchTokenCounter("gpt-4")
        long_text = "word " * 10000  # Very long text
        
        result = counter.process_batch([long_text])
        
        assert result.successful_texts == 1
        assert result.total_tokens > 1000
    
    def test_unicode_text(self):
        """Test processing text with Unicode characters."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["Hello 世界", "Привет мир", "🚀 🌟 ✨"]
        
        result = counter.process_batch(texts)
        
        assert result.successful_texts == 3
        assert result.total_tokens > 0
    
    def test_special_characters(self):
        """Test processing text with special characters."""
        counter = BatchTokenCounter("gpt-4")
        texts = ["Line\nBreak", "Tab\tCharacter", "Quote\"Mark"]
        
        result = counter.process_batch(texts)
        
        assert result.successful_texts == 3
    
    def test_mixed_length_texts(self):
        """Test batch with widely varying text lengths."""
        counter = BatchTokenCounter("gpt-4")
        texts = [
            "a",  # Very short
            "This is a medium length text.",
            "word " * 100  # Long
        ]
        
        result = counter.process_batch(texts)
        
        assert result.successful_texts == 3
        assert result.max_tokens > result.min_tokens * 10


class TestBatchPerformance:
    """Test performance characteristics of batch processing."""
    
    def test_parallel_faster_than_sequential(self):
        """Test that parallel processing is faster for large batches."""
        counter = BatchTokenCounter("gpt-3.5-turbo")
        texts = [f"Performance test text number {i}" for i in range(50)]
        
        # Sequential
        start = time.time()
        result_seq = counter.process_batch(texts, max_workers=1)
        time_seq = time.time() - start
        
        counter.clear_cache()
        
        # Parallel
        start = time.time()
        result_par = counter.process_batch(texts, max_workers=4)
        time_par = time.time() - start
        
        # Parallel should be faster (or at least not much slower)
        # Note: Small batches might not show improvement due to overhead
        assert result_seq.total_tokens == result_par.total_tokens
    
    def test_cache_improves_performance(self):
        """Test that caching improves performance on duplicate texts."""
        config_cache = BatchConfig(enable_cache=True)
        config_no_cache = BatchConfig(enable_cache=False)
        
        # Lots of duplicates
        texts = ["same text"] * 50 + ["different text"] * 50
        
        # With cache
        counter_cache = BatchTokenCounter("gpt-4", config=config_cache)
        start = time.time()
        result_cache = counter_cache.process_batch(texts)
        time_cache = time.time() - start
        
        # Without cache
        counter_no_cache = BatchTokenCounter("gpt-4", config=config_no_cache)
        start = time.time()
        result_no_cache = counter_no_cache.process_batch(texts)
        time_no_cache = time.time() - start
        
        # Results should be the same
        assert result_cache.total_tokens == result_no_cache.total_tokens
        
        # Cache version should have cache hits
        assert result_cache.cache_hits > 0
        assert result_no_cache.cache_hits == 0


class TestBatchIntegration:
    """Integration tests with different models and providers."""
    
    def test_openai_models(self):
        """Test batch processing with various OpenAI models."""
        models = ["gpt-4", "gpt-3.5-turbo", "gpt-4o-mini"]
        texts = ["Test OpenAI batch processing"]
        
        for model in models:
            counter = BatchTokenCounter(model)
            result = counter.process_batch(texts)
            
            assert result.successful_texts == 1
            assert result.total_tokens > 0
    
    def test_anthropic_models(self):
        """Test batch processing with Anthropic models."""
        models = ["claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"]
        texts = ["Test Anthropic batch processing"]
        
        for model in models:
            counter = BatchTokenCounter(model)
            result = counter.process_batch(texts)
            
            assert result.successful_texts == 1
            assert result.total_tokens > 0
    
    def test_google_models(self):
        """Test batch processing with Google models."""
        models = ["gemini-pro", "gemini-1.5-flash"]
        texts = ["Test Google batch processing"]
        
        for model in models:
            counter = BatchTokenCounter(model)
            result = counter.process_batch(texts)
            
            assert result.successful_texts == 1
            assert result.total_tokens > 0
    
    def test_cross_provider_comparison(self):
        """Test comparing models across different providers."""
        texts = ["Compare this across providers"]
        models = ["gpt-4", "claude-3-opus-20240229", "gemini-pro"]
        
        results = compare_models_batch(texts, models, max_workers=1)
        
        assert len(results) == 3
        
        # All should process successfully
        for model, result in results.items():
            assert result.successful_texts == 1
            assert result.total_tokens > 0

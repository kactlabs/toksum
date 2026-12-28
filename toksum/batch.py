"""
Batch Processing API for Token Counting

This module provides efficient batch processing capabilities for counting tokens
across multiple texts with parallel processing, progress tracking, and detailed
statistics. Designed for high-performance processing of large datasets.

Key Features:
    - **Parallel processing** with configurable worker threads
    - **Progress tracking** with real-time updates
    - **Detailed statistics** (min, max, avg, percentiles, total)
    - **Memory-efficient chunked processing** for large datasets
    - **Error handling** with partial results
    - **Caching support** to avoid redundant processing
    - **Cost estimation** for entire batches

The module supports both simple batch processing and advanced streaming
processing for memory-constrained environments.

Examples:
    Basic batch processing:
    
    .. code-block:: python
    
        from toksum.batch import BatchTokenCounter
        
        texts = ["Hello world", "This is a test", "Count tokens"]
        counter = BatchTokenCounter("gpt-4")
        
        results = counter.process_batch(texts)
        print(f"Total tokens: {results.total_tokens}")
        print(f"Average: {results.avg_tokens:.2f}")
    
    With progress tracking:
    
    .. code-block:: python
    
        def progress_callback(current, total, text):
            print(f"Processing {current}/{total}: {text[:50]}...")
        
        results = counter.process_batch(
            texts,
            show_progress=True,
            progress_callback=progress_callback
        )
    
    Parallel processing:
    
    .. code-block:: python
    
        # Use 4 worker threads
        results = counter.process_batch(texts, max_workers=4)
    
    Chunked processing for large datasets:
    
    .. code-block:: python
    
        # Process 10,000 texts in chunks of 1,000
        large_texts = ["Text " + str(i) for i in range(10000)]
        results = counter.process_batch_chunked(
            large_texts,
            chunk_size=1000,
            max_workers=4
        )

Classes:
    BatchTokenCounter: Main class for batch token counting
    BatchResult: Results container with statistics
    BatchConfig: Configuration for batch processing
    
Functions:
    process_batch_simple: Quick batch processing function
    compare_models_batch: Compare multiple models on same batch
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable, Any, Iterator, Tuple, Union
from datetime import datetime
import threading
import time
from collections import defaultdict
import hashlib

from .core import TokenCounter, count_tokens, estimate_cost
from .exceptions import TokenizationError


@dataclass
class BatchResult:
    """
    Container for batch processing results with comprehensive statistics.
    
    Provides detailed statistics about the batch processing operation including
    token counts, timing information, cost estimates, and error tracking.
    
    Attributes:
        total_tokens: Sum of all tokens across all texts
        avg_tokens: Average tokens per text
        min_tokens: Minimum tokens in any single text
        max_tokens: Maximum tokens in any single text
        median_tokens: Median token count
        std_dev: Standard deviation of token counts
        percentile_25: 25th percentile token count
        percentile_75: 75th percentile token count
        percentile_95: 95th percentile token count
        total_texts: Number of texts processed
        successful_texts: Number of successfully processed texts
        failed_texts: Number of texts that failed processing
        total_cost_input: Estimated cost for input tokens (USD)
        total_cost_output: Estimated cost for output tokens (USD)
        processing_time: Total time taken for processing (seconds)
        tokens_per_second: Processing throughput
        individual_results: List of (text_index, token_count, cost) tuples
        errors: Dictionary mapping text indices to error messages
        cache_hits: Number of results served from cache
        model: Model used for counting
        timestamp: When the batch was processed
    """
    total_tokens: int = 0
    avg_tokens: float = 0.0
    min_tokens: int = 0
    max_tokens: int = 0
    median_tokens: float = 0.0
    std_dev: float = 0.0
    percentile_25: float = 0.0
    percentile_75: float = 0.0
    percentile_95: float = 0.0
    total_texts: int = 0
    successful_texts: int = 0
    failed_texts: int = 0
    total_cost_input: float = 0.0
    total_cost_output: float = 0.0
    processing_time: float = 0.0
    tokens_per_second: float = 0.0
    individual_results: List[Tuple[int, int, float]] = field(default_factory=list)
    errors: Dict[int, str] = field(default_factory=dict)
    cache_hits: int = 0
    model: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary format."""
        return {
            "total_tokens": self.total_tokens,
            "avg_tokens": self.avg_tokens,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
            "median_tokens": self.median_tokens,
            "std_dev": self.std_dev,
            "percentile_25": self.percentile_25,
            "percentile_75": self.percentile_75,
            "percentile_95": self.percentile_95,
            "total_texts": self.total_texts,
            "successful_texts": self.successful_texts,
            "failed_texts": self.failed_texts,
            "total_cost_input": self.total_cost_input,
            "total_cost_output": self.total_cost_output,
            "processing_time": self.processing_time,
            "tokens_per_second": self.tokens_per_second,
            "cache_hits": self.cache_hits,
            "model": self.model,
            "timestamp": self.timestamp.isoformat(),
            "success_rate": self.successful_texts / self.total_texts if self.total_texts > 0 else 0.0
        }
    
    def summary(self) -> str:
        """Return a formatted summary string."""
        return f"""
Batch Processing Summary
{'=' * 50}
Model: {self.model}
Total Texts: {self.total_texts}
Successful: {self.successful_texts}
Failed: {self.failed_texts}
{'=' * 50}
Total Tokens: {self.total_tokens:,}
Average Tokens: {self.avg_tokens:.2f}
Min Tokens: {self.min_tokens}
Max Tokens: {self.max_tokens}
Median Tokens: {self.median_tokens:.2f}
Std Dev: {self.std_dev:.2f}
{'=' * 50}
25th Percentile: {self.percentile_25:.2f}
75th Percentile: {self.percentile_75:.2f}
95th Percentile: {self.percentile_95:.2f}
{'=' * 50}
Estimated Input Cost: ${self.total_cost_input:.6f}
Estimated Output Cost: ${self.total_cost_output:.6f}
{'=' * 50}
Processing Time: {self.processing_time:.2f}s
Throughput: {self.tokens_per_second:.2f} tokens/sec
Cache Hits: {self.cache_hits}
{'=' * 50}
"""


@dataclass
class BatchConfig:
    """
    Configuration for batch processing operations.
    
    Attributes:
        max_workers: Number of parallel worker threads (None = auto-detect)
        chunk_size: Size of chunks for memory-efficient processing
        show_progress: Whether to display progress information
        enable_cache: Enable caching of token counts
        estimate_costs: Calculate cost estimates for the batch
        fail_on_error: Stop processing on first error (default: False)
        return_individual_results: Include individual results in output
        progress_update_interval: Seconds between progress updates
    """
    max_workers: Optional[int] = None
    chunk_size: int = 1000
    show_progress: bool = False
    enable_cache: bool = True
    estimate_costs: bool = True
    fail_on_error: bool = False
    return_individual_results: bool = True
    progress_update_interval: float = 0.5


class BatchTokenCounter:
    """
    High-performance batch token counter with parallel processing support.
    
    This class provides efficient token counting for large collections of texts
    with support for parallel processing, progress tracking, caching, and
    detailed statistics.
    
    Features:
        - Parallel processing using thread pools
        - Automatic progress tracking with callbacks
        - Memory-efficient chunked processing
        - Result caching to avoid redundant computation
        - Comprehensive statistics (min, max, avg, percentiles)
        - Cost estimation for batches
        - Partial results on errors
    
    Attributes:
        model: The LLM model to use for token counting
        counter: TokenCounter instance for the model
        cache: Cache dictionary for memoization
        config: BatchConfig for processing settings
    
    Examples:
        Basic usage:
        
        .. code-block:: python
        
            counter = BatchTokenCounter("gpt-4")
            texts = ["Hello", "World", "Test"]
            result = counter.process_batch(texts)
            print(result.summary())
        
        Parallel processing:
        
        .. code-block:: python
        
            # Use 8 workers for parallel processing
            result = counter.process_batch(texts, max_workers=8)
        
        With progress tracking:
        
        .. code-block:: python
        
            def callback(current, total, text):
                print(f"{current}/{total}: {text[:30]}...")
            
            result = counter.process_batch(
                texts,
                show_progress=True,
                progress_callback=callback
            )
        
        Large dataset processing:
        
        .. code-block:: python
        
            # Process 100k texts in chunks
            large_texts = load_large_dataset()
            result = counter.process_batch_chunked(
                large_texts,
                chunk_size=5000,
                max_workers=8
            )
        
        Without caching (for unique texts):
        
        .. code-block:: python
        
            config = BatchConfig(enable_cache=False)
            result = counter.process_batch(texts, config=config)
    """
    
    def __init__(self, model: str, config: Optional[BatchConfig] = None):
        """
        Initialize BatchTokenCounter.
        
        Args:
            model: Model name for token counting (e.g., "gpt-4", "claude-3-opus")
            config: Optional BatchConfig for default settings
        
        Raises:
            UnsupportedModelError: If the model is not supported
        """
        self.model = model
        self.counter = TokenCounter(model)
        self.cache: Dict[str, int] = {}
        self.config = config or BatchConfig()
        self._lock = threading.Lock()
    
    def _get_text_hash(self, text: str) -> str:
        """Generate hash for caching."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _count_with_cache(self, text: str) -> Tuple[int, bool]:
        """
        Count tokens with optional caching.
        
        Args:
            text: Text to count tokens for
        
        Returns:
            Tuple of (token_count, cache_hit)
        """
        if not self.config.enable_cache:
            return self.counter.count(text), False
        
        text_hash = self._get_text_hash(text)
        
        with self._lock:
            if text_hash in self.cache:
                return self.cache[text_hash], True
        
        token_count = self.counter.count(text)
        
        with self._lock:
            self.cache[text_hash] = token_count
        
        return token_count, False
    
    def _calculate_statistics(
        self,
        token_counts: List[int]
    ) -> Dict[str, float]:
        """Calculate comprehensive statistics for token counts."""
        if not token_counts:
            return {
                "min": 0, "max": 0, "avg": 0.0, "median": 0.0,
                "std_dev": 0.0, "p25": 0.0, "p75": 0.0, "p95": 0.0
            }
        
        sorted_counts = sorted(token_counts)
        n = len(sorted_counts)
        
        # Basic statistics
        total = sum(sorted_counts)
        avg = total / n
        min_val = sorted_counts[0]
        max_val = sorted_counts[-1]
        
        # Median
        if n % 2 == 0:
            median = (sorted_counts[n//2 - 1] + sorted_counts[n//2]) / 2
        else:
            median = sorted_counts[n//2]
        
        # Standard deviation
        variance = sum((x - avg) ** 2 for x in token_counts) / n
        std_dev = variance ** 0.5
        
        # Percentiles
        def percentile(p: float) -> float:
            k = (n - 1) * p
            f = int(k)
            c = k - f
            if f + 1 < n:
                return sorted_counts[f] + c * (sorted_counts[f + 1] - sorted_counts[f])
            return sorted_counts[f]
        
        return {
            "min": min_val,
            "max": max_val,
            "avg": avg,
            "median": median,
            "std_dev": std_dev,
            "p25": percentile(0.25),
            "p75": percentile(0.75),
            "p95": percentile(0.95)
        }
    
    def process_batch(
        self,
        texts: List[str],
        max_workers: Optional[int] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        config: Optional[BatchConfig] = None
    ) -> BatchResult:
        """
        Process a batch of texts with parallel processing.
        
        Args:
            texts: List of texts to process
            max_workers: Number of parallel workers (None = auto, 1 = sequential)
            show_progress: Whether to show progress updates
            progress_callback: Callback function(current, total, text) for progress
            config: Optional BatchConfig to override defaults
        
        Returns:
            BatchResult with comprehensive statistics
        
        Examples:
            .. code-block:: python
            
                counter = BatchTokenCounter("gpt-4")
                
                # Simple batch processing
                result = counter.process_batch(texts)
                
                # With progress tracking
                result = counter.process_batch(texts, show_progress=True)
                
                # Parallel processing
                result = counter.process_batch(texts, max_workers=4)
                
                # Custom progress callback
                def my_progress(current, total, text):
                    print(f"[{current}/{total}] Processing...")
                
                result = counter.process_batch(
                    texts,
                    progress_callback=my_progress
                )
        """
        # Use provided config or fall back to instance config
        cfg = config or self.config
        workers = max_workers if max_workers is not None else cfg.max_workers
        
        start_time = time.time()
        total_texts = len(texts)
        
        # Results storage
        individual_results: List[Tuple[int, int, float]] = []
        errors: Dict[int, str] = {}
        cache_hits = 0
        processed_count = 0
        last_progress_time = 0.0
        
        # Thread-safe counter for progress
        progress_lock = threading.Lock()
        
        def process_text(idx: int, text: str) -> Tuple[int, int, float, bool, Optional[str]]:
            """Process a single text and return (idx, tokens, cost, cache_hit, error)."""
            try:
                tokens, is_cache_hit = self._count_with_cache(text)
                cost = estimate_cost(tokens, self.model, input_tokens=True) if cfg.estimate_costs else 0.0
                return idx, tokens, cost, is_cache_hit, None
            except Exception as e:
                return idx, 0, 0.0, False, str(e)
        
        def update_progress(current: int, text: str):
            """Update progress display."""
            nonlocal last_progress_time
            current_time = time.time()
            
            if show_progress and (current_time - last_progress_time) >= cfg.progress_update_interval:
                last_progress_time = current_time
                elapsed = current_time - start_time
                rate = current / elapsed if elapsed > 0 else 0
                eta = (total_texts - current) / rate if rate > 0 else 0
                
                print(f"\rProcessing: {current}/{total_texts} ({current/total_texts*100:.1f}%) | "
                      f"Rate: {rate:.1f} texts/s | ETA: {eta:.1f}s", end="", flush=True)
            
            if progress_callback:
                progress_callback(current, total_texts, text)
        
        # Process texts
        if workers == 1 or workers == 0:
            # Sequential processing
            for idx, text in enumerate(texts):
                result = process_text(idx, text)
                idx, tokens, cost, is_cache_hit, error = result
                
                if error:
                    errors[idx] = error
                    if cfg.fail_on_error:
                        raise TokenizationError(f"Error at index {idx}: {error}")
                else:
                    if cfg.return_individual_results:
                        individual_results.append((idx, tokens, cost))
                    if is_cache_hit:
                        cache_hits += 1
                
                with progress_lock:
                    processed_count += 1
                    update_progress(processed_count, text)
        else:
            # Parallel processing
            with ThreadPoolExecutor(max_workers=workers) as executor:
                # Submit all tasks
                future_to_idx = {
                    executor.submit(process_text, idx, text): (idx, text)
                    for idx, text in enumerate(texts)
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_idx):
                    idx, text = future_to_idx[future]
                    result = future.result()
                    idx, tokens, cost, is_cache_hit, error = result
                    
                    if error:
                        errors[idx] = error
                        if cfg.fail_on_error:
                            # Cancel remaining tasks
                            for f in future_to_idx:
                                f.cancel()
                            raise TokenizationError(f"Error at index {idx}: {error}")
                    else:
                        if cfg.return_individual_results:
                            individual_results.append((idx, tokens, cost))
                        if is_cache_hit:
                            cache_hits += 1
                    
                    with progress_lock:
                        processed_count += 1
                        update_progress(processed_count, text)
        
        if show_progress:
            print()  # New line after progress
        
        # Sort individual results by index
        individual_results.sort(key=lambda x: x[0])
        
        # Calculate statistics
        successful_tokens = [tokens for _, tokens, _ in individual_results]
        stats = self._calculate_statistics(successful_tokens)
        
        # Calculate costs
        total_tokens = sum(successful_tokens)
        total_cost_input = sum(cost for _, _, cost in individual_results)
        total_cost_output = estimate_cost(
            total_tokens, self.model, input_tokens=False
        ) if cfg.estimate_costs else 0.0
        
        # Processing time
        processing_time = time.time() - start_time
        tokens_per_second = total_tokens / processing_time if processing_time > 0 else 0
        
        # Build result
        result = BatchResult(
            total_tokens=total_tokens,
            avg_tokens=stats["avg"],
            min_tokens=stats["min"],
            max_tokens=stats["max"],
            median_tokens=stats["median"],
            std_dev=stats["std_dev"],
            percentile_25=stats["p25"],
            percentile_75=stats["p75"],
            percentile_95=stats["p95"],
            total_texts=total_texts,
            successful_texts=len(individual_results),
            failed_texts=len(errors),
            total_cost_input=total_cost_input,
            total_cost_output=total_cost_output,
            processing_time=processing_time,
            tokens_per_second=tokens_per_second,
            individual_results=individual_results if cfg.return_individual_results else [],
            errors=errors,
            cache_hits=cache_hits,
            model=self.model,
            timestamp=datetime.now()
        )
        
        return result
    
    def process_batch_chunked(
        self,
        texts: List[str],
        chunk_size: Optional[int] = None,
        max_workers: Optional[int] = None,
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        config: Optional[BatchConfig] = None
    ) -> BatchResult:
        """
        Process a large batch of texts in memory-efficient chunks.
        
        This method is ideal for processing very large datasets (10k+ texts)
        as it processes them in chunks to avoid memory issues.
        
        Args:
            texts: List of texts to process
            chunk_size: Size of each chunk (default from config)
            max_workers: Number of parallel workers per chunk
            show_progress: Whether to show progress
            progress_callback: Progress callback function
            config: Optional BatchConfig
        
        Returns:
            BatchResult with aggregated statistics across all chunks
        
        Examples:
            .. code-block:: python
            
                # Process 100k texts in chunks of 5000
                large_dataset = load_large_dataset()
                result = counter.process_batch_chunked(
                    large_dataset,
                    chunk_size=5000,
                    max_workers=4,
                    show_progress=True
                )
        """
        cfg = config or self.config
        chunk_sz = chunk_size or cfg.chunk_size
        
        # Split into chunks
        chunks = [texts[i:i + chunk_sz] for i in range(0, len(texts), chunk_sz)]
        total_chunks = len(chunks)
        
        if show_progress:
            print(f"Processing {len(texts)} texts in {total_chunks} chunks of {chunk_sz}")
        
        # Aggregate results
        all_individual_results: List[Tuple[int, int, float]] = []
        all_errors: Dict[int, str] = {}
        total_cache_hits = 0
        offset = 0
        
        start_time = time.time()
        
        for chunk_idx, chunk in enumerate(chunks):
            if show_progress:
                print(f"\n[Chunk {chunk_idx + 1}/{total_chunks}]")
            
            # Process chunk
            chunk_result = self.process_batch(
                chunk,
                max_workers=max_workers,
                show_progress=show_progress,
                progress_callback=progress_callback,
                config=cfg
            )
            
            # Aggregate results with offset
            for idx, tokens, cost in chunk_result.individual_results:
                all_individual_results.append((offset + idx, tokens, cost))
            
            for idx, error in chunk_result.errors.items():
                all_errors[offset + idx] = error
            
            total_cache_hits += chunk_result.cache_hits
            offset += len(chunk)
        
        # Calculate final statistics
        successful_tokens = [tokens for _, tokens, _ in all_individual_results]
        stats = self._calculate_statistics(successful_tokens)
        
        total_tokens = sum(successful_tokens)
        total_cost_input = sum(cost for _, _, cost in all_individual_results)
        total_cost_output = estimate_cost(
            total_tokens, self.model, input_tokens=False
        ) if cfg.estimate_costs else 0.0
        
        processing_time = time.time() - start_time
        tokens_per_second = total_tokens / processing_time if processing_time > 0 else 0
        
        result = BatchResult(
            total_tokens=total_tokens,
            avg_tokens=stats["avg"],
            min_tokens=stats["min"],
            max_tokens=stats["max"],
            median_tokens=stats["median"],
            std_dev=stats["std_dev"],
            percentile_25=stats["p25"],
            percentile_75=stats["p75"],
            percentile_95=stats["p95"],
            total_texts=len(texts),
            successful_texts=len(all_individual_results),
            failed_texts=len(all_errors),
            total_cost_input=total_cost_input,
            total_cost_output=total_cost_output,
            processing_time=processing_time,
            tokens_per_second=tokens_per_second,
            individual_results=all_individual_results if cfg.return_individual_results else [],
            errors=all_errors,
            cache_hits=total_cache_hits,
            model=self.model,
            timestamp=datetime.now()
        )
        
        return result
    
    def process_batch_streaming(
        self,
        texts: Iterator[str],
        max_workers: Optional[int] = None,
        show_progress: bool = False
    ) -> Iterator[Tuple[int, int, float]]:
        """
        Stream-process texts one at a time (memory efficient for generators).
        
        This method is useful when texts are generated on-the-fly or when
        you need to process results as they become available.
        
        Args:
            texts: Iterator/generator of texts
            max_workers: Number of parallel workers
            show_progress: Whether to show progress
        
        Yields:
            Tuples of (index, token_count, cost) for each processed text
        
        Examples:
            .. code-block:: python
            
                def text_generator():
                    for i in range(10000):
                        yield f"Generated text {i}"
                
                for idx, tokens, cost in counter.process_batch_streaming(text_generator()):
                    print(f"Text {idx}: {tokens} tokens, ${cost:.6f}")
        """
        workers = max_workers or self.config.max_workers or 1
        idx = 0
        
        if workers <= 1:
            # Sequential streaming
            for text in texts:
                try:
                    tokens, is_cache_hit = self._count_with_cache(text)
                    cost = estimate_cost(tokens, self.model, input_tokens=True) if self.config.estimate_costs else 0.0
                    
                    if show_progress:
                        print(f"\rProcessed: {idx + 1} texts", end="", flush=True)
                    
                    yield idx, tokens, cost
                    idx += 1
                except Exception as e:
                    if self.config.fail_on_error:
                        raise
                    # Skip errored text
                    idx += 1
        else:
            # Parallel streaming with buffer
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {}
                buffer_size = workers * 2
                
                # Initial buffer fill
                for text in texts:
                    if len(futures) >= buffer_size:
                        # Wait for one to complete
                        done, _ = as_completed(futures.keys()), None
                        for future in done:
                            result_idx = futures.pop(future)
                            try:
                                tokens, cost, _ = future.result()
                                if show_progress:
                                    print(f"\rProcessed: {result_idx + 1} texts", end="", flush=True)
                                yield result_idx, tokens, cost
                            except Exception as e:
                                if self.config.fail_on_error:
                                    raise
                            break
                    
                    # Submit new task
                    def process(t: str) -> Tuple[int, float, bool]:
                        tokens, is_cache = self._count_with_cache(t)
                        cost = estimate_cost(tokens, self.model, input_tokens=True) if self.config.estimate_costs else 0.0
                        return tokens, cost, is_cache
                    
                    future = executor.submit(process, text)
                    futures[future] = idx
                    idx += 1
                
                # Process remaining futures
                for future in as_completed(futures.keys()):
                    result_idx = futures[future]
                    try:
                        tokens, cost, _ = future.result()
                        if show_progress:
                            print(f"\rProcessed: {result_idx + 1} texts", end="", flush=True)
                        yield result_idx, tokens, cost
                    except Exception as e:
                        if self.config.fail_on_error:
                            raise
        
        if show_progress:
            print()  # New line
    
    def clear_cache(self):
        """Clear the token count cache."""
        with self._lock:
            self.cache.clear()
    
    def get_cache_size(self) -> int:
        """Get number of entries in cache."""
        with self._lock:
            return len(self.cache)


def process_batch_simple(
    texts: List[str],
    model: str,
    max_workers: Optional[int] = None,
    show_progress: bool = False
) -> BatchResult:
    """
    Quick function for simple batch processing without creating a counter instance.
    
    Args:
        texts: List of texts to process
        model: Model name for token counting
        max_workers: Number of parallel workers
        show_progress: Whether to show progress
    
    Returns:
        BatchResult with statistics
    
    Examples:
        .. code-block:: python
        
            from toksum.batch import process_batch_simple
            
            texts = ["Hello", "World", "Test"]
            result = process_batch_simple(texts, "gpt-4", max_workers=4)
            print(result.summary())
    """
    counter = BatchTokenCounter(model)
    return counter.process_batch(texts, max_workers=max_workers, show_progress=show_progress)


def compare_models_batch(
    texts: List[str],
    models: List[str],
    max_workers: Optional[int] = None
) -> Dict[str, BatchResult]:
    """
    Compare multiple models on the same batch of texts.
    
    Args:
        texts: List of texts to process
        models: List of model names to compare
        max_workers: Number of parallel workers
    
    Returns:
        Dictionary mapping model names to BatchResult objects
    
    Examples:
        .. code-block:: python
        
            from toksum.batch import compare_models_batch
            
            texts = ["Sample text 1", "Sample text 2"]
            models = ["gpt-4", "gpt-3.5-turbo", "claude-3-opus-20240229"]
            
            results = compare_models_batch(texts, models, max_workers=4)
            
            for model, result in results.items():
                print(f"\n{model}:")
                print(f"  Total tokens: {result.total_tokens}")
                print(f"  Avg tokens: {result.avg_tokens:.2f}")
                print(f"  Total cost: ${result.total_cost_input:.6f}")
    """
    results = {}
    
    for model in models:
        print(f"\nProcessing with {model}...")
        counter = BatchTokenCounter(model)
        result = counter.process_batch(texts, max_workers=max_workers, show_progress=True)
        results[model] = result
    
    return results

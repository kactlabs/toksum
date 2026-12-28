"""
Comprehensive Examples for Batch Processing API

This module demonstrates all features of the toksum batch processing API including:
- Basic batch processing
- Parallel processing with multiple workers
- Progress tracking and callbacks
- Chunked processing for large datasets
- Streaming processing for memory efficiency
- Caching and performance optimization
- Cross-model comparison
- Cost estimation and statistics

Run this file to see all examples in action:
    python examples/batch_usage.py
"""

import time
from toksum.batch import (
    BatchTokenCounter,
    BatchConfig,
    process_batch_simple,
    compare_models_batch,
)


def example_1_basic_batch():
    """Example 1: Basic batch processing."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Batch Processing")
    print("="*70)
    
    # Create sample texts
    texts = [
        "Hello, world!",
        "This is a test of batch token counting.",
        "The quick brown fox jumps over the lazy dog.",
        "Batch processing makes it easy to count tokens for multiple texts.",
        "toksum is a comprehensive Python library for token counting."
    ]
    
    # Create batch counter
    counter = BatchTokenCounter("gpt-4")
    
    # Process batch
    result = counter.process_batch(texts)
    
    # Display results
    print(f"\nProcessed {result.total_texts} texts")
    print(f"Total tokens: {result.total_tokens:,}")
    print(f"Average tokens per text: {result.avg_tokens:.2f}")
    print(f"Min tokens: {result.min_tokens}")
    print(f"Max tokens: {result.max_tokens}")
    print(f"Median tokens: {result.median_tokens:.2f}")
    print(f"Processing time: {result.processing_time:.3f}s")
    print(f"Throughput: {result.tokens_per_second:.2f} tokens/sec")


def example_2_parallel_processing():
    """Example 2: Parallel processing with multiple workers."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Parallel Processing")
    print("="*70)
    
    # Create a larger dataset
    texts = [f"Sample text number {i} for parallel processing." for i in range(50)]
    
    counter = BatchTokenCounter("gpt-3.5-turbo")
    
    # Process sequentially
    print("\n📊 Sequential processing (1 worker)...")
    start = time.time()
    result_seq = counter.process_batch(texts, max_workers=1)
    time_seq = time.time() - start
    
    # Clear cache for fair comparison
    counter.clear_cache()
    
    # Process in parallel
    print("📊 Parallel processing (4 workers)...")
    start = time.time()
    result_par = counter.process_batch(texts, max_workers=4)
    time_par = time.time() - start
    
    # Compare results
    print(f"\n📈 Results:")
    print(f"Sequential: {time_seq:.3f}s ({result_seq.tokens_per_second:.2f} tokens/sec)")
    print(f"Parallel:   {time_par:.3f}s ({result_par.tokens_per_second:.2f} tokens/sec)")
    print(f"Speedup:    {time_seq/time_par:.2f}x")


def example_3_progress_tracking():
    """Example 3: Progress tracking with callbacks."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Progress Tracking")
    print("="*70)
    
    texts = [f"Text number {i} for progress tracking demo." for i in range(20)]
    
    counter = BatchTokenCounter("gpt-4")
    
    # Custom progress callback
    def progress_callback(current, total, text):
        percent = (current / total) * 100
        bar_length = 40
        filled = int(bar_length * current / total)
        bar = "█" * filled + "░" * (bar_length - filled)
        print(f"\r[{bar}] {percent:.1f}% ({current}/{total}) | {text[:30]}...", end="", flush=True)
    
    print("\n🔄 Processing with progress tracking:")
    result = counter.process_batch(texts, progress_callback=progress_callback)
    print(f"\n✅ Complete! Processed {result.total_tokens:,} tokens in {result.processing_time:.2f}s")


def example_4_detailed_statistics():
    """Example 4: Comprehensive statistics."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Detailed Statistics")
    print("="*70)
    
    # Texts of varying lengths
    texts = [
        "Short",
        "Medium length text here.",
        "This is a longer text with more words and content to demonstrate statistical analysis.",
        "x",  # Very short
        "word " * 50,  # Very long
        "Another medium-ish text for variety.",
        "Statistical analysis is important.",
    ]
    
    counter = BatchTokenCounter("gpt-4")
    result = counter.process_batch(texts)
    
    print("\n📊 Statistical Analysis:")
    print(f"Total texts: {result.total_texts}")
    print(f"Total tokens: {result.total_tokens:,}")
    print(f"\n📈 Central Tendency:")
    print(f"  Mean:   {result.avg_tokens:.2f} tokens")
    print(f"  Median: {result.median_tokens:.2f} tokens")
    print(f"\n📏 Spread:")
    print(f"  Min:    {result.min_tokens} tokens")
    print(f"  Max:    {result.max_tokens} tokens")
    print(f"  Range:  {result.max_tokens - result.min_tokens} tokens")
    print(f"  Std Dev: {result.std_dev:.2f} tokens")
    print(f"\n📊 Percentiles:")
    print(f"  25th: {result.percentile_25:.2f} tokens")
    print(f"  50th: {result.median_tokens:.2f} tokens")
    print(f"  75th: {result.percentile_75:.2f} tokens")
    print(f"  95th: {result.percentile_95:.2f} tokens")


def example_5_cost_estimation():
    """Example 5: Cost estimation for batches."""
    print("\n" + "="*70)
    print("EXAMPLE 5: Cost Estimation")
    print("="*70)
    
    # Simulate a real-world scenario: processing customer reviews
    reviews = [
        "Great product! Highly recommend.",
        "Not satisfied with the quality. Expected better for the price.",
        "Excellent customer service and fast shipping.",
        "Average product, nothing special.",
        "Best purchase I've made this year! Five stars!",
    ] * 10  # 50 reviews total
    
    counter = BatchTokenCounter("gpt-4")
    result = counter.process_batch(reviews)
    
    print(f"\n💰 Cost Analysis for {result.total_texts} reviews:")
    print(f"Total tokens: {result.total_tokens:,}")
    print(f"Average per review: {result.avg_tokens:.2f} tokens")
    print(f"\n📊 Estimated Costs (USD):")
    print(f"  Input tokens:  ${result.total_cost_input:.6f}")
    print(f"  Output tokens: ${result.total_cost_output:.6f}")
    print(f"  Total cost:    ${result.total_cost_input + result.total_cost_output:.6f}")
    print(f"\n📈 Cost per review: ${(result.total_cost_input / result.total_texts):.6f}")


def example_6_chunked_processing():
    """Example 6: Memory-efficient chunked processing."""
    print("\n" + "="*70)
    print("EXAMPLE 6: Chunked Processing for Large Datasets")
    print("="*70)
    
    # Simulate a large dataset
    large_dataset = [f"Document {i}: This is sample content." for i in range(1000)]
    
    counter = BatchTokenCounter("gpt-3.5-turbo")
    
    print(f"\n📦 Processing {len(large_dataset)} texts in chunks...")
    result = counter.process_batch_chunked(
        large_dataset,
        chunk_size=200,
        max_workers=4,
        show_progress=True
    )
    
    print(f"\n✅ Results:")
    print(f"Total tokens: {result.total_tokens:,}")
    print(f"Average per document: {result.avg_tokens:.2f}")
    print(f"Processing time: {result.processing_time:.2f}s")
    print(f"Throughput: {result.tokens_per_second:.2f} tokens/sec")
    print(f"Documents/sec: {result.total_texts/result.processing_time:.2f}")


def example_7_caching_performance():
    """Example 7: Caching for improved performance."""
    print("\n" + "="*70)
    print("EXAMPLE 7: Caching Performance Benefits")
    print("="*70)
    
    # Dataset with many duplicates (common in real-world scenarios)
    unique_texts = [
        "Common question: How do I reset my password?",
        "Common question: What are your business hours?",
        "Common question: How do I contact support?",
    ]
    
    # Create dataset with duplicates
    texts = []
    for _ in range(20):
        texts.extend(unique_texts)
    
    print(f"\n📊 Processing {len(texts)} texts ({len(unique_texts)} unique)")
    
    # With caching
    config_cache = BatchConfig(enable_cache=True)
    counter_cache = BatchTokenCounter("gpt-4", config=config_cache)
    
    start = time.time()
    result_cache = counter_cache.process_batch(texts)
    time_cache = time.time() - start
    
    # Without caching
    config_no_cache = BatchConfig(enable_cache=False)
    counter_no_cache = BatchTokenCounter("gpt-4", config=config_no_cache)
    
    start = time.time()
    result_no_cache = counter_no_cache.process_batch(texts)
    time_no_cache = time.time() - start
    
    print(f"\n📈 Results:")
    print(f"With cache:    {time_cache:.3f}s | Cache hits: {result_cache.cache_hits}")
    print(f"Without cache: {time_no_cache:.3f}s | Cache hits: {result_no_cache.cache_hits}")
    print(f"Speedup:       {time_no_cache/time_cache:.2f}x")
    print(f"Cache size:    {counter_cache.get_cache_size()} entries")


def example_8_streaming_processing():
    """Example 8: Streaming processing for generators."""
    print("\n" + "="*70)
    print("EXAMPLE 8: Streaming Processing")
    print("="*70)
    
    # Simulate a text generator (e.g., reading from a file line by line)
    def text_generator():
        """Generate texts on-the-fly."""
        for i in range(15):
            yield f"Streaming text {i}: This is generated on demand."
            time.sleep(0.05)  # Simulate some delay
    
    counter = BatchTokenCounter("gpt-4")
    
    print("\n🔄 Processing streaming data...")
    results = []
    for idx, tokens, cost in counter.process_batch_streaming(text_generator(), show_progress=True):
        results.append((idx, tokens, cost))
    
    print(f"\n✅ Processed {len(results)} texts")
    total_tokens = sum(tokens for _, tokens, _ in results)
    total_cost = sum(cost for _, _, cost in results)
    print(f"Total tokens: {total_tokens:,}")
    print(f"Total cost: ${total_cost:.6f}")


def example_9_model_comparison():
    """Example 9: Compare multiple models on same batch."""
    print("\n" + "="*70)
    print("EXAMPLE 9: Cross-Model Comparison")
    print("="*70)
    
    texts = [
        "Compare token counts across different models.",
        "This helps understand how different tokenizers work.",
        "Some models may be more efficient than others.",
    ]
    
    models = ["gpt-4", "gpt-3.5-turbo", "claude-3-opus-20240229", "gemini-pro"]
    
    print(f"\n📊 Comparing {len(models)} models on {len(texts)} texts...\n")
    
    results = compare_models_batch(texts, models, max_workers=2)
    
    # Display comparison
    print(f"\n{'Model':<30} {'Tokens':<10} {'Avg':<8} {'Cost (USD)':<12}")
    print("-" * 70)
    
    for model, result in results.items():
        avg = result.avg_tokens
        cost = result.total_cost_input
        print(f"{model:<30} {result.total_tokens:<10} {avg:<8.2f} ${cost:<11.6f}")


def example_10_simple_function():
    """Example 10: Quick processing with simple function."""
    print("\n" + "="*70)
    print("EXAMPLE 10: Simple Function Interface")
    print("="*70)
    
    texts = ["Quick processing", "No need to create counter instance", "Just call the function"]
    
    print("\n⚡ Using process_batch_simple()...")
    result = process_batch_simple(texts, "gpt-4", max_workers=2, show_progress=True)
    
    print(f"\n✅ Results:")
    print(f"Total tokens: {result.total_tokens}")
    print(f"Average: {result.avg_tokens:.2f}")
    print(f"Time: {result.processing_time:.3f}s")


def example_11_individual_results():
    """Example 11: Working with individual results."""
    print("\n" + "="*70)
    print("EXAMPLE 11: Individual Results Analysis")
    print("="*70)
    
    texts = [
        "First document",
        "Second document with more content and words",
        "Third",
        "Fourth document here",
        "Fifth document with the most content and information to analyze"
    ]
    
    counter = BatchTokenCounter("gpt-4")
    result = counter.process_batch(texts)
    
    print(f"\n📄 Individual Results:")
    print(f"{'Index':<8} {'Tokens':<10} {'Cost (USD)':<12} {'Text Preview'}")
    print("-" * 70)
    
    for idx, tokens, cost in result.individual_results:
        text_preview = texts[idx][:40] + "..." if len(texts[idx]) > 40 else texts[idx]
        print(f"{idx:<8} {tokens:<10} ${cost:<11.6f} {text_preview}")


def example_12_error_handling():
    """Example 12: Error handling and partial results."""
    print("\n" + "="*70)
    print("EXAMPLE 12: Error Handling")
    print("="*70)
    
    # Mix of valid and invalid texts
    texts = [
        "Valid text one",
        "Valid text two",
        "",  # Empty string (should handle gracefully)
        "Valid text three",
        "Valid text four",
    ]
    
    counter = BatchTokenCounter("gpt-4")
    
    print("\n🔍 Processing batch with potential issues...")
    result = counter.process_batch(texts)
    
    print(f"\n📊 Results:")
    print(f"Total texts: {result.total_texts}")
    print(f"Successful: {result.successful_texts}")
    print(f"Failed: {result.failed_texts}")
    
    if result.errors:
        print(f"\n⚠️  Errors encountered:")
        for idx, error in result.errors.items():
            print(f"  Index {idx}: {error}")
    else:
        print("\n✅ All texts processed successfully!")


def example_13_custom_config():
    """Example 13: Custom configuration."""
    print("\n" + "="*70)
    print("EXAMPLE 13: Custom Configuration")
    print("="*70)
    
    texts = [f"Config test text {i}" for i in range(10)]
    
    # Create custom configuration
    config = BatchConfig(
        max_workers=4,
        chunk_size=5,
        show_progress=True,
        enable_cache=True,
        estimate_costs=True,
        return_individual_results=False  # Don't store individual results
    )
    
    counter = BatchTokenCounter("gpt-3.5-turbo", config=config)
    
    print("\n⚙️  Processing with custom configuration...")
    print(f"Workers: {config.max_workers}")
    print(f"Chunk size: {config.chunk_size}")
    print(f"Caching: {config.enable_cache}")
    
    result = counter.process_batch(texts)
    
    print(f"\n✅ Results:")
    print(f"Total tokens: {result.total_tokens}")
    print(f"Individual results stored: {len(result.individual_results)}")


def example_14_summary_report():
    """Example 14: Comprehensive summary report."""
    print("\n" + "="*70)
    print("EXAMPLE 14: Comprehensive Summary Report")
    print("="*70)
    
    texts = [
        "Generate a comprehensive report.",
        "Include all statistics and metrics.",
        "This is useful for analysis and decision-making.",
    ] * 5
    
    counter = BatchTokenCounter("gpt-4")
    result = counter.process_batch(texts)
    
    # Print the full summary
    print(result.summary())
    
    # Also get as dictionary for programmatic access
    result_dict = result.to_dict()
    print(f"📋 Success rate: {result_dict['success_rate']*100:.1f}%")


def run_all_examples():
    """Run all examples."""
    print("\n" + "="*70)
    print("🚀 TOKSUM BATCH PROCESSING API - COMPREHENSIVE EXAMPLES")
    print("="*70)
    
    examples = [
        example_1_basic_batch,
        example_2_parallel_processing,
        example_3_progress_tracking,
        example_4_detailed_statistics,
        example_5_cost_estimation,
        example_6_chunked_processing,
        example_7_caching_performance,
        example_8_streaming_processing,
        example_9_model_comparison,
        example_10_simple_function,
        example_11_individual_results,
        example_12_error_handling,
        example_13_custom_config,
        example_14_summary_report,
    ]
    
    for i, example in enumerate(examples, 1):
        try:
            example()
            time.sleep(0.5)  # Brief pause between examples
        except Exception as e:
            print(f"\n❌ Error in example {i}: {e}")
    
    print("\n" + "="*70)
    print("✅ ALL EXAMPLES COMPLETED")
    print("="*70)


if __name__ == "__main__":
    run_all_examples()

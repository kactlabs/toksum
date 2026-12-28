"""
Batch Token Counting Example - Legacy Version

⚠️  DEPRECATED: This is the legacy batch processing approach.

For production use, please use the new Batch Processing API:
    from toksum.batch import BatchTokenCounter, process_batch_simple

The new API provides:
    ✅ Parallel processing with configurable workers
    ✅ Detailed statistics (min, max, avg, percentiles)
    ✅ Progress tracking with callbacks
    ✅ Memory-efficient chunked processing
    ✅ Automatic caching for performance
    ✅ Comprehensive cost estimation
    ✅ Error handling with partial results

Migration Guide:
    
    OLD WAY (this file):
        text_counts = [toksum.count_tokens(text, model="gpt-3.5-turbo") for text in texts]
    
    NEW WAY (recommended):
        from toksum.batch import BatchTokenCounter
        
        counter = BatchTokenCounter("gpt-3.5-turbo")
        result = counter.process_batch(texts, max_workers=4)
        
        print(result.summary())
        # Detailed statistics automatically included!
    
    QUICK WAY:
        from toksum.batch import process_batch_simple
        
        result = process_batch_simple(texts, "gpt-3.5-turbo", max_workers=4)
        print(f"Total: {result.total_tokens}, Avg: {result.avg_tokens:.2f}")

For complete examples, see: examples/batch_usage.py
"""

import toksum
from toksum.batch import BatchTokenCounter, process_batch_simple

print("="*70)
print("LEGACY BATCH TOKEN COUNTING (Simple)")
print("="*70)

# Legacy approach - still works but limited
texts = ["Hello", "This is a test", "count the words"]
text_counts = [toksum.count_tokens(text, model="gpt-3.5-turbo") for text in texts]
print("\nLegacy method:")
print("Batch Token Counting:", text_counts)

print("\n" + "="*70)
print("NEW BATCH PROCESSING API (Recommended)")
print("="*70)

# New approach - much more powerful
print("\nUsing new BatchTokenCounter:")
counter = BatchTokenCounter("gpt-3.5-turbo")
result = counter.process_batch(texts)

print(f"\n✅ Results:")
print(f"   Total tokens: {result.total_tokens}")
print(f"   Average: {result.avg_tokens:.2f}")
print(f"   Min: {result.min_tokens}, Max: {result.max_tokens}")
print(f"   Processing time: {result.processing_time:.3f}s")
print(f"   Estimated cost: ${result.total_cost_input:.6f}")

print("\n" + "="*70)
print("QUICK FUNCTION (Simplest)")
print("="*70)

# Quickest way - single function call
print("\nUsing process_batch_simple:")
result_simple = process_batch_simple(texts, "gpt-3.5-turbo")
print(f"   Total: {result_simple.total_tokens} tokens")
print(f"   Average: {result_simple.avg_tokens:.2f} tokens")

print("\n" + "="*70)
print("\n💡 TIP: Run 'python examples/batch_usage.py' for comprehensive examples!")
print("="*70)  
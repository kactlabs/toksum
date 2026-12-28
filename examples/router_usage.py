"""
Multi-Model Fallback System Examples

This module demonstrates the IntelligentRouter class for automatic model
selection, cost optimization, and fallback handling. The router analyzes
queries and selects the most appropriate model based on complexity,
cost constraints, and performance requirements.

Run this file to see comprehensive examples:
    python examples/router_usage.py
"""

from toksum.router import (
    IntelligentRouter,
    ModelTier,
    RoutingStrategy,
    get_model_capabilities,
    compare_models
)


def example_1_basic_routing():
    """Example 1: Basic routing with automatic model selection."""
    print("=" * 70)
    print("Example 1: Basic Routing")
    print("=" * 70)
    
    router = IntelligentRouter()
    
    # Test queries of varying complexity
    test_queries = [
        "What is 2+2?",
        "Explain the difference between Python lists and tuples.",
        "Write a detailed analysis of the time complexity of quicksort algorithm with examples.",
        "Analyze this codebase and suggest architectural improvements. Consider scalability, maintainability, and performance."
    ]
    
    for i, query in enumerate(test_queries, 1):
        model = router.route_query(query)
        print(f"\nQuery {i}: {query[:60]}...")
        print(f"Selected Model: {model}")
    
    print()


def example_2_routing_with_metadata():
    """Example 2: Routing with detailed decision metadata."""
    print("=" * 70)
    print("Example 2: Routing with Detailed Metadata")
    print("=" * 70)
    
    router = IntelligentRouter(strategy=RoutingStrategy.BALANCED)
    
    query = "Implement a binary search tree in Python with insert, delete, and search operations. Include comprehensive error handling and documentation."
    
    decision = router.route_with_metadata(query)
    
    print(f"\nQuery: {query}\n")
    print(f"Selected Model: {decision.selected_model}")
    print(f"Tier: {decision.tier.value}")
    print(f"Estimated Tokens: {decision.estimated_tokens}")
    print(f"Estimated Cost: ${decision.estimated_cost:.6f}")
    print(f"Confidence: {decision.confidence:.2f}")
    print(f"Reasoning: {decision.reasoning}")
    print(f"Fallback Models: {', '.join(decision.fallback_models)}")
    print(f"\nComplexity Metrics:")
    for key, value in decision.metrics.items():
        print(f"  {key}: {value}")
    print()


def example_3_cost_optimized_routing():
    """Example 3: Cost-optimized routing strategy."""
    print("=" * 70)
    print("Example 3: Cost-Optimized Routing")
    print("=" * 70)
    
    # Create cost-optimized router
    router = IntelligentRouter(
        strategy=RoutingStrategy.COST_OPTIMIZED,
        default_tier=ModelTier.ECONOMY
    )
    
    queries = [
        "Simple question: What's the capital of France?",
        "Medium complexity: Explain how neural networks work.",
        "High complexity: Design a distributed system for processing 1M+ requests/sec."
    ]
    
    total_cost = 0.0
    
    print("\nCost-Optimized Model Selection:\n")
    for query in queries:
        decision = router.route_with_metadata(query)
        total_cost += decision.estimated_cost
        
        print(f"Query: {query[:50]}...")
        print(f"  Model: {decision.selected_model}")
        print(f"  Tier: {decision.tier.value}")
        print(f"  Cost: ${decision.estimated_cost:.6f}")
        print()
    
    print(f"Total Estimated Cost: ${total_cost:.6f}\n")


def example_4_performance_optimized_routing():
    """Example 4: Performance-optimized routing strategy."""
    print("=" * 70)
    print("Example 4: Performance-Optimized Routing")
    print("=" * 70)
    
    # Create performance-optimized router
    router = IntelligentRouter(
        strategy=RoutingStrategy.PERFORMANCE_OPTIMIZED,
        default_tier=ModelTier.ULTRA
    )
    
    queries = [
        "Simple: What is Python?",
        "Complex: Provide a comprehensive analysis of quantum computing applications in cryptography."
    ]
    
    print("\nPerformance-Optimized Model Selection:\n")
    for query in queries:
        decision = router.route_with_metadata(query)
        
        print(f"Query: {query[:50]}...")
        print(f"  Model: {decision.selected_model}")
        print(f"  Tier: {decision.tier.value}")
        print(f"  Cost: ${decision.estimated_cost:.6f}")
        print()


def example_5_budget_management():
    """Example 5: Budget-aware routing with limits."""
    print("=" * 70)
    print("Example 5: Budget Management")
    print("=" * 70)
    
    # Create router with budget constraints
    router = IntelligentRouter(
        budget_limit=1.0,  # $1 total budget
        max_cost_per_query=0.05,  # $0.05 per query max
        strategy=RoutingStrategy.BALANCED
    )
    
    test_queries = [
        "What is machine learning?",
        "Explain neural networks in detail with examples.",
        "Write a complete tutorial on deep learning.",
        "Provide comprehensive analysis of transformer architecture." * 50,  # Very long query
    ]
    
    print(f"\nInitial Budget: ${router.budget_limit:.2f}\n")
    
    for i, query in enumerate(test_queries, 1):
        print(f"Query {i}: {query[:50]}...")
        
        if router.can_afford(query):
            decision = router.route_with_metadata(query)
            router.track_usage(query, decision.selected_model)
            
            print(f"  ✓ Model: {decision.selected_model}")
            print(f"  ✓ Cost: ${decision.estimated_cost:.6f}")
            print(f"  ✓ Remaining Budget: ${router.get_remaining_budget():.6f}")
        else:
            print(f"  ✗ REJECTED - Exceeds budget constraints")
            remaining = router.get_remaining_budget()
            if remaining:
                print(f"  ✗ Remaining Budget: ${remaining:.6f}")
        print()
    
    # Show final metrics
    metrics = router.get_metrics_summary()
    print("Final Metrics:")
    print(f"  Total Queries: {metrics['total_queries']}")
    print(f"  Successful Routes: {metrics['successful_routes']}")
    print(f"  Budget Exceeded Count: {metrics['budget_exceeded_count']}")
    print(f"  Total Spent: ${metrics['spent_budget']:.6f}")
    print(f"  Remaining Budget: ${metrics['remaining_budget']:.6f}")
    print()


def example_6_fallback_chain():
    """Example 6: Fallback chain generation."""
    print("=" * 70)
    print("Example 6: Fallback Chain")
    print("=" * 70)
    
    router = IntelligentRouter(
        enable_fallback=True,
        fallback_chain_length=4
    )
    
    query = "Analyze this code for security vulnerabilities and suggest improvements."
    
    decision = router.route_with_metadata(query)
    
    print(f"\nQuery: {query}\n")
    print(f"Primary Model: {decision.selected_model}")
    print(f"Tier: {decision.tier.value}")
    print(f"\nFallback Chain (in priority order):")
    for i, fallback in enumerate(decision.fallback_models, 1):
        cap = get_model_capabilities(fallback)
        print(f"  {i}. {fallback}")
        if cap:
            print(f"     - Tier: {cap.tier.value}")
            print(f"     - Provider: {cap.provider}")
            print(f"     - Strengths: {', '.join(cap.strengths)}")
    print()


def example_7_model_comparison():
    """Example 7: Compare multiple models for a query."""
    print("=" * 70)
    print("Example 7: Model Comparison")
    print("=" * 70)
    
    query = "Explain how transformers work in natural language processing with detailed examples."
    
    models_to_compare = [
        "gpt-3.5-turbo",
        "gpt-4o-mini",
        "gpt-4",
        "claude-3-haiku-20240307",
        "claude-3-sonnet-20240229",
        "claude-3-opus-20240229"
    ]
    
    results = compare_models(query, models_to_compare)
    
    print(f"\nQuery: {query}\n")
    print("Model Comparison (sorted by cost):\n")
    print(f"{'Model':<35} {'Tokens':<10} {'Cost':<12} {'Tier':<12} {'Provider':<12}")
    print("-" * 85)
    
    for result in results:
        if "error" not in result:
            print(f"{result['model']:<35} {result['tokens']:<10} ${result['cost']:<11.6f} {result['tier']:<12} {result['provider']:<12}")
        else:
            print(f"{result['model']:<35} ERROR: {result['error']}")
    print()


def example_8_metrics_tracking():
    """Example 8: Comprehensive metrics tracking."""
    print("=" * 70)
    print("Example 8: Metrics Tracking")
    print("=" * 70)
    
    router = IntelligentRouter(
        budget_limit=5.0,
        strategy=RoutingStrategy.BALANCED
    )
    
    # Simulate multiple queries
    queries = [
        "What is Python?",
        "Explain object-oriented programming.",
        "Design a scalable microservices architecture.",
        "What is 5+5?",
        "Implement a REST API in Python.",
        "Analyze the performance of different sorting algorithms.",
        "What is the weather like?",
        "Create a machine learning model for classification."
    ]
    
    print("\nProcessing queries and tracking metrics...\n")
    
    for query in queries:
        if router.can_afford(query):
            decision = router.route_with_metadata(query)
            router.track_usage(query, decision.selected_model)
    
    # Get comprehensive metrics
    metrics = router.get_metrics_summary()
    
    print("=" * 50)
    print("METRICS SUMMARY")
    print("=" * 50)
    print(f"\nOverall Statistics:")
    print(f"  Total Queries: {metrics['total_queries']}")
    print(f"  Successful Routes: {metrics['successful_routes']}")
    print(f"  Failed Routes: {metrics['failed_routes']}")
    print(f"  Average Cost per Query: ${metrics['avg_cost_per_query']:.6f}")
    
    print(f"\nBudget Information:")
    print(f"  Total Budget: $5.00")
    print(f"  Total Spent: ${metrics['spent_budget']:.6f}")
    if metrics['remaining_budget'] is not None:
        print(f"  Remaining: ${metrics['remaining_budget']:.6f}")
    print(f"  Budget Exceeded Count: {metrics['budget_exceeded_count']}")
    
    print(f"\nModel Usage:")
    for model, count in sorted(metrics['model_usage'].items(), key=lambda x: x[1], reverse=True):
        percentage = (count / metrics['total_queries']) * 100
        print(f"  {model}: {count} queries ({percentage:.1f}%)")
    
    print(f"\nTier Distribution:")
    for tier, count in sorted(metrics['tier_usage'].items(), key=lambda x: x[1], reverse=True):
        percentage = (count / metrics['total_queries']) * 100
        print(f"  {tier}: {count} queries ({percentage:.1f}%)")
    print()


def example_9_model_capabilities():
    """Example 9: Explore model capabilities."""
    print("=" * 70)
    print("Example 9: Model Capabilities")
    print("=" * 70)
    
    models = ["gpt-4", "claude-3-opus-20240229", "gemini-1.5-pro", "llama-3.1-405b"]
    
    print("\nDetailed Model Capabilities:\n")
    
    for model in models:
        cap = get_model_capabilities(model)
        if cap:
            print(f"{cap.name}:")
            print(f"  Provider: {cap.provider}")
            print(f"  Tier: {cap.tier.value}")
            print(f"  Max Tokens: {cap.max_tokens:,}")
            print(f"  Strengths: {', '.join(cap.strengths)}")
            print(f"  Cost (per 1M tokens):")
            print(f"    - Input: ${cap.cost_input:.2f}")
            print(f"    - Output: ${cap.cost_output:.2f}")
            print(f"  Avg Latency: {cap.avg_latency}s")
            print(f"  Vision Support: {'✓' if cap.supports_vision else '✗'}")
            print(f"  Function Calling: {'✓' if cap.supports_function_calling else '✗'}")
            print()


def example_10_real_world_scenario():
    """Example 10: Real-world chatbot scenario."""
    print("=" * 70)
    print("Example 10: Real-World Chatbot Scenario")
    print("=" * 70)
    
    # Chatbot with $10 daily budget
    router = IntelligentRouter(
        budget_limit=10.0,
        max_cost_per_query=0.20,
        strategy=RoutingStrategy.COST_OPTIMIZED,
        enable_fallback=True
    )
    
    # Simulate conversation
    conversation = [
        ("user", "Hi, how are you?"),
        ("user", "Can you help me with Python?"),
        ("user", "Explain how decorators work in Python with detailed examples."),
        ("user", "Now create a custom decorator for caching function results."),
        ("user", "Review this code and suggest optimizations: " + "def fib(n): return fib(n-1) + fib(n-2) if n > 1 else n" * 10),
        ("user", "Thanks!"),
    ]
    
    print("\nSimulating Chatbot Conversation:\n")
    print(f"Daily Budget: ${router.budget_limit:.2f}\n")
    
    for i, (role, message) in enumerate(conversation, 1):
        print(f"[Turn {i}] User: {message[:60]}...")
        
        if router.can_afford(message):
            decision = router.route_with_metadata(message)
            router.track_usage(message, decision.selected_model)
            
            print(f"  → Routing to: {decision.selected_model} ({decision.tier.value})")
            print(f"  → Tokens: {decision.estimated_tokens}, Cost: ${decision.estimated_cost:.6f}")
            print(f"  → Remaining Budget: ${router.get_remaining_budget():.6f}")
        else:
            print(f"  ✗ Request rejected - budget exceeded")
        print()
    
    # Final summary
    metrics = router.get_metrics_summary()
    print("Session Summary:")
    print(f"  Total Turns: {metrics['total_queries']}")
    print(f"  Total Cost: ${metrics['spent_budget']:.6f}")
    print(f"  Remaining Budget: ${metrics['remaining_budget']:.6f}")
    print(f"  Average Cost per Turn: ${metrics['avg_cost_per_query']:.6f}")
    print()


def main():
    """Run all examples."""
    examples = [
        example_1_basic_routing,
        example_2_routing_with_metadata,
        example_3_cost_optimized_routing,
        example_4_performance_optimized_routing,
        example_5_budget_management,
        example_6_fallback_chain,
        example_7_model_comparison,
        example_8_metrics_tracking,
        example_9_model_capabilities,
        example_10_real_world_scenario,
    ]
    
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "MULTI-MODEL FALLBACK SYSTEM EXAMPLES" + " " * 16 + "║")
    print("╚" + "═" * 68 + "╝")
    print("\n")
    
    for i, example_func in enumerate(examples, 1):
        example_func()
        if i < len(examples):
            input("Press Enter to continue to next example...")
            print("\n")
    
    print("=" * 70)
    print("All examples completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()

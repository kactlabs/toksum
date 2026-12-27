#!/usr/bin/env python3
"""
Interactive Router Demo

A simple interactive demonstration of the Multi-Model Fallback System.
Run this to see the router in action with your own queries.

Usage:
    python examples/router_demo.py
"""

from toksum.router import (
    IntelligentRouter,
    RoutingStrategy,
    ModelTier,
    get_model_capabilities,
    compare_models
)


def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def print_decision(decision):
    """Print a routing decision in a formatted way."""
    cap = get_model_capabilities(decision.selected_model)
    
    print(f"✓ Selected Model: {decision.selected_model}")
    print(f"  Provider: {cap.provider}")
    print(f"  Tier: {decision.tier.value}")
    print(f"  Estimated Tokens: {decision.estimated_tokens}")
    print(f"  Estimated Cost: ${decision.estimated_cost:.6f}")
    print(f"  Complexity Score: {decision.metrics['complexity_score']:.2f}")
    
    if decision.metrics['requires_code']:
        print(f"  🔧 Code capability required")
    if decision.metrics['requires_reasoning']:
        print(f"  🧠 Reasoning capability required")
    if decision.metrics['requires_vision']:
        print(f"  👁️  Vision capability required")
    
    print(f"  Confidence: {decision.confidence:.0%}")
    
    if decision.fallback_models:
        print(f"\n  Fallback Chain:")
        for i, fallback in enumerate(decision.fallback_models, 1):
            fallback_cap = get_model_capabilities(fallback)
            print(f"    {i}. {fallback} ({fallback_cap.tier.value})")


def demo_basic_routing():
    """Demo 1: Basic routing with different query types."""
    print_header("Demo 1: Basic Routing")
    
    router = IntelligentRouter()
    
    test_cases = [
        ("Simple", "What is 2+2?"),
        ("Medium", "Explain how Python decorators work."),
        ("Complex", "Design a scalable microservices architecture with event sourcing and CQRS patterns. Include detailed implementation considerations."),
        ("Code", "Debug this Python code: def fib(n): return fib(n-1) + fib(n-2)"),
    ]
    
    for category, query in test_cases:
        print(f"[{category}] Query: {query[:60]}...")
        decision = router.route_with_metadata(query)
        print_decision(decision)
        print()


def demo_strategy_comparison():
    """Demo 2: Compare different routing strategies."""
    print_header("Demo 2: Strategy Comparison")
    
    query = "Explain how neural networks learn from data with backpropagation."
    
    strategies = [
        (RoutingStrategy.COST_OPTIMIZED, "Cost-Optimized"),
        (RoutingStrategy.BALANCED, "Balanced"),
        (RoutingStrategy.PERFORMANCE_OPTIMIZED, "Performance-Optimized"),
        (RoutingStrategy.FASTEST, "Fastest"),
    ]
    
    print(f"Query: {query}\n")
    
    for strategy, name in strategies:
        router = IntelligentRouter(strategy=strategy)
        decision = router.route_with_metadata(query)
        
        print(f"{name:25} → {decision.selected_model:30} (${decision.estimated_cost:.6f})")
    
    print()


def demo_budget_control():
    """Demo 3: Budget control demonstration."""
    print_header("Demo 3: Budget Control")
    
    router = IntelligentRouter(
        budget_limit=0.10,  # $0.10 budget
        max_cost_per_query=0.02,
        strategy=RoutingStrategy.COST_OPTIMIZED
    )
    
    queries = [
        "Hello!",
        "What is machine learning?",
        "Explain deep learning in detail.",
        "Write comprehensive documentation for a REST API.",
        "Analyze this codebase: " + "code " * 1000  # Very long
    ]
    
    print(f"Budget: ${router.budget_limit:.2f}")
    print(f"Max per query: ${router.max_cost_per_query:.2f}\n")
    
    for i, query in enumerate(queries, 1):
        print(f"Query {i}: {query[:50]}...")
        
        if router.can_afford(query):
            decision = router.route_with_metadata(query)
            router.track_usage(query, decision.selected_model)
            
            print(f"  ✓ Routed to: {decision.selected_model}")
            print(f"  ✓ Cost: ${decision.estimated_cost:.6f}")
            print(f"  ✓ Remaining: ${router.get_remaining_budget():.6f}")
        else:
            remaining = router.get_remaining_budget()
            print(f"  ✗ REJECTED - Budget constraint")
            if remaining is not None:
                print(f"  ✗ Remaining: ${remaining:.6f}")
        print()
    
    metrics = router.get_metrics_summary()
    print(f"Final: {metrics['successful_routes']}/{len(queries)} queries processed")
    print(f"Total cost: ${metrics['total_cost']:.6f}")
    print()


def demo_model_comparison():
    """Demo 4: Model comparison for a query."""
    print_header("Demo 4: Model Comparison")
    
    query = "Implement a binary search tree in Python with insert, delete, and search methods."
    
    print(f"Query: {query}\n")
    
    models = [
        "gpt-3.5-turbo",
        "gpt-4o-mini",
        "gpt-4",
        "claude-3-haiku-20240307",
        "claude-3-sonnet-20240229",
        "claude-3-opus-20240229",
    ]
    
    results = compare_models(query, models)
    
    print(f"{'Model':<35} {'Tokens':<10} {'Cost':<15} {'Tier':<12}")
    print("-" * 75)
    
    for result in results:
        if "error" not in result:
            print(f"{result['model']:<35} {result['tokens']:<10} ${result['cost']:<14.6f} {result['tier']:<12}")
    
    print()


def demo_interactive():
    """Demo 5: Interactive mode."""
    print_header("Demo 5: Interactive Mode")
    
    router = IntelligentRouter(
        strategy=RoutingStrategy.BALANCED,
        enable_fallback=True,
        budget_limit=1.0
    )
    
    print("Enter your queries (or 'quit' to exit, 'metrics' to see stats, 'help' for commands)")
    print(f"Budget: ${router.budget_limit:.2f}\n")
    
    while True:
        try:
            query = input("Query> ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if query.lower() == 'metrics':
                metrics = router.get_metrics_summary()
                print(f"\nMetrics Summary:")
                print(f"  Total Queries: {metrics['total_queries']}")
                print(f"  Total Cost: ${metrics['total_cost']:.6f}")
                print(f"  Remaining Budget: ${metrics['remaining_budget']:.6f}")
                print(f"  Avg Cost/Query: ${metrics['avg_cost_per_query']:.6f}")
                print()
                continue
            
            if query.lower() == 'help':
                print(f"\nCommands:")
                print(f"  quit/exit/q - Exit the demo")
                print(f"  metrics - Show usage metrics")
                print(f"  help - Show this help")
                print(f"  <any text> - Route the query\n")
                continue
            
            if router.can_afford(query):
                decision = router.route_with_metadata(query)
                print()
                print_decision(decision)
                print()
                router.track_usage(query, decision.selected_model)
            else:
                print(f"\n✗ Query rejected - budget exceeded")
                print(f"  Remaining: ${router.get_remaining_budget():.6f}\n")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\n\nGoodbye!")
            break


def main():
    """Run all demos."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 18 + "MULTI-MODEL ROUTER DEMO" + " " * 25 + "║")
    print("╚" + "═" * 68 + "╝")
    
    demos = [
        ("1", "Basic Routing", demo_basic_routing),
        ("2", "Strategy Comparison", demo_strategy_comparison),
        ("3", "Budget Control", demo_budget_control),
        ("4", "Model Comparison", demo_model_comparison),
        ("5", "Interactive Mode", demo_interactive),
    ]
    
    print("\nAvailable Demos:")
    for num, name, _ in demos:
        print(f"  {num}. {name}")
    print("  all. Run all demos")
    print("  q. Quit")
    
    while True:
        try:
            choice = input("\nSelect demo (1-5, 'all', or 'q'): ").strip().lower()
            
            if choice in ['q', 'quit', 'exit']:
                print("Goodbye!")
                break
            
            if choice == 'all':
                for _, _, demo_func in demos:
                    demo_func()
                    input("\nPress Enter to continue...")
                print("\n✓ All demos completed!")
                break
            
            # Find and run selected demo
            for num, _, demo_func in demos:
                if choice == num:
                    demo_func()
                    break
            else:
                print("Invalid choice. Please select 1-5, 'all', or 'q'")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\n\nGoodbye!")
            break


if __name__ == "__main__":
    main()

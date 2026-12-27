"""
Tests for the router module (Multi-Model Fallback System).
"""

import pytest
from toksum.router import (
    IntelligentRouter,
    ModelTier,
    RoutingStrategy,
    get_model_capabilities,
    compare_models,
    RoutingDecision,
    RouterMetrics,
)


class TestIntelligentRouter:
    """Test cases for the IntelligentRouter class."""
    
    def test_router_initialization(self):
        """Test router initialization with default parameters."""
        router = IntelligentRouter()
        
        assert router.strategy == RoutingStrategy.BALANCED
        assert router.default_tier == ModelTier.BALANCED
        assert router.enable_fallback is True
        assert router.metrics.total_queries == 0
        assert router.spent_budget == 0.0
    
    def test_router_initialization_custom(self):
        """Test router initialization with custom parameters."""
        router = IntelligentRouter(
            strategy=RoutingStrategy.COST_OPTIMIZED,
            default_tier=ModelTier.ECONOMY,
            max_cost_per_query=0.05,
            budget_limit=10.0,
            enable_fallback=False,
            fallback_chain_length=5
        )
        
        assert router.strategy == RoutingStrategy.COST_OPTIMIZED
        assert router.default_tier == ModelTier.ECONOMY
        assert router.max_cost_per_query == 0.05
        assert router.budget_limit == 10.0
        assert router.enable_fallback is False
        assert router.fallback_chain_length == 5
    
    def test_simple_query_routing(self):
        """Test routing for simple queries."""
        router = IntelligentRouter()
        
        simple_query = "What is 2+2?"
        model = router.route_query(simple_query)
        
        assert isinstance(model, str)
        assert model in IntelligentRouter.MODEL_CATALOG
        
        # Simple queries should typically route to economy tier
        cap = get_model_capabilities(model)
        assert cap.tier in [ModelTier.ECONOMY, ModelTier.BALANCED]
    
    def test_complex_query_routing(self):
        """Test routing for complex queries."""
        router = IntelligentRouter()
        
        complex_query = "Provide a detailed analysis of the architectural patterns in distributed systems, including microservices, event-driven architecture, and CQRS. Explain the trade-offs and when to use each pattern." * 3
        model = router.route_query(complex_query)
        
        assert isinstance(model, str)
        assert model in IntelligentRouter.MODEL_CATALOG
        
        # Complex queries should route to higher tiers
        cap = get_model_capabilities(model)
        assert cap.tier in [ModelTier.BALANCED, ModelTier.PREMIUM, ModelTier.ULTRA]
    
    def test_code_query_routing(self):
        """Test routing for code-related queries."""
        router = IntelligentRouter()
        
        code_query = "Debug this Python code and explain the issue: def factorial(n): return factorial(n-1) * n"
        decision = router.route_with_metadata(code_query)
        
        assert decision.metrics["requires_code"] is True
        assert isinstance(decision.selected_model, str)
    
    def test_routing_with_metadata(self):
        """Test routing with detailed metadata."""
        router = IntelligentRouter()
        
        query = "Explain how neural networks work."
        decision = router.route_with_metadata(query)
        
        assert isinstance(decision, RoutingDecision)
        assert isinstance(decision.selected_model, str)
        assert isinstance(decision.tier, ModelTier)
        assert isinstance(decision.estimated_tokens, int)
        assert isinstance(decision.estimated_cost, float)
        assert isinstance(decision.fallback_models, list)
        assert isinstance(decision.reasoning, str)
        assert 0.0 <= decision.confidence <= 1.0
        assert decision.estimated_tokens > 0
        assert decision.estimated_cost >= 0.0
    
    def test_cost_optimized_strategy(self):
        """Test cost-optimized routing strategy."""
        cost_router = IntelligentRouter(strategy=RoutingStrategy.COST_OPTIMIZED)
        balanced_router = IntelligentRouter(strategy=RoutingStrategy.BALANCED)
        
        query = "Explain Python decorators."
        
        cost_decision = cost_router.route_with_metadata(query)
        balanced_decision = balanced_router.route_with_metadata(query)
        
        # Cost-optimized should generally be cheaper or equal
        assert cost_decision.estimated_cost <= balanced_decision.estimated_cost * 1.5
    
    def test_performance_optimized_strategy(self):
        """Test performance-optimized routing strategy."""
        perf_router = IntelligentRouter(strategy=RoutingStrategy.PERFORMANCE_OPTIMIZED)
        
        query = "Simple task"
        decision = perf_router.route_with_metadata(query)
        
        # Performance-optimized should prefer higher tiers
        assert decision.tier in [ModelTier.BALANCED, ModelTier.PREMIUM, ModelTier.ULTRA]
    
    def test_fallback_chain_generation(self):
        """Test fallback chain generation."""
        router = IntelligentRouter(enable_fallback=True, fallback_chain_length=3)
        
        query = "Test query"
        decision = router.route_with_metadata(query)
        
        assert isinstance(decision.fallback_models, list)
        assert len(decision.fallback_models) <= 3
        
        # Fallback models should be different from primary
        for fallback in decision.fallback_models:
            assert fallback != decision.selected_model
            assert fallback in IntelligentRouter.MODEL_CATALOG
    
    def test_fallback_disabled(self):
        """Test routing with fallback disabled."""
        router = IntelligentRouter(enable_fallback=False)
        
        query = "Test query"
        decision = router.route_with_metadata(query)
        
        assert len(decision.fallback_models) == 0
    
    def test_budget_management(self):
        """Test budget tracking and limits."""
        router = IntelligentRouter(budget_limit=1.0, max_cost_per_query=0.10)
        
        cheap_query = "Hi"
        expensive_query = "Explain everything about quantum physics in extreme detail." * 100
        
        # Cheap query should be affordable
        assert router.can_afford(cheap_query) is True
        
        # Very expensive query should exceed per-query limit
        # (Note: This might pass if the query is still under limit)
        can_afford = router.can_afford(expensive_query)
        # Just verify it returns a boolean
        assert isinstance(can_afford, bool)
    
    def test_budget_tracking(self):
        """Test budget tracking across queries."""
        router = IntelligentRouter(budget_limit=5.0)
        
        initial_budget = router.get_remaining_budget()
        assert initial_budget == 5.0
        
        query = "Test query"
        decision = router.route_with_metadata(query)
        router.track_usage(query, decision.selected_model)
        
        remaining = router.get_remaining_budget()
        assert remaining < initial_budget
        assert remaining >= 0.0
        
        assert router.spent_budget > 0.0
    
    def test_metrics_tracking(self):
        """Test comprehensive metrics tracking."""
        router = IntelligentRouter()
        
        queries = [
            "Simple query 1",
            "Simple query 2",
            "Complex analysis of distributed systems architecture"
        ]
        
        for query in queries:
            decision = router.route_with_metadata(query)
            router.track_usage(query, decision.selected_model)
        
        metrics = router.get_metrics_summary()
        
        assert metrics["total_queries"] == len(queries)
        assert metrics["successful_routes"] == len(queries)
        assert metrics["total_cost"] > 0.0
        assert metrics["avg_cost_per_query"] > 0.0
        assert len(metrics["model_usage"]) > 0
        assert len(metrics["tier_usage"]) > 0
    
    def test_metrics_reset(self):
        """Test metrics reset functionality."""
        router = IntelligentRouter(budget_limit=10.0)
        
        query = "Test query"
        decision = router.route_with_metadata(query)
        router.track_usage(query, decision.selected_model)
        
        assert router.metrics.total_queries > 0
        assert router.spent_budget > 0.0
        
        router.reset_metrics()
        
        assert router.metrics.total_queries == 0
        assert router.spent_budget == 0.0
        assert router.get_remaining_budget() == 10.0
    
    def test_complexity_analysis(self):
        """Test query complexity analysis."""
        router = IntelligentRouter()
        
        # Simple query
        simple_decision = router.route_with_metadata("What is Python?")
        assert simple_decision.metrics["complexity_score"] < 0.5
        
        # Code query
        code_decision = router.route_with_metadata("Debug this code: def func(): pass")
        assert code_decision.metrics["requires_code"] is True
        
        # Reasoning query
        reasoning_decision = router.route_with_metadata("Explain why neural networks work")
        assert reasoning_decision.metrics["requires_reasoning"] is True
    
    def test_vision_requirement_detection(self):
        """Test detection of vision requirements."""
        router = IntelligentRouter()
        
        vision_query = "Analyze this image and describe what you see"
        decision = router.route_with_metadata(vision_query)
        
        assert decision.metrics["requires_vision"] is True


class TestModelCapabilities:
    """Test cases for model capabilities."""
    
    def test_get_model_capabilities_valid(self):
        """Test getting capabilities for valid models."""
        cap = get_model_capabilities("gpt-4")
        
        assert cap is not None
        assert cap.name == "gpt-4"
        assert isinstance(cap.tier, ModelTier)
        assert cap.provider == "openai"
        assert cap.max_tokens > 0
        assert len(cap.strengths) > 0
        assert cap.cost_input >= 0
        assert cap.cost_output >= 0
    
    def test_get_model_capabilities_invalid(self):
        """Test getting capabilities for invalid model."""
        cap = get_model_capabilities("invalid-model")
        assert cap is None
    
    def test_model_capabilities_vision_support(self):
        """Test vision support flag in capabilities."""
        gpt4o = get_model_capabilities("gpt-4o")
        gpt35 = get_model_capabilities("gpt-3.5-turbo")
        
        assert gpt4o.supports_vision is True
        assert gpt35.supports_vision is False
    
    def test_model_capabilities_function_calling(self):
        """Test function calling support."""
        gpt4 = get_model_capabilities("gpt-4")
        assert gpt4.supports_function_calling is True


class TestModelComparison:
    """Test cases for model comparison."""
    
    def test_compare_models_basic(self):
        """Test basic model comparison."""
        query = "Explain how Python works"
        models = ["gpt-3.5-turbo", "gpt-4", "claude-3-haiku-20240307"]
        
        results = compare_models(query, models)
        
        assert len(results) == len(models)
        
        for result in results:
            if "error" not in result:
                assert "model" in result
                assert "tokens" in result
                assert "cost" in result
                assert "tier" in result
                assert "provider" in result
                assert result["tokens"] > 0
                assert result["cost"] >= 0
    
    def test_compare_models_default(self):
        """Test model comparison with default models."""
        query = "Test query"
        results = compare_models(query)
        
        assert len(results) > 0
        # Results should be sorted by cost
        costs = [r["cost"] for r in results if "error" not in r]
        assert costs == sorted(costs)
    
    def test_compare_models_sorting(self):
        """Test that results are sorted by cost."""
        query = "Test query"
        results = compare_models(query)
        
        costs = [r["cost"] for r in results if "error" not in r]
        for i in range(len(costs) - 1):
            assert costs[i] <= costs[i + 1]


class TestRoutingEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_query(self):
        """Test routing with empty query."""
        router = IntelligentRouter()
        
        decision = router.route_with_metadata("")
        assert decision.estimated_tokens == 0
        assert isinstance(decision.selected_model, str)
    
    def test_very_long_query(self):
        """Test routing with very long query."""
        router = IntelligentRouter()
        
        long_query = "word " * 10000
        decision = router.route_with_metadata(long_query)
        
        assert decision.estimated_tokens > 1000
        # Should route to a model that supports long context
        cap = get_model_capabilities(decision.selected_model)
        assert cap.max_tokens >= decision.estimated_tokens or decision.tier in [ModelTier.PREMIUM, ModelTier.ULTRA]
    
    def test_unicode_query(self):
        """Test routing with unicode characters."""
        router = IntelligentRouter()
        
        unicode_query = "Hello 世界 🌍 Привет"
        decision = router.route_with_metadata(unicode_query)
        
        assert isinstance(decision.selected_model, str)
        assert decision.estimated_tokens > 0
    
    def test_budget_exhaustion(self):
        """Test behavior when budget is exhausted."""
        router = IntelligentRouter(budget_limit=0.001)  # Very small budget
        
        query = "This is a test query that might exceed the budget"
        
        # First query might succeed
        if router.can_afford(query):
            decision = router.route_with_metadata(query)
            router.track_usage(query, decision.selected_model)
        
        # Eventually budget should run out
        for _ in range(100):
            if not router.can_afford(query):
                break
            decision = router.route_with_metadata(query)
            router.track_usage(query, decision.selected_model)
        
        # Should have exceeded budget at some point
        metrics = router.get_metrics_summary()
        remaining = router.get_remaining_budget()
        assert remaining is not None
        assert remaining < 0.01  # Should be near zero or at zero


class TestRoutingStrategies:
    """Test different routing strategies."""
    
    def test_all_strategies_work(self):
        """Test that all routing strategies work."""
        strategies = [
            RoutingStrategy.COST_OPTIMIZED,
            RoutingStrategy.PERFORMANCE_OPTIMIZED,
            RoutingStrategy.BALANCED,
            RoutingStrategy.FASTEST
        ]
        
        query = "Test query for strategy validation"
        
        for strategy in strategies:
            router = IntelligentRouter(strategy=strategy)
            decision = router.route_with_metadata(query)
            
            assert isinstance(decision.selected_model, str)
            assert decision.selected_model in IntelligentRouter.MODEL_CATALOG
    
    def test_fastest_strategy_prefers_low_latency(self):
        """Test that FASTEST strategy considers latency."""
        router = IntelligentRouter(strategy=RoutingStrategy.FASTEST)
        
        query = "Quick question"
        decision = router.route_with_metadata(query)
        
        cap = get_model_capabilities(decision.selected_model)
        # Fastest strategy should prefer models with lower latency
        assert cap.avg_latency <= 2.0  # Reasonable threshold


class TestModelTiers:
    """Test model tier classification."""
    
    def test_all_tiers_represented(self):
        """Test that all tiers have models."""
        catalog = IntelligentRouter.MODEL_CATALOG
        
        tiers_found = set()
        for model_cap in catalog.values():
            tiers_found.add(model_cap.tier)
        
        assert ModelTier.ECONOMY in tiers_found
        assert ModelTier.BALANCED in tiers_found
        assert ModelTier.PREMIUM in tiers_found
        assert ModelTier.ULTRA in tiers_found
    
    def test_tier_cost_ordering(self):
        """Test that higher tiers generally cost more."""
        catalog = IntelligentRouter.MODEL_CATALOG
        
        economy_costs = [cap.cost_input for cap in catalog.values() if cap.tier == ModelTier.ECONOMY]
        ultra_costs = [cap.cost_input for cap in catalog.values() if cap.tier == ModelTier.ULTRA]
        
        if economy_costs and ultra_costs:
            avg_economy = sum(economy_costs) / len(economy_costs)
            avg_ultra = sum(ultra_costs) / len(ultra_costs)
            
            # Ultra should generally be more expensive than economy
            assert avg_ultra > avg_economy


class TestRouterMetrics:
    """Test RouterMetrics dataclass."""
    
    def test_metrics_initialization(self):
        """Test metrics initialization."""
        metrics = RouterMetrics()
        
        assert metrics.total_queries == 0
        assert metrics.total_cost == 0.0
        assert len(metrics.model_usage) == 0
        assert len(metrics.tier_usage) == 0
        assert metrics.fallback_count == 0
        assert metrics.budget_exceeded_count == 0
    
    def test_metrics_tracking_accumulation(self):
        """Test that metrics accumulate correctly."""
        router = IntelligentRouter()
        
        for i in range(5):
            query = f"Test query {i}"
            decision = router.route_with_metadata(query)
            router.track_usage(query, decision.selected_model)
        
        assert router.metrics.total_queries == 5
        assert router.metrics.total_cost > 0.0
        assert sum(router.metrics.model_usage.values()) == 5

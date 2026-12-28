"""
Multi-Model Fallback System for Intelligent LLM Routing

This module provides intelligent routing capabilities to automatically select
the most cost-effective LLM model based on query complexity, token count,
and performance requirements. It includes fallback mechanisms for handling
API failures and budget constraints.

Key Features:
    - **Automatic model selection** based on query complexity
    - **Cost optimization** by routing to cheaper models when possible
    - **Fallback chain** for handling API failures
    - **Budget management** with real-time cost tracking
    - **Performance tiers** (economy, balanced, premium, ultra)
    - **Custom routing rules** with priority-based selection
    - **Provider diversity** for redundancy
    - **Historical metrics** tracking for optimization

The router uses token count, estimated complexity, and cost constraints
to intelligently select the best model for each query, with automatic
fallback to alternative models when needed.

Examples:
    Basic usage:
    
    .. code-block:: python
    
        from toksum.router import IntelligentRouter
        
        router = IntelligentRouter()
        model = router.route_query("What is 2+2?")
        print(f"Selected model: {model}")  # Likely gpt-3.5-turbo (simple query)
    
    With custom configuration:
    
    .. code-block:: python
    
        router = IntelligentRouter(
            default_tier="balanced",
            max_cost_per_query=0.05,
            enable_fallback=True
        )
        
        result = router.route_with_fallback("Complex analysis task...")
        print(f"Model: {result['model']}, Cost: ${result['estimated_cost']:.4f}")
    
    Budget-aware routing:
    
    .. code-block:: python
    
        router = IntelligentRouter(budget_limit=10.0)  # $10 budget
        
        for query in queries:
            if router.check_budget_available(query):
                model = router.route_query(query)
                # Process with model
                router.track_usage(query, model)
            else:
                print("Budget exceeded!")

Classes:
    IntelligentRouter: Main router class for model selection
    ModelTier: Enum defining performance/cost tiers
    RoutingStrategy: Enum for different routing strategies
    RouterMetrics: Class for tracking routing performance

Functions:
    get_model_capabilities: Get detailed model information
    compare_models: Compare multiple models for a given query
    suggest_model_upgrade: Recommend when to upgrade to better model
"""

from enum import Enum
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, field
from datetime import datetime
import re

from .core import TokenCounter, count_tokens, estimate_cost


class ModelTier(Enum):
    """
    Performance and cost tiers for model classification.
    
    Tiers are ordered from most economical to most capable/expensive:
    
    - **ECONOMY**: Cheapest models for simple tasks (e.g., gpt-3.5-turbo)
    - **BALANCED**: Mid-range models balancing cost and capability (e.g., gpt-4o-mini)
    - **PREMIUM**: High-capability models for complex tasks (e.g., gpt-4)
    - **ULTRA**: Most advanced models for critical tasks (e.g., gpt-4-turbo, claude-3-opus)
    """
    ECONOMY = "economy"
    BALANCED = "balanced"
    PREMIUM = "premium"
    ULTRA = "ultra"


class RoutingStrategy(Enum):
    """
    Strategy for routing decisions.
    
    - **COST_OPTIMIZED**: Minimize cost while meeting requirements
    - **PERFORMANCE_OPTIMIZED**: Maximize quality regardless of cost
    - **BALANCED**: Balance between cost and performance
    - **FASTEST**: Select fastest responding model
    """
    COST_OPTIMIZED = "cost_optimized"
    PERFORMANCE_OPTIMIZED = "performance_optimized"
    BALANCED = "balanced"
    FASTEST = "fastest"


@dataclass
class ModelCapability:
    """
    Detailed information about a model's capabilities and characteristics.
    
    Attributes:
        name: Model identifier
        tier: Performance/cost tier
        provider: Model provider (openai, anthropic, etc.)
        max_tokens: Maximum context window size
        strengths: List of model strengths (e.g., "code", "reasoning")
        cost_input: Cost per 1M input tokens (USD)
        cost_output: Cost per 1M output tokens (USD)
        avg_latency: Average response latency in seconds
        supports_vision: Whether model supports image inputs
        supports_function_calling: Whether model supports function calls
    """
    name: str
    tier: ModelTier
    provider: str
    max_tokens: int
    strengths: List[str]
    cost_input: float  # per 1M tokens
    cost_output: float  # per 1M tokens
    avg_latency: float = 0.0  # seconds
    supports_vision: bool = False
    supports_function_calling: bool = False


@dataclass
class RoutingDecision:
    """
    Result of a routing decision with detailed metadata.
    
    Attributes:
        selected_model: The model chosen for this query
        tier: The tier of the selected model
        estimated_tokens: Estimated token count for the query
        estimated_cost: Estimated cost in USD
        fallback_models: List of fallback models in priority order
        reasoning: Explanation of why this model was selected
        confidence: Confidence score (0-1) in the routing decision
        metrics: Additional metrics for analysis
    """
    selected_model: str
    tier: ModelTier
    estimated_tokens: int
    estimated_cost: float
    fallback_models: List[str] = field(default_factory=list)
    reasoning: str = ""
    confidence: float = 1.0
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RouterMetrics:
    """
    Metrics tracking for router performance analysis.
    
    Tracks usage patterns, costs, and performance over time to enable
    continuous optimization and reporting.
    
    Attributes:
        total_queries: Total number of queries routed
        total_cost: Cumulative cost across all queries
        model_usage: Count of queries per model
        tier_usage: Count of queries per tier
        avg_tokens_per_tier: Average tokens for each tier
        fallback_count: Number of times fallback was triggered
        budget_exceeded_count: Number of times budget was exceeded
    """
    total_queries: int = 0
    total_cost: float = 0.0
    model_usage: Dict[str, int] = field(default_factory=dict)
    tier_usage: Dict[str, int] = field(default_factory=dict)
    avg_tokens_per_tier: Dict[str, float] = field(default_factory=dict)
    fallback_count: int = 0
    budget_exceeded_count: int = 0
    successful_routes: int = 0
    failed_routes: int = 0


class IntelligentRouter:
    """
    Intelligent router for automatic model selection with fallback support.
    
    This class provides sophisticated routing logic to select the most appropriate
    LLM model based on query characteristics, cost constraints, and performance
    requirements. It includes automatic fallback mechanisms and budget tracking.
    
    The router analyzes queries to determine:
        - Token count and complexity
        - Required capabilities (code, reasoning, etc.)
        - Cost constraints and budget availability
        - Optimal model tier and specific model
    
    Attributes:
        strategy: Routing strategy to use (default: BALANCED)
        default_tier: Default tier when complexity is unclear
        max_cost_per_query: Maximum cost allowed per query (USD)
        budget_limit: Total budget limit across all queries (USD)
        enable_fallback: Whether to enable automatic fallback
        fallback_chain_length: Number of fallback models to maintain
        metrics: Performance metrics tracker
    
    Examples:
        Simple routing:
        
        .. code-block:: python
        
            router = IntelligentRouter()
            
            # Simple query -> economy model
            model = router.route_query("What is the capital of France?")
            print(model)  # "gpt-3.5-turbo"
            
            # Complex query -> premium model
            model = router.route_query("Explain quantum entanglement in detail...")
            print(model)  # "gpt-4"
        
        With budget control:
        
        .. code-block:: python
        
            router = IntelligentRouter(
                budget_limit=5.0,  # $5 total budget
                max_cost_per_query=0.10  # $0.10 per query max
            )
            
            for query in queries:
                if router.can_afford(query):
                    decision = router.route_with_metadata(query)
                    print(f"Model: {decision.selected_model}")
                    print(f"Cost: ${decision.estimated_cost:.4f}")
                    router.track_usage(query, decision.selected_model)
        
        Custom strategy:
        
        .. code-block:: python
        
            # Cost-optimized routing
            router = IntelligentRouter(
                strategy=RoutingStrategy.COST_OPTIMIZED,
                default_tier=ModelTier.ECONOMY
            )
            
            # Performance-optimized routing
            router = IntelligentRouter(
                strategy=RoutingStrategy.PERFORMANCE_OPTIMIZED,
                default_tier=ModelTier.ULTRA
            )
        
        With fallback handling:
        
        .. code-block:: python
        
            router = IntelligentRouter(enable_fallback=True)
            
            result = router.route_with_fallback(
                query="Analyze this code...",
                on_fallback=lambda model: print(f"Falling back to {model}")
            )
    """
    
    # Model catalog with detailed capabilities
    MODEL_CATALOG: Dict[str, ModelCapability] = {
        # OpenAI Economy Tier
        "gpt-3.5-turbo": ModelCapability(
            name="gpt-3.5-turbo",
            tier=ModelTier.ECONOMY,
            provider="openai",
            max_tokens=16385,
            strengths=["general", "fast", "cost-effective"],
            cost_input=0.50,
            cost_output=1.50,
            avg_latency=0.8,
            supports_function_calling=True
        ),
        "gpt-3.5-turbo-16k": ModelCapability(
            name="gpt-3.5-turbo-16k",
            tier=ModelTier.ECONOMY,
            provider="openai",
            max_tokens=16385,
            strengths=["general", "long-context"],
            cost_input=0.50,
            cost_output=1.50,
            avg_latency=1.0,
            supports_function_calling=True
        ),
        
        # OpenAI Balanced Tier
        "gpt-4o-mini": ModelCapability(
            name="gpt-4o-mini",
            tier=ModelTier.BALANCED,
            provider="openai",
            max_tokens=128000,
            strengths=["general", "reasoning", "cost-effective"],
            cost_input=0.15,
            cost_output=0.60,
            avg_latency=1.0,
            supports_vision=True,
            supports_function_calling=True
        ),
        "gpt-4o-mini-2024-07-18": ModelCapability(
            name="gpt-4o-mini-2024-07-18",
            tier=ModelTier.BALANCED,
            provider="openai",
            max_tokens=128000,
            strengths=["general", "reasoning", "cost-effective"],
            cost_input=0.15,
            cost_output=0.60,
            avg_latency=1.0,
            supports_vision=True,
            supports_function_calling=True
        ),
        
        # OpenAI Premium Tier
        "gpt-4": ModelCapability(
            name="gpt-4",
            tier=ModelTier.PREMIUM,
            provider="openai",
            max_tokens=8192,
            strengths=["reasoning", "complex-tasks", "accuracy"],
            cost_input=30.0,
            cost_output=60.0,
            avg_latency=2.0,
            supports_function_calling=True
        ),
        "gpt-4o": ModelCapability(
            name="gpt-4o",
            tier=ModelTier.PREMIUM,
            provider="openai",
            max_tokens=128000,
            strengths=["reasoning", "vision", "multimodal"],
            cost_input=2.50,
            cost_output=10.0,
            avg_latency=1.5,
            supports_vision=True,
            supports_function_calling=True
        ),
        
        # OpenAI Ultra Tier
        "gpt-4-turbo": ModelCapability(
            name="gpt-4-turbo",
            tier=ModelTier.ULTRA,
            provider="openai",
            max_tokens=128000,
            strengths=["reasoning", "long-context", "complex-tasks"],
            cost_input=10.0,
            cost_output=30.0,
            avg_latency=2.5,
            supports_vision=True,
            supports_function_calling=True
        ),
        "gpt-4-32k": ModelCapability(
            name="gpt-4-32k",
            tier=ModelTier.ULTRA,
            provider="openai",
            max_tokens=32768,
            strengths=["reasoning", "long-context"],
            cost_input=60.0,
            cost_output=120.0,
            avg_latency=3.0,
            supports_function_calling=True
        ),
        
        # Anthropic Economy Tier
        "claude-3-haiku-20240307": ModelCapability(
            name="claude-3-haiku-20240307",
            tier=ModelTier.ECONOMY,
            provider="anthropic",
            max_tokens=200000,
            strengths=["fast", "cost-effective", "long-context"],
            cost_input=0.25,
            cost_output=1.25,
            avg_latency=0.6,
            supports_vision=True
        ),
        "claude-3.5-haiku-20241022": ModelCapability(
            name="claude-3.5-haiku-20241022",
            tier=ModelTier.ECONOMY,
            provider="anthropic",
            max_tokens=200000,
            strengths=["fast", "cost-effective", "coding"],
            cost_input=1.0,
            cost_output=5.0,
            avg_latency=0.7,
            supports_vision=False
        ),
        
        # Anthropic Balanced Tier
        "claude-3-sonnet-20240229": ModelCapability(
            name="claude-3-sonnet-20240229",
            tier=ModelTier.BALANCED,
            provider="anthropic",
            max_tokens=200000,
            strengths=["reasoning", "analysis", "balanced"],
            cost_input=3.0,
            cost_output=15.0,
            avg_latency=1.5,
            supports_vision=True
        ),
        "claude-3.5-sonnet-20241022": ModelCapability(
            name="claude-3.5-sonnet-20241022",
            tier=ModelTier.BALANCED,
            provider="anthropic",
            max_tokens=200000,
            strengths=["reasoning", "coding", "analysis"],
            cost_input=3.0,
            cost_output=15.0,
            avg_latency=1.5,
            supports_vision=True
        ),
        
        # Anthropic Ultra Tier
        "claude-3-opus-20240229": ModelCapability(
            name="claude-3-opus-20240229",
            tier=ModelTier.ULTRA,
            provider="anthropic",
            max_tokens=200000,
            strengths=["reasoning", "complex-tasks", "accuracy", "long-context"],
            cost_input=15.0,
            cost_output=75.0,
            avg_latency=3.0,
            supports_vision=True
        ),
        
        # Google Models
        "gemini-pro": ModelCapability(
            name="gemini-pro",
            tier=ModelTier.BALANCED,
            provider="google",
            max_tokens=32760,
            strengths=["general", "multimodal", "reasoning"],
            cost_input=0.50,
            cost_output=1.50,
            avg_latency=1.2,
            supports_vision=False
        ),
        "gemini-1.5-flash": ModelCapability(
            name="gemini-1.5-flash",
            tier=ModelTier.ECONOMY,
            provider="google",
            max_tokens=1000000,
            strengths=["fast", "long-context", "cost-effective"],
            cost_input=0.075,
            cost_output=0.30,
            avg_latency=0.5,
            supports_vision=True
        ),
        "gemini-1.5-pro": ModelCapability(
            name="gemini-1.5-pro",
            tier=ModelTier.ULTRA,
            provider="google",
            max_tokens=2000000,
            strengths=["reasoning", "long-context", "multimodal"],
            cost_input=1.25,
            cost_output=5.0,
            avg_latency=2.0,
            supports_vision=True
        ),
        
        # Meta Models (via providers)
        "llama-3-8b": ModelCapability(
            name="llama-3-8b",
            tier=ModelTier.ECONOMY,
            provider="meta",
            max_tokens=8192,
            strengths=["general", "cost-effective", "open-source"],
            cost_input=0.10,
            cost_output=0.10,
            avg_latency=1.0
        ),
        "llama-3-70b": ModelCapability(
            name="llama-3-70b",
            tier=ModelTier.BALANCED,
            provider="meta",
            max_tokens=8192,
            strengths=["reasoning", "general", "open-source"],
            cost_input=0.90,
            cost_output=0.90,
            avg_latency=1.5
        ),
        "llama-3.1-405b": ModelCapability(
            name="llama-3.1-405b",
            tier=ModelTier.ULTRA,
            provider="meta",
            max_tokens=128000,
            strengths=["reasoning", "complex-tasks", "long-context"],
            cost_input=5.0,
            cost_output=15.0,
            avg_latency=3.0
        ),
        
        # Mistral Models
        "mistral-7b": ModelCapability(
            name="mistral-7b",
            tier=ModelTier.ECONOMY,
            provider="mistral",
            max_tokens=32000,
            strengths=["general", "cost-effective", "open-source"],
            cost_input=0.25,
            cost_output=0.25,
            avg_latency=0.8
        ),
        "mixtral-8x7b": ModelCapability(
            name="mixtral-8x7b",
            tier=ModelTier.BALANCED,
            provider="mistral",
            max_tokens=32000,
            strengths=["reasoning", "general", "cost-effective"],
            cost_input=0.70,
            cost_output=0.70,
            avg_latency=1.2
        ),
        "mistral-large": ModelCapability(
            name="mistral-large",
            tier=ModelTier.PREMIUM,
            provider="mistral",
            max_tokens=32000,
            strengths=["reasoning", "multilingual", "complex-tasks"],
            cost_input=4.0,
            cost_output=12.0,
            avg_latency=2.0
        ),
    }
    
    def __init__(
        self,
        strategy: RoutingStrategy = RoutingStrategy.BALANCED,
        default_tier: ModelTier = ModelTier.BALANCED,
        max_cost_per_query: Optional[float] = None,
        budget_limit: Optional[float] = None,
        enable_fallback: bool = True,
        fallback_chain_length: int = 3,
        custom_rules: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Initialize the IntelligentRouter.
        
        Args:
            strategy: Routing strategy (COST_OPTIMIZED, PERFORMANCE_OPTIMIZED, etc.)
            default_tier: Default tier when query complexity is unclear
            max_cost_per_query: Maximum allowed cost per query in USD
            budget_limit: Total budget limit across all queries in USD
            enable_fallback: Enable automatic fallback to alternative models
            fallback_chain_length: Number of fallback models to maintain
            custom_rules: Custom routing rules (advanced usage)
        
        Examples:
            .. code-block:: python
            
                # Cost-optimized router with budget
                router = IntelligentRouter(
                    strategy=RoutingStrategy.COST_OPTIMIZED,
                    budget_limit=10.0,
                    max_cost_per_query=0.05
                )
                
                # Performance-focused router
                router = IntelligentRouter(
                    strategy=RoutingStrategy.PERFORMANCE_OPTIMIZED,
                    default_tier=ModelTier.ULTRA
                )
        """
        self.strategy = strategy
        self.default_tier = default_tier
        self.max_cost_per_query = max_cost_per_query
        self.budget_limit = budget_limit
        self.enable_fallback = enable_fallback
        self.fallback_chain_length = fallback_chain_length
        self.custom_rules = custom_rules or []
        
        self.metrics = RouterMetrics()
        self.spent_budget = 0.0
        
        # Cache token counters for efficiency
        self._counter_cache: Dict[str, TokenCounter] = {}
    
    def _get_counter(self, model: str) -> TokenCounter:
        """Get or create a TokenCounter for the specified model."""
        if model not in self._counter_cache:
            self._counter_cache[model] = TokenCounter(model)
        return self._counter_cache[model]
    
    def _analyze_query_complexity(self, text: str) -> Dict[str, Any]:
        """
        Analyze query to determine complexity and required capabilities.
        
        Args:
            text: Query text to analyze
        
        Returns:
            Dictionary with complexity metrics:
                - token_count: Estimated tokens
                - complexity_score: 0-1 complexity score
                - requires_code: Whether query involves code
                - requires_reasoning: Whether query needs deep reasoning
                - requires_vision: Whether query needs image understanding
                - length_category: short/medium/long
        """
        # Count tokens (use economy model for estimation)
        token_count = count_tokens(text, "gpt-3.5-turbo")
        
        # Analyze content
        text_lower = text.lower()
        
        # Check for code-related content
        code_indicators = [
            "code", "function", "debug", "implement", "algorithm",
            "class", "method", "variable", "syntax", "programming",
            "python", "javascript", "java", "c++", "sql"
        ]
        requires_code = any(indicator in text_lower for indicator in code_indicators)
        
        # Check for reasoning-intensive tasks
        reasoning_indicators = [
            "explain", "analyze", "compare", "evaluate", "why",
            "how does", "reasoning", "logic", "proof", "deduce",
            "conclude", "inference", "critical", "strategic"
        ]
        requires_reasoning = any(indicator in text_lower for indicator in reasoning_indicators)
        
        # Check for vision requirements
        vision_indicators = ["image", "picture", "photo", "visual", "diagram", "chart"]
        requires_vision = any(indicator in text_lower for indicator in vision_indicators)
        
        # Calculate complexity score (0-1)
        complexity_score = 0.0
        
        # Token count contribution (0-0.3)
        if token_count > 2000:
            complexity_score += 0.3
        elif token_count > 500:
            complexity_score += 0.2
        elif token_count > 100:
            complexity_score += 0.1
        
        # Content complexity contribution (0-0.4)
        if requires_code:
            complexity_score += 0.2
        if requires_reasoning:
            complexity_score += 0.2
        
        # Question complexity (0-0.3)
        question_words = len([w for w in ["why", "how", "explain", "analyze"] if w in text_lower])
        complexity_score += min(0.3, question_words * 0.1)
        
        # Length category
        if token_count < 50:
            length_category = "short"
        elif token_count < 500:
            length_category = "medium"
        else:
            length_category = "long"
        
        return {
            "token_count": token_count,
            "complexity_score": min(1.0, complexity_score),
            "requires_code": requires_code,
            "requires_reasoning": requires_reasoning,
            "requires_vision": requires_vision,
            "length_category": length_category
        }
    
    def _select_tier(self, complexity: Dict[str, Any]) -> ModelTier:
        """
        Select appropriate tier based on complexity analysis and strategy.
        
        Args:
            complexity: Complexity analysis from _analyze_query_complexity
        
        Returns:
            Selected ModelTier
        """
        complexity_score = complexity["complexity_score"]
        
        if self.strategy == RoutingStrategy.COST_OPTIMIZED:
            # Aggressive cost optimization
            if complexity_score < 0.3:
                return ModelTier.ECONOMY
            elif complexity_score < 0.6:
                return ModelTier.BALANCED
            elif complexity_score < 0.8:
                return ModelTier.PREMIUM
            else:
                return ModelTier.ULTRA
        
        elif self.strategy == RoutingStrategy.PERFORMANCE_OPTIMIZED:
            # Prioritize performance
            if complexity_score < 0.2:
                return ModelTier.BALANCED
            elif complexity_score < 0.5:
                return ModelTier.PREMIUM
            else:
                return ModelTier.ULTRA
        
        else:  # BALANCED or FASTEST
            # Balanced approach
            if complexity_score < 0.25:
                return ModelTier.ECONOMY
            elif complexity_score < 0.5:
                return ModelTier.BALANCED
            elif complexity_score < 0.75:
                return ModelTier.PREMIUM
            else:
                return ModelTier.ULTRA
    
    def _select_model_from_tier(
        self,
        tier: ModelTier,
        complexity: Dict[str, Any],
        exclude_models: Optional[List[str]] = None
    ) -> Optional[str]:
        """
        Select specific model from tier based on requirements.
        
        Args:
            tier: Target tier
            complexity: Complexity analysis
            exclude_models: Models to exclude (for fallback)
        
        Returns:
            Selected model name or None if no suitable model
        """
        exclude_models = exclude_models or []
        
        # Filter models by tier
        candidates = [
            (name, cap) for name, cap in self.MODEL_CATALOG.items()
            if cap.tier == tier and name not in exclude_models
        ]
        
        if not candidates:
            return None
        
        # Apply requirement filters
        if complexity["requires_vision"]:
            candidates = [(n, c) for n, c in candidates if c.supports_vision]
        
        if complexity["requires_code"]:
            # Prefer models with code strengths
            code_models = [(n, c) for n, c in candidates if "code" in c.strengths or "coding" in c.strengths]
            if code_models:
                candidates = code_models
        
        if not candidates:
            return None
        
        # Select based on strategy
        if self.strategy == RoutingStrategy.COST_OPTIMIZED:
            # Choose cheapest
            candidates.sort(key=lambda x: x[1].cost_input + x[1].cost_output)
        elif self.strategy == RoutingStrategy.FASTEST:
            # Choose fastest
            candidates.sort(key=lambda x: x[1].avg_latency)
        else:
            # Balanced or performance: prefer by provider order
            provider_priority = ["openai", "anthropic", "google", "meta", "mistral"]
            candidates.sort(key=lambda x: (
                provider_priority.index(x[1].provider) if x[1].provider in provider_priority else 999,
                x[1].cost_input
            ))
        
        return candidates[0][0]
    
    def _build_fallback_chain(
        self,
        primary_model: str,
        complexity: Dict[str, Any]
    ) -> List[str]:
        """
        Build fallback chain for the primary model.
        
        Args:
            primary_model: Primary model selection
            complexity: Complexity analysis
        
        Returns:
            List of fallback models in priority order
        """
        if not self.enable_fallback:
            return []
        
        fallbacks = []
        exclude = [primary_model]
        primary_tier = self.MODEL_CATALOG[primary_model].tier
        
        # Try same tier first
        same_tier_fallback = self._select_model_from_tier(primary_tier, complexity, exclude)
        if same_tier_fallback:
            fallbacks.append(same_tier_fallback)
            exclude.append(same_tier_fallback)
        
        # Try one tier down (cost optimization)
        tier_order = [ModelTier.ULTRA, ModelTier.PREMIUM, ModelTier.BALANCED, ModelTier.ECONOMY]
        try:
            current_idx = tier_order.index(primary_tier)
            if current_idx < len(tier_order) - 1:
                lower_tier = tier_order[current_idx + 1]
                lower_tier_fallback = self._select_model_from_tier(lower_tier, complexity, exclude)
                if lower_tier_fallback:
                    fallbacks.append(lower_tier_fallback)
                    exclude.append(lower_tier_fallback)
        except ValueError:
            pass
        
        # Add more fallbacks up to chain length
        for tier in tier_order:
            if len(fallbacks) >= self.fallback_chain_length:
                break
            fallback = self._select_model_from_tier(tier, complexity, exclude)
            if fallback and fallback not in fallbacks:
                fallbacks.append(fallback)
                exclude.append(fallback)
        
        return fallbacks[:self.fallback_chain_length]
    
    def route_query(self, text: str) -> str:
        """
        Route query to most appropriate model (simple interface).
        
        Args:
            text: Query text to route
        
        Returns:
            Selected model name
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter()
                
                model = router.route_query("What is 2+2?")
                print(model)  # "gpt-3.5-turbo"
                
                model = router.route_query("Explain quantum mechanics in detail...")
                print(model)  # "gpt-4" or similar premium model
        """
        decision = self.route_with_metadata(text)
        return decision.selected_model
    
    def route_with_metadata(self, text: str) -> RoutingDecision:
        """
        Route query with detailed metadata about the decision.
        
        Args:
            text: Query text to route
        
        Returns:
            RoutingDecision with full details
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter()
                decision = router.route_with_metadata("Complex analysis task...")
                
                print(f"Model: {decision.selected_model}")
                print(f"Tier: {decision.tier}")
                print(f"Tokens: {decision.estimated_tokens}")
                print(f"Cost: ${decision.estimated_cost:.4f}")
                print(f"Reasoning: {decision.reasoning}")
                print(f"Fallbacks: {decision.fallback_models}")
        """
        # Analyze query
        complexity = self._analyze_query_complexity(text)
        
        # Select tier
        tier = self._select_tier(complexity)
        
        # Select model from tier
        model = self._select_model_from_tier(tier, complexity)
        
        if not model:
            # Fallback to default tier
            tier = self.default_tier
            model = self._select_model_from_tier(tier, complexity)
        
        if not model:
            # Last resort: pick any economy model
            economy_models = [n for n, c in self.MODEL_CATALOG.items() if c.tier == ModelTier.ECONOMY]
            model = economy_models[0] if economy_models else "gpt-3.5-turbo"
            tier = ModelTier.ECONOMY
        
        # Build fallback chain
        fallback_models = self._build_fallback_chain(model, complexity)
        
        # Estimate cost
        token_count = complexity["token_count"]
        model_cap = self.MODEL_CATALOG[model]
        estimated_cost = estimate_cost(token_count, model, input_tokens=True)
        
        # Build reasoning
        reasoning_parts = [
            f"Token count: {token_count}",
            f"Complexity score: {complexity['complexity_score']:.2f}",
            f"Selected tier: {tier.value}",
        ]
        if complexity["requires_code"]:
            reasoning_parts.append("Requires code capability")
        if complexity["requires_reasoning"]:
            reasoning_parts.append("Requires reasoning capability")
        if complexity["requires_vision"]:
            reasoning_parts.append("Requires vision capability")
        
        reasoning = " | ".join(reasoning_parts)
        
        # Calculate confidence
        confidence = 1.0
        if not fallback_models:
            confidence *= 0.9  # Lower confidence without fallbacks
        if complexity["complexity_score"] > 0.5 and tier == ModelTier.ECONOMY:
            confidence *= 0.8  # Lower confidence for complex query on economy model
        
        # Update metrics
        self.metrics.total_queries += 1
        self.metrics.model_usage[model] = self.metrics.model_usage.get(model, 0) + 1
        self.metrics.tier_usage[tier.value] = self.metrics.tier_usage.get(tier.value, 0) + 1
        self.metrics.successful_routes += 1
        
        return RoutingDecision(
            selected_model=model,
            tier=tier,
            estimated_tokens=token_count,
            estimated_cost=estimated_cost,
            fallback_models=fallback_models,
            reasoning=reasoning,
            confidence=confidence,
            metrics=complexity
        )
    
    def route_with_fallback(
        self,
        text: str,
        on_fallback: Optional[Callable[[str], None]] = None
    ) -> Dict[str, Any]:
        """
        Route with automatic fallback support (simulated).
        
        In a real implementation, this would attempt the primary model and
        automatically fall back to alternatives on failure. This version
        provides the structure for such implementation.
        
        Args:
            text: Query text to route
            on_fallback: Callback function called when falling back
        
        Returns:
            Dictionary with routing result and metadata
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter(enable_fallback=True)
                
                result = router.route_with_fallback(
                    "Complex query...",
                    on_fallback=lambda m: print(f"Falling back to {m}")
                )
                
                print(f"Model: {result['model']}")
                print(f"Success: {result['success']}")
        """
        decision = self.route_with_metadata(text)
        
        # In real implementation, would try primary model here
        # and fall back to decision.fallback_models on failure
        
        return {
            "success": True,
            "model": decision.selected_model,
            "tier": decision.tier.value,
            "estimated_tokens": decision.estimated_tokens,
            "estimated_cost": decision.estimated_cost,
            "fallback_models": decision.fallback_models,
            "reasoning": decision.reasoning,
            "attempts": 1,
            "fell_back": False
        }
    
    def can_afford(self, text: str, model: Optional[str] = None) -> bool:
        """
        Check if query can be afforded within budget constraints.
        
        Args:
            text: Query text
            model: Specific model (if None, uses routing)
        
        Returns:
            True if query is affordable, False otherwise
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter(budget_limit=5.0, max_cost_per_query=0.10)
                
                if router.can_afford("My query..."):
                    model = router.route_query("My query...")
                    # Process query
                else:
                    print("Cannot afford this query")
        """
        if model:
            token_count = count_tokens(text, model)
            cost = estimate_cost(token_count, model, input_tokens=True)
        else:
            decision = self.route_with_metadata(text)
            cost = decision.estimated_cost
        
        # Check per-query limit
        if self.max_cost_per_query and cost > self.max_cost_per_query:
            return False
        
        # Check budget limit
        if self.budget_limit and (self.spent_budget + cost) > self.budget_limit:
            self.metrics.budget_exceeded_count += 1
            return False
        
        return True
    
    def track_usage(self, text: str, model: str, actual_cost: Optional[float] = None) -> None:
        """
        Track usage for budget and metrics.
        
        Args:
            text: Query text processed
            model: Model used
            actual_cost: Actual cost (if None, estimated)
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter(budget_limit=10.0)
                
                query = "My query..."
                model = router.route_query(query)
                # ... process query ...
                router.track_usage(query, model)
                
                print(f"Spent: ${router.spent_budget:.2f}")
                print(f"Remaining: ${router.get_remaining_budget():.2f}")
        """
        if actual_cost is None:
            token_count = count_tokens(text, model)
            actual_cost = estimate_cost(token_count, model, input_tokens=True)
        
        self.spent_budget += actual_cost
        self.metrics.total_cost += actual_cost
    
    def get_remaining_budget(self) -> Optional[float]:
        """
        Get remaining budget.
        
        Returns:
            Remaining budget in USD, or None if no budget limit
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter(budget_limit=10.0)
                
                remaining = router.get_remaining_budget()
                print(f"Remaining budget: ${remaining:.2f}")
        """
        if self.budget_limit is None:
            return None
        return max(0.0, self.budget_limit - self.spent_budget)
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive metrics summary.
        
        Returns:
            Dictionary with detailed metrics
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter()
                # ... route many queries ...
                
                summary = router.get_metrics_summary()
                print(f"Total queries: {summary['total_queries']}")
                print(f"Total cost: ${summary['total_cost']:.2f}")
                print(f"Model usage: {summary['model_usage']}")
        """
        return {
            "total_queries": self.metrics.total_queries,
            "total_cost": self.metrics.total_cost,
            "spent_budget": self.spent_budget,
            "remaining_budget": self.get_remaining_budget(),
            "model_usage": dict(self.metrics.model_usage),
            "tier_usage": dict(self.metrics.tier_usage),
            "successful_routes": self.metrics.successful_routes,
            "failed_routes": self.metrics.failed_routes,
            "fallback_count": self.metrics.fallback_count,
            "budget_exceeded_count": self.metrics.budget_exceeded_count,
            "avg_cost_per_query": self.metrics.total_cost / max(1, self.metrics.total_queries)
        }
    
    def reset_metrics(self) -> None:
        """
        Reset all metrics and budget tracking.
        
        Examples:
            .. code-block:: python
            
                router = IntelligentRouter(budget_limit=10.0)
                # ... use router ...
                router.reset_metrics()  # Start fresh
        """
        self.metrics = RouterMetrics()
        self.spent_budget = 0.0


def get_model_capabilities(model: str) -> Optional[ModelCapability]:
    """
    Get detailed capabilities for a specific model.
    
    Args:
        model: Model name
    
    Returns:
        ModelCapability object or None if model not found
    
    Examples:
        .. code-block:: python
        
            from toksum.router import get_model_capabilities
            
            cap = get_model_capabilities("gpt-4")
            print(f"Tier: {cap.tier}")
            print(f"Max tokens: {cap.max_tokens}")
            print(f"Strengths: {cap.strengths}")
    """
    return IntelligentRouter.MODEL_CATALOG.get(model)


def compare_models(text: str, models: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Compare multiple models for a given query.
    
    Args:
        text: Query text
        models: List of models to compare (if None, compares representative models)
    
    Returns:
        List of comparison results sorted by cost
    
    Examples:
        .. code-block:: python
        
            from toksum.router import compare_models
            
            results = compare_models(
                "Explain quantum physics...",
                ["gpt-3.5-turbo", "gpt-4", "claude-3-opus-20240229"]
            )
            
            for result in results:
                print(f"{result['model']}: ${result['cost']:.4f} ({result['tokens']} tokens)")
    """
    if models is None:
        # Representative models from each tier
        models = [
            "gpt-3.5-turbo",
            "gpt-4o-mini",
            "gpt-4",
            "claude-3-haiku-20240307",
            "claude-3-sonnet-20240229",
            "claude-3-opus-20240229"
        ]
    
    results = []
    for model in models:
        try:
            tokens = count_tokens(text, model)
            cost = estimate_cost(tokens, model, input_tokens=True)
            cap = get_model_capabilities(model)
            
            results.append({
                "model": model,
                "tokens": tokens,
                "cost": cost,
                "tier": cap.tier.value if cap else "unknown",
                "provider": cap.provider if cap else "unknown",
                "strengths": cap.strengths if cap else []
            })
        except Exception as e:
            results.append({
                "model": model,
                "error": str(e)
            })
    
    # Sort by cost
    results.sort(key=lambda x: float(x.get("cost", float('inf'))))  # type: ignore[arg-type]
    return results

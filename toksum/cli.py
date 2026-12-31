"""
Command-line interface for toksum.

This module provides a comprehensive command-line interface for the toksum library,
allowing users to count tokens and estimate costs for various LLM models directly
from the terminal.

The CLI supports:
    - Token counting for text input or files
    - Cost estimation with detailed breakdowns
    - Comparing several models side by side
    - Listing all supported models by provider
    - Verbose output with detailed information
    - Support for both input and output token pricing

Examples:
    Basic token counting:
    
    .. code-block:: bash
    
        toksum "Hello, world!" gpt-4
        toksum --file input.txt claude-3-opus-20240229
    
    Cost estimation:
    
    .. code-block:: bash
    
        toksum --cost "Your text here" gpt-4
        toksum --cost --output-tokens "Response text" gpt-4
    
    Compare models:
    
    .. code-block:: bash
    
        toksum "Your text here" --compare gpt-4 gemini-pro --currency INR
        toksum --file input.txt --compare gpt-4 gemini-pro
    
    List supported models:
    
    .. code-block:: bash
    
        toksum --list-models
    
    Verbose output:
    
    .. code-block:: bash
    
        toksum --verbose --cost --file large_document.txt gpt-4

Functions:
    main: Main CLI entry point that handles argument parsing and execution
    list_models: Display all supported models organized by provider

The CLI provides comprehensive error handling and user-friendly output formatting
for both simple token counting and detailed cost analysis workflows.
"""

import argparse
import sys

from .compare import format_comparison
from .core import count_tokens, get_supported_models, estimate_cost
from .exceptions import UnsupportedModelError, TokenizationError
from .messages import count_chat


def main() -> None:
    """
    Main CLI entry point.
    
    Parses command-line arguments and executes the appropriate toksum functionality.
    Supports token counting, cost estimation, model comparison, model listing,
    and file input processing.
    
    Command-line Arguments:
        text (str, optional): Text to count tokens for
        model (str, optional): Model name (required unless using --list-models
            or --compare)
        --file, -f (str): Read text from file instead of command line
        --list-models, -l: List all supported models by provider
        --cost, -c: Show cost estimation along with token count
        --output-tokens: Calculate cost for output tokens instead of input
        --verbose, -v: Show detailed output with additional information
        --compare: Compare several models side by side
        --currency: USD or INR, used by --compare
    
    Exit Codes:
        0: Success
        1: Error (unsupported model, file not found, tokenization failure, etc.)
        2: Invalid command-line arguments
    
    Raises:
        SystemExit: On error conditions or user interruption
    """
    parser = argparse.ArgumentParser(
        description="Count tokens for various LLM models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  toksum "Hello, world!" gpt-4
  toksum --file input.txt claude-3-opus-20240229
  toksum --list-models
  toksum --cost "Your text here" gpt-4
  toksum "Your text here" --compare gpt-4 gemini-pro --currency INR
        """
    )
    
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to count tokens for (use --file to read from file)"
    )
    
    parser.add_argument(
        "model",
        nargs="?",
        help="Model name (e.g., gpt-4, claude-3-opus-20240229)"
    )
    
    parser.add_argument(
        "--file", "-f",
        help="Read text from file instead of command line argument"
    )
    
    parser.add_argument(
        "--messages",
        help="Count a chat stored in a JSON file"
    )

    parser.add_argument(
        "--list-models", "-l",
        action="store_true",
        help="List all supported models"
    )
    
    parser.add_argument(
        "--cost", "-c",
        action="store_true",
        help="Show cost estimation along with token count"
    )
    
    parser.add_argument(
        "--output-tokens",
        action="store_true",
        help="Calculate cost for output tokens instead of input tokens"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show verbose output"
    )
    
    parser.add_argument(
        "--compare",
        nargs="+",
        metavar="MODEL",
        help="Compare several models side by side"
    )
    
    parser.add_argument(
        "--currency",
        choices=["USD", "INR"],
        default="USD",
        help="Currency for --compare"
    )
    
    args = parser.parse_args()
    
    try:
        if args.list_models:
            list_models()
            return

        if args.messages:
            if args.file or args.model or not args.text:
                parser.error("Usage: toksum --messages chat.json MODEL")
            count_chat(args.messages, args.text, args.cost)
            return
        
        # With --file, a single positional argument is the model, not the text
        if args.file and args.model is None:
            args.model, args.text = args.text, None
        
        if not args.model and not args.compare:
            parser.error("Model name is required unless using --list-models or --compare")
        
        # Get text input
        if args.file:
            try:
                with open(args.file, 'r', encoding='utf-8') as f:
                    text = f.read()
                if args.verbose:
                    print(f"Read {len(text)} characters from {args.file}")
            except FileNotFoundError:
                print(f"Error: File '{args.file}' not found", file=sys.stderr)
                sys.exit(1)
            except Exception as e:
                print(f"Error reading file: {e}", file=sys.stderr)
                sys.exit(1)
        elif args.text:
            text = args.text
        else:
            parser.error("Either provide text as argument or use --file option")
        
        # Compare several models and stop
        if args.compare:
            print(format_comparison(text, args.compare, args.currency))
            return
        
        # Count tokens
        try:
            token_count = count_tokens(text, args.model)
            
            if args.verbose:
                print(f"Model: {args.model}")
                print(f"Text length: {len(text)} characters")
                print(f"Token count: {token_count}")
            else:
                print(token_count)
            
            # Show cost estimation if requested
            if args.cost:
                input_cost = estimate_cost(token_count, args.model, input_tokens=True)
                output_cost = estimate_cost(token_count, args.model, input_tokens=False)
                
                if input_cost > 0 or output_cost > 0:
                    if args.verbose:
                        print(f"Estimated input cost: ${input_cost:.6f}")
                        print(f"Estimated output cost: ${output_cost:.6f}")
                    else:
                        cost = output_cost if args.output_tokens else input_cost
                        print(f"${cost:.6f}")
                else:
                    if args.verbose:
                        print("Cost estimation not available for this model")
        
        except UnsupportedModelError as e:
            print(f"Error: {e}", file=sys.stderr)
            if args.verbose:
                print("\nUse --list-models to see supported models", file=sys.stderr)
            sys.exit(1)
        
        except TokenizationError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        sys.exit(1)
    
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def list_models() -> None:
    """
    List all supported models organized by provider.
    
    Displays all supported models grouped by provider, sorted alphabetically,
    with a model count for each provider and an overall total.
    """
    models = get_supported_models()
    
    print("Supported models:")
    print("=" * 50)
    
    for provider, model_list in models.items():
        print(f"\n{provider.upper()} ({len(model_list)} models):")
        print("-" * 30)
        
        for model in sorted(model_list):
            print(f"  {model}")
    
    print(f"\nTotal: {sum(len(models) for models in models.values())} models")


if __name__ == "__main__":
    main()
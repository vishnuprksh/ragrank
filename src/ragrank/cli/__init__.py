"""CLI for ragrank"""

import os
import sys

from ragrank._version import __version__

def test_config():
    """Test the LLM configuration."""
    from ragrank.llm import default_llm
    print("\n🔍 Testing Ragrank Configuration...\n")
    
    openai_key = os.getenv("OPENAI_API_KEY")
    openai_model = os.getenv("OPENAI_MODEL")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    openrouter_model = os.getenv("OPENROUTER_MODEL")
    
    if openai_key and openai_model:
        print(f"✅ OpenAI Configuration Found:")
        print(f"   - Model: {openai_model}")
        provider = "openai"
    elif openrouter_key and openrouter_model:
        print(f"✅ OpenRouter Configuration Found:")
        print(f"   - Model: {openrouter_model}")
        provider = "openrouter"
    else:
        print("❌ Configuration Missing!")
        if not openai_key and not openrouter_key:
            print("   - Missing: OPENAI_API_KEY or OPENROUTER_API_KEY")
        if openai_key and not openai_model:
            print("   - Missing: OPENAI_MODEL")
        if openrouter_key and not openrouter_model:
            print("   - Missing: OPENROUTER_MODEL")
        sys.exit(1)

    try:
        llm = default_llm()
        print(f"✅ LLM Initialization Successful: {llm.name}")
        print("\n✨ Configuration looks good! You are ready to go.")
    except Exception as e:
        print(f"❌ LLM Initialization Failed: {str(e)}")
        sys.exit(1)

def main():
    """Main entry point for the CLI."""
    if len(sys.argv) < 2:
        print("Usage: ragrank [command]")
        print("Available commands:")
        print("  test-config    Test the LLM configuration")
        print("  --version, -v  Show the version and exit")
        sys.exit(1)
        
    command = sys.argv[1]
    if command in ("--version", "-v"):
        print(f"ragrank version {__version__}")
        sys.exit(0)
        
    if command == "test-config":
        test_config()
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)

if __name__ == "__main__":
    main()

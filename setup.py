#!/usr/bin/env python3
"""
Setup script for LinkedIn Thought Leadership RAG System.

This script helps users set up the system quickly and easily.
"""

import os
import sys
import shutil
from pathlib import Path


def setup_environment():
    """Set up the environment and configuration."""
    print("🚀 LinkedIn Thought Leadership RAG System Setup")
    print("=" * 50)
    
    # Create necessary directories
    directories = [
        "data/raw",
        "data/processed", 
        "data/vector_db",
        "config",
        "examples/sample_documents"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    # Copy environment file if it doesn't exist
    env_file = Path(".env")
    env_example = Path("env.example")
    
    if not env_file.exists() and env_example.exists():
        shutil.copy2(env_example, env_file)
        print("✅ Created .env file from template")
        print("⚠️  Please update .env with your OpenAI API key")
    
    # Copy sample documents
    sample_dir = Path("examples/sample_documents")
    if sample_dir.exists():
        raw_dir = Path("data/raw")
        for file_path in sample_dir.glob("*"):
            if file_path.is_file():
                shutil.copy2(file_path, raw_dir / file_path.name)
                print(f"📄 Copied sample document: {file_path.name}")
    
    print("\n✅ Environment setup complete!")
    return True


def check_dependencies():
    """Check if required dependencies are available."""
    print("\n🔍 Checking Dependencies")
    print("-" * 25)
    
    required_packages = [
        "langchain",
        "chromadb", 
        "sentence-transformers",
        "streamlit",
        "pandas",
        "numpy"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("💡 Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies available!")
        return True


def run_demo():
    """Run the demo script."""
    print("\n🎯 Running Demo")
    print("-" * 15)
    
    try:
        # Import and run demo
        sys.path.append(str(Path(__file__).parent / "src"))
        from demo import main as demo_main
        demo_main()
        return True
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        return False


def main():
    """Main setup function."""
    print("🎯 LinkedIn Thought Leadership RAG System")
    print("Advanced RAG for Personalized Content Creation")
    print()
    
    # Setup environment
    if not setup_environment():
        print("❌ Environment setup failed")
        return 1
    
    # Check dependencies
    if not check_dependencies():
        print("❌ Dependency check failed")
        return 1
    
    # Ask user if they want to run demo
    print("\n💡 Next Steps:")
    print("1. Update .env with your OpenAI API key")
    print("2. Install dependencies: pip install -r requirements.txt")
    print("3. Run demo: python demo.py")
    print("4. Start web interface: streamlit run src/app/streamlit_app.py")
    print("5. Ingest documents: python -m src.data_ingestion.ingest_documents")
    
    run_demo_choice = input("\nWould you like to run the demo now? (y/n): ").lower().strip()
    
    if run_demo_choice in ['y', 'yes']:
        if not run_demo():
            print("❌ Demo failed")
            return 1
    
    print("\n🎉 Setup completed successfully!")
    print("\n📚 For more information, see README.md")
    
    return 0


if __name__ == "__main__":
    exit(main()) 
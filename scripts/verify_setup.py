#!/usr/bin/env python3
"""Verify that all required services and models are available."""

import asyncio
import sys
from pathlib import Path


async def main() -> bool:
    ok = True

    # Check Ollama
    print("Checking Ollama connectivity...")
    try:
        from src.models.ollama_models import check_ollama_health

        health = await check_ollama_health()
        if health["status"] == "ok":
            print(f"  Ollama: OK ({len(health['models'])} models available)")
            for need in ["llama3.1:8b", "nomic-embed-text"]:
                found = any(need in m for m in health["models"])
                status = "FOUND" if found else "MISSING"
                print(f"  {need}: {status}")
                if not found:
                    ok = False
        else:
            print(f"  Ollama: ERROR - {health['error']}")
            ok = False
    except Exception as e:
        print(f"  Ollama: ERROR - {e}")
        ok = False

    # Check data directories
    print("\nChecking data directories...")
    for d in ["data/input", "data/chroma_db", "data/graphrag_output"]:
        p = Path(d)
        if p.exists():
            print(f"  {d}: OK")
        else:
            p.mkdir(parents=True, exist_ok=True)
            print(f"  {d}: CREATED")

    # Check settings.yaml
    print("\nChecking GraphRAG settings...")
    settings_path = Path("settings.yaml")
    if settings_path.exists():
        print(f"  settings.yaml: OK")
    else:
        print(f"  settings.yaml: MISSING")
        ok = False

    print()
    if ok:
        print("All checks passed!")
    else:
        print("Some checks failed. Please resolve the issues above.")
    return ok


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)

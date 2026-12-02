"""VoxType — local voice dictation overlay for Windows.

Pure-Python / PySide6 app. STT and TTS run in-process via ONNX Runtime.
An embedded OpenAI-compatible HTTP server (default port 6600) exposes
both to external clients (telecode, MCP tools, etc.). LLM transcript
cleanup is routed through telecode's dual-protocol proxy at
http://127.0.0.1:1235."""
# PYTHONDONTWRITEBYTECODE is set machine-wide here. Without .pyc files every
# start compiles this package and its dependencies from source (4-5x slower
# imports). Cache them once per changed file; the global setting stays.
import sys as _sys
_sys.dont_write_bytecode = False
__version__ = "0.3.0"

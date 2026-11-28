"""
Entry point for Hugging Face Spaces (configured as `app_file` in README.md).

On the free tier, Gradio Spaces run on ZeroGPU hardware, which only starts apps
that are launched through Gradio and declare at least one @spaces.GPU function.
This app runs entirely on CPU, so this file:
  1. declares one empty @spaces.GPU function to pass ZeroGPU's startup check
     (it is never called, so it uses no GPU time);
  2. launches a minimal Gradio app;
  3. serves the RAG app from app.py at /rag/ and redirects "/" there.

Locally, run `python -m uvicorn app:app` instead (see README). You can also run
`python space_app.py` to reproduce the Space setup at http://127.0.0.1:7860.
"""
try:
    import spaces  # ZeroGPU requires importing `spaces` before torch
except ImportError:  # not running on a ZeroGPU Space
    spaces = None

import threading

import gradio as gr
from starlette.responses import RedirectResponse
from starlette.routing import Mount, Route

import app as rag

if spaces is not None:
    @spaces.GPU
    def _zero_gpu_placeholder():
        """Satisfies ZeroGPU's startup check. Never called: the app runs on CPU."""
        return None


def _start_backend():
    """
    Mounted sub-apps don't receive startup events, so do app.py's startup work
    here: create the database tables, then restore the index in the background.
    """
    rag.log_startup_banner()
    try:
        rag.initialize_database()
    except Exception as e:
        rag.logger.error(f"Failed to initialize database: {e}")
    threading.Thread(target=rag._restore_index, name="restore-index", daemon=True).start()


def _to_rag(request):
    return RedirectResponse("rag/")


_start_backend()

with gr.Blocks(title="PDF RAG Pipeline") as demo:
    gr.Markdown("[Open the PDF RAG Pipeline](rag/)")

# ssr_mode=False: Spaces enable Gradio's Node.js server-side rendering by default,
# which would serve "/" itself and bypass the routes added below.
demo.launch(prevent_thread_lock=True, ssr_mode=False)

# Put the RAG app and the redirect ahead of Gradio's own routes
demo.app.router.routes[0:0] = [
    Route("/", _to_rag, methods=["GET"]),
    Route("/rag", _to_rag, methods=["GET"]),
    Mount("/rag", app=rag.app),
]

demo.block_thread()

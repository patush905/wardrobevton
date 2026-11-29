"""
Deploy the website (server/) to Modal as a small CPU-only web app.

    modal serve  web_modal.py   # temporary public URL, hot reload
    modal deploy web_modal.py   # permanent URL

Settings come from the local .env (VTON_PROVIDER, MODAL_ENDPOINT_URL,
MODAL_TOKEN, SUPABASE_*), sent to Modal as a secret at deploy time - .env
never goes into the image.

Keep max_containers=1. Job rows live in Supabase now, but each try-on still
runs as a task inside the container that accepted it, and a container that
starts up marks every QUEUED/RUNNING job as interrupted (services/tryons.py
recover) - a second container would fail the first one's jobs. Without
Supabase configured everything is in memory, which needs one container too.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.115",
        "uvicorn[standard]>=0.32",
        "jinja2>=3.1",
        "python-multipart>=0.0.12",
        "pydantic>=2.9",
        "pydantic-settings>=2.6",
        "httpx>=0.27",
        "pillow>=11.0",
        "pillow-heif>=0.18",
        "supabase>=2.10",
        "pyjwt[crypto]>=2.9",
        "rembg[cpu]>=2.0.60",  # garment background removal (server/cutout.py)
    )
    # Fetch the cut-out model at build time, not on the first upload (~170 MB).
    .run_commands("python -c \"from rembg import new_session; new_session('u2net')\"")
    # add_local_dir, not add_local_python_source: templates/ and static/ are
    # not .py files and would be skipped. mapping/ is the mediapipe research
    # code; the web app never imports it.
    .add_local_dir(
        ROOT / "server",
        "/root/server",
        ignore=["**/__pycache__", "mapping"],
    )
)

app = modal.App("wardrobe-web", image=image)


@app.function(
    secrets=[modal.Secret.from_dotenv(ROOT)],
    max_containers=1,
    scaledown_window=300,
    timeout=600,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    from server.main import app as fastapi_app

    return fastapi_app

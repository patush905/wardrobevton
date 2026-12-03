# AI Wardrobe

Virtual try-on website. Upload a photo of yourself and photos of your clothes,
and see yourself wearing them.

**Stack:** FastAPI + Jinja2 + vanilla JS · Supabase (Auth, Postgres, Storage) ·
[Leffa](https://huggingface.co/franciszzj/Leffa) (PyTorch diffusion) on Modal GPUs

Two deploys, one repo. The website (`server/`) is small, has no torch and boots
in seconds. The GPU service (`modal_app/`) is gigabytes of CUDA and only runs
while a try-on is being generated. They meet at one HTTPS call.

## Run it

Each level adds one real service on top of the one before. Level 1 needs no
accounts at all.

### Level 1: the website with a fake model (no accounts, no GPU)

Needs Python 3.11+.

    git clone https://github.com/patush905/wardrobevton
    cd wardrobevton
    python3 -m venv .venv && source .venv/bin/activate
    pip install -e '.[dev]'
    cp .env.example .env        # leave it as it is: VTON_PROVIDER=mock
    uvicorn server.main:app --reload

Open http://localhost:8000. With Supabase left blank there is no sign-in (you
are one fixed dev user) and everything is kept in memory, so it is gone on
restart. A "try-on" returns your own photo after 2 seconds; the rest of the
site works for real, including garment background removal.

Run the tests (no network, no GPU, a few seconds):

    PYTHONPATH=. pytest -q

### Level 2: real accounts and storage (Supabase, free tier)

1. Create a project at [supabase.com](https://supabase.com).
2. Paste `schema.sql` into the SQL editor and run it. It creates the tables,
   the row level security rules and the private `wardrobe` bucket.
3. Turn off **Authentication > Sign In / Providers > Email > Confirm email**.
4. Fill in `SUPABASE_URL`, `SUPABASE_ANON_KEY` and `SUPABASE_SERVICE_KEY` in
   `.env`. `.env.example` says where each one is in the dashboard.

The service key bypasses row level security: keep it in `.env` only, never in
a page or a commit (`.env` is gitignored).

### Level 3: the real model (Modal, paid GPU)

    pip install modal && modal setup
    modal secret create wardrobe-endpoint TRYON_TOKEN=<a long random string>
    modal run modal_app/download_weights.py     # once: ~16 GB of weights into a Volume
    modal deploy modal_app/leffa_app.py         # prints the endpoint URL

Then in `.env`:

    VTON_PROVIDER=modal_leffa
    MODAL_ENDPOINT_URL=<the URL the deploy printed>
    MODAL_TOKEN=<the same random string as TRYON_TOKEN>

Leffa runs on an L40S that scales to zero, so you pay per second of generation
only. The first try-on after a quiet spell waits about a minute for the GPU to
start. Tops use the VITON-HD checkpoint; pants and dresses use DressCode.

Try it from the command line without the website:

    modal run modal_app/leffa_app.py --person person.jpg --cloth top.jpg
    modal run modal_app/leffa_app.py --person person.jpg --cloth jeans.jpg --garment lower_body

### Level 4: host the website (optional)

    modal deploy web_modal.py

This uploads the settings in your `.env` to Modal as a secret (`.env` itself
never goes into the image) and gives the site a public URL. Keep
`max_containers=1` in `web_modal.py`: try-on jobs run inside the container that
accepted them.

**If the site is public, anyone can sign up and spend your GPU time.** Turn off
"Allow new users to sign up" in Supabase once your accounts exist.
`MAX_USER_JOBS` caps how many try-ons one user can have running at once.

## Layout

    server/           the website and JSON API (no GPU, no torch)
      main.py         FastAPI app
      routers/        JSON API: avatars, garments, tryons
      services/       try-on jobs, image handling
      web/            HTML routes
      templates/      Jinja2 pages
      static/         CSS and JS, including the walk-in closet (theme-closet.*)
      vton/           try-on providers: mock, Modal Leffa
      auth.py         Supabase JWT checks
      storage.py      Supabase Storage with signed URLs
      cutout.py       garment background removal (rembg)
    modal_app/        the GPU service, deployed separately
      leffa_app.py    Leffa try-on, preprocessing and colour correction
      preprocessing.py  garment prep and palette colour matching
      masks.py        mask fixes (hands, skirts, fit)
      train_lora.py   LoRA fine-tuning experiments
    eval/             evaluation harness: metrics, statistics, blind A/B pages
    docs/             architecture, API contract, diagnostics, fine-tuning logs
    tests/            pytest suite (in-memory database, fake GPU model)
    schema.sql        Supabase tables, security rules and storage bucket
    web_modal.py      deploys the website to Modal

## How it works

A try-on request creates a job, returns at once, and the page polls it. The
server sends the person photo and the garment to the Modal endpoint, stores the
result in Supabase Storage and marks the job done. See `docs/architecture.md`
for the request flow and `docs/api-contract.md` for the API.

The pipeline: DensePose, human parsing and OpenPose find the body and the
clothing area; Leffa repaints only that area in 30 diffusion steps; a palette
colour correction then pulls each colour group of the result back toward the
garment's real colours.

## Results

Measured on a fixed 100-pair set of everyday photos (CIE76 ΔE in Lab colour
space, over 20 = visibly a different colour):

- Fixing three preprocessing bugs, cropping small subjects and adding palette
  colour matching cut wrong-colour try-ons from **17% to 5%** (median ΔE 8.2 to
  6.3). See `docs/diagnostics.md`.
- Four LoRA fine-tunes never beat the base model; in a blind A/B on held-out
  test pairs the base model was preferred 17 to 4 (p = 0.007), so fine-tuning
  was dropped. See `docs/finetune.md` and `docs/finetune_eval.md`.
- Leffa was preferred over FASHN VTON v1.5 in a blind A/B, 51 to 33 with 16
  ties (p = 0.063). The site offers Leffa only.

## Licences

The Leffa code and weights come from
[franciszzj/Leffa](https://huggingface.co/franciszzj/Leffa) under their own
licence; check it before any commercial use. The same applies to the
preprocessing models it downloads.

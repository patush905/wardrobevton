# How the try-on demo connects

Three pieces, two hops. The browser only ever talks to our FastAPI server; the
server is the only thing that holds the Modal token.

```mermaid
sequenceDiagram
    participant B as Browser (server/static/tryon.js)
    participant S as FastAPI (server/)
    participant M as Modal: Leffa.tryon (modal_app/leffa_app.py)

    B->>S: POST /api/tryons (multipart: photos + fit + seed)
    S-->>B: 202 {id, status: QUEUED}
    S->>M: POST https://…-leffa-tryon.modal.run (JSON, base64 photos, Bearer token)
    Note over M: cold start 30-60 s if idle<br/>parse + OpenPose → mask<br/>masks.upper_body → masks.apply_fit<br/>DensePose → diffusion (30 steps)
    loop every 2 s
        B->>S: GET /api/tryons/{id}
        S-->>B: {status: RUNNING, elapsed_s}
    end
    M-->>S: 200 {image, mask, applied, seed, model, duration_ms}
    B->>S: GET /api/tryons/{id}
    S-->>B: {status: COMPLETED, image: data URL, mask, applied, …}
```

## Hop 1: browser → our server

**Submit.** `server/routers/tryons.py` `submit()`

```http
POST /api/tryons
Content-Type: multipart/form-data; boundary=…

person    = <file: me.jpg>
garment   = <file: top.jpg>
category  = upper_body          # upper_body | lower_body | dresses
length    = longer              # as_worn | longer | long
width     = regular             # regular | fitted | loose
tuck      = off                 # off | on   (experimental)
crop      = off                 # off | on   (experimental)
seed      = 1                   # "Try again" sends a random one
```

```http
HTTP/1.1 202 Accepted
{"id": "3f9c…", "status": "QUEUED"}
```

The server checks each photo is an image under 10 MB, checks every fit value,
makes a job, starts it in the background and answers straight away. A wrong
value gets a 422 that names the field; more than 4 jobs in flight gets a 429.

**Poll.** `status()`, every 2 seconds until the job ends.

```http
GET /api/tryons/3f9c…

{"id": "3f9c…", "status": "RUNNING", "elapsed_s": 12.0, "image": null, …}
```

```http
{"id": "3f9c…", "status": "COMPLETED", "elapsed_s": 41.3,
 "image": "data:image/png;base64,iVBOR…", "mask": "data:image/png;base64,iVBOR…",
 "model_version": "leffa-05a2591/viton_hd", "seed": 1,
 "applied": {"length": "longer"}, "duration_ms": 14210}
```

or `{"status": "FAILED", "error_code": "timeout", "error_detail": "…"}`.

Try it without the page:

```bash
curl -s -F person=@person.jpg -F garment=@top.jpg -F length=longer localhost:8000/api/tryons
curl -s localhost:8000/api/tryons/<id> | jq '{status, elapsed_s, applied}'
```

## Hop 2: our server → Modal

`server/vton/modal_leffa.py` → `Leffa.tryon` in `modal_app/leffa_app.py`.

```http
POST https://esequiellinares06--wardrobe-leffa-leffa-tryon.us-east.modal.run
Authorization: Bearer <MODAL_TOKEN>
Content-Type: application/json

{"person": "<base64 jpeg>", "garment": "<base64 jpeg>",
 "category": "upper_body",
 "fit": {"length": "longer", "width": "regular", "tuck": "off", "crop": "off"},
 "seed": 1, "steps": 30}
```

```http
HTTP/1.1 200 OK
{"image": "<base64 png>", "mask": "<base64 png>", "seed": 1, "model": "viton_hd",
 "applied": {"length": "longer"}, "duration_ms": 14210}
```

| Status | Meaning | Server's response |
|---|---|---|
| 200 | done | job COMPLETED |
| 401 | token doesn't match the `wardrobe-endpoint` secret | FAILED, not retryable |
| 400 / 422 | bad body, category or fit value | FAILED, not retryable |
| 5xx, timeout (300 s) | GPU or Modal trouble | FAILED, marked retryable |

The call stays open until the image is ready. After 5 idle minutes the
container shuts down (`scaledown_window=300`), so the next call pays a 30–60 s
cold start while weights load.

## What fit does on the GPU

Leffa has no text input. It repaints exactly the masked region with the
garment, so each fit option reshapes that mask (`modal_app/masks.py`
`apply_fit`), after the fixes in `upper_body`:

| Option | Mask change |
|---|---|
| length longer / long | grown 0.15 / 0.30 torso lengths below the hips |
| width fitted | clipped to the person's outline |
| width loose | widened sideways by a quarter of the hip width |
| tuck | cut at the waistband; sleeves kept |
| crop | cut 0.75 torso lengths below the shoulders; sleeves kept |

Crop wins over tuck, either wins over length. Tops only; `applied` in the
response lists what actually changed the mask. The result page shows the mask
next to the image.

## Configuration

`.env` (gitignored):

```
VTON_PROVIDER=modal_leffa          # or mock: no GPU, returns your photo after 2 s
MODAL_ENDPOINT_URL=https://esequiellinares06--wardrobe-leffa-leffa-tryon.us-east.modal.run
MODAL_TOKEN=<same as TRYON_TOKEN in the Modal secret "wardrobe-endpoint">
```

```bash
modal deploy modal_app/leffa_app.py      # GPU side
uvicorn server.main:app --reload          # web side, http://localhost:8000
```

## What changes with the full site

- **Photos:** the browser uploads straight to Supabase Storage with signed URLs, and
  Modal fetches them by URL. Base64 stops crossing both hops.
- **Jobs:** the `tryon_jobs` table replaces the in-memory dict, so jobs survive a restart.
  Idempotency keys and per-user limits come with it.
- **Results:** Modal writes the result to storage and calls
  `POST /internal/jobs/{id}/complete`, so no call is held open for a minute.
- **Users:** Supabase Auth; every query filters by the user id from the token.

Leffa's code is MIT, but its checkpoints were trained on VITON-HD and
DressCode, which are research-only. Check those terms before charging anyone.

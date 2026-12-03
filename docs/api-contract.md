# API contract (v1) — the website rebuild

The backend, the frontend and the orchestrator all build against this file.
Change it only through the orchestrator.

## Shape of the system

    Browser ── pages (HTML shells) + JSON API ──> FastAPI (server/) ──> Supabase
                                                       │                 (Auth, Postgres, Storage)
                                                       └── HTTPS ──> Leffa on Modal (GPU)

- **Backend mode.** If `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` are set, data
  lives in Supabase. If not, an in-memory backend is used (local dev and tests):
  same API, data lost on restart, and auth is bypassed with one fixed dev user.
  Both implement one repository/storage interface; nothing else knows which is
  active.
- **Auth.** Supabase Auth, **email + password** (email confirmation turned off
  in the Supabase dashboard, so no emails are sent). The browser signs in with
  supabase-js, then hands the session to the server, which keeps it in an
  httpOnly cookie. Every API call is authenticated by that cookie.
- **Images.** Uploads go through the server (`multipart/form-data`), which runs
  the existing conversion in `server/routers/tryons.py::_image` (HEIC/AVIF →
  JPEG, EXIF rotation, transparent background → white, 20 MB limit), then
  stores the bytes. Every image in a response is a **browser-loadable URL**
  (`*_url`): a Supabase signed URL valid ≥ 1 hour, or `/dev-storage/...` in
  memory mode. URLs can expire: refetch the list instead of caching them.
- **Try-on jobs.** Same as today: `POST` returns 202 at once, the server runs
  the job in-process (asyncio task) against the VTON provider, and the browser
  polls. Job state lives in the `tryon_jobs` table, so history survives
  restarts. On startup, jobs left `QUEUED`/`RUNNING` by a dead process become
  `FAILED` with `error_code: "interrupted"`.
- **Ownership.** Every query filters by the signed-in user's id. Another
  user's id in a URL returns **404**, never 403, so ids can't be probed.

## Errors

Every 4xx/5xx body: `{"detail": "<human-readable sentence>"}`. FastAPI's own
422 validation bodies (`detail` is a list) still happen for malformed requests;
the frontend handles both shapes.

| Code | When |
|---|---|
| 401 | not signed in / session expired → frontend sends the user to `/login` |
| 404 | not found or not yours |
| 409 | e.g. try-on requested but you have no photo yet |
| 413 | image over 20 MB |
| 422 | not an image, bad field value |
| 429 | you already have 2 try-ons running |

## Objects

```jsonc
// User
{ "id": "uuid", "email": "a@b.c" }

// Avatar — a photo of the user. One is "current": try-ons use it by default.
{ "id": "uuid", "image_url": "https://…", "is_current": true, "created_at": "ISO-8601" }

// Garment — one item in the catalog (the user's wardrobe).
{
  "id": "uuid",
  "name": "Teal tee",                       // default: "Top" / "Bottoms" / "Dress"
  "category": "upper_body",                 // upper_body | lower_body | dresses
  "image_url": "https://…",                 // the CLOTHES photo: catalog tiles show this
  "created_at": "ISO-8601",
  "tryon_count": 3,                         // COMPLETED try-ons of this garment
  "latest_result_url": "https://…" | null   // newest COMPLETED result, for a tile badge
}

// Tryon
{
  "id": "uuid",
  "status": "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED",
  "garment_id": "uuid", "avatar_id": "uuid",
  "category": "upper_body",
  "garment_image_url": "https://…",
  "person_image_url": "https://…",
  "result_url": "https://…" | null,         // set once COMPLETED
  "mask_url": "https://…" | null,           // repainted area, white
  "fit": { "length": "as_worn", "width": "regular", "tuck": "off", "crop": "off" },
  "applied": { … } | null,                  // mask changes the GPU reports
  "seed": 1,
  "model_version": "leffa-…" | null,
  "duration_ms": 7557 | null,
  "error_code": null, "error_detail": null, // set once FAILED
  "created_at": "ISO-8601", "completed_at": "ISO-8601" | null,
  "elapsed_s": 52.8                         // completed_at (or now) − created_at
}
```

## Endpoints

### Config and auth
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/config` | — | `{"auth": "supabase" \| "dev", "supabase_url": "…" \| null, "supabase_anon_key": "…" \| null}` — public, no auth |
| POST | `/auth/session` | JSON `{"access_token", "refresh_token"}` | 204, sets the session cookie after verifying the token |
| POST | `/auth/logout` | — | 204, clears the cookie |
| GET | `/api/me` | — | `User` or 401 |

The cookie holds the access token (httpOnly, SameSite=Lax, Secure except on
localhost). Access tokens expire after ~1 h: supabase-js refreshes in the
browser, and the frontend re-posts `/auth/session` on every `onAuthStateChange`
event that carries a session (SIGNED_IN, TOKEN_REFRESHED, INITIAL_SESSION).
Verification: JWKS (`{SUPABASE_URL}/auth/v1/.well-known/jwks.json`, asymmetric
keys) and, if `SUPABASE_JWT_SECRET` is set, HS256 as well. In dev mode
`/auth/session` is a no-op 204 and `/api/me` always returns the dev user.

### Avatars (my photos)
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/avatars` | — | `[Avatar]`, newest first |
| POST | `/api/avatars` | multipart `photo` | 201 `Avatar`, and it becomes current |
| POST | `/api/avatars/{id}/current` | — | `Avatar` |
| DELETE | `/api/avatars/{id}` | — | 204. If it was current, the newest remaining becomes current |

### Garments (the catalog)
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/garments?category=upper_body` | — | `[Garment]`, newest first; `category` optional |
| POST | `/api/garments` | multipart `image`, `category`, `name`? | 201 `Garment` |
| PATCH | `/api/garments/{id}` | JSON `{"name"?, "category"?}` | `Garment` |
| DELETE | `/api/garments/{id}` | — | 204, also deletes its try-ons and their images |

### Try-ons
| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/tryons` | multipart: `garment_id` (req), `avatar_id`? (default: current), `length`/`width`/`tuck`/`crop`? (fit, as today), `seed`? (default 1), `protect_hands`? (default true), `keep`? (PNG file, white = leave untouched, same size as the avatar photo) | 202 `{"id", "status"}`; 409 if no avatar |
| GET | `/api/tryons?garment_id=…` | — | `[Tryon]`, newest first, max 100; `garment_id` optional |
| GET | `/api/tryons/{id}` | — | `Tryon` (poll every 2 s until COMPLETED/FAILED) |
| DELETE | `/api/tryons/{id}` | — | 204 |
| POST | `/api/tryons/preview` | multipart `photo` | `image/jpeg` preview for formats the browser can't show (exists today; keep as is) |

## Pages (HTML)

Pages are shells: the server renders the layout, the page's JS loads data
through the API above. A page whose first API call returns 401 redirects to
`/login?next=<path>`.

| Path | Page |
|---|---|
| `/` | Redirect: `/catalog` |
| `/login` | Sign in / create account (email + password, via supabase-js; in dev mode, a note and a link to `/catalog`) |
| `/catalog` | The main screen. Grid of garment tiles showing the **clothes image**; category tabs (All / Tops / Bottoms / Dresses); "Add garment". Selecting a tile opens a panel: big garment image, name, category, **Try on** (with fit options, keep-untouched brush, protect hands) and this garment's **saved try-on results** as thumbnails. |
| `/me` | My photos: upload, pick current, delete; the photo tips from today's page. |
| `/tryons` | History: every try-on, newest first, each tile led by the **garment image** with the result one click away; filter by status. |

## Storage paths (bucket `wardrobe`, private)

    users/{user_id}/avatars/{avatar_id}.jpg
    users/{user_id}/garments/{garment_id}.jpg
    users/{user_id}/tryons/{tryon_id}/result.png
    users/{user_id}/tryons/{tryon_id}/mask.png
    users/{user_id}/tryons/{tryon_id}/keep.png      (only if the user painted one)

## Out of scope for v1

Browser-direct uploads, a separate job-queue worker, Modal callbacks
(`routers/internal.py`), garment auto-classification, password reset emails.

## Model switch (v1.1, narrowed in v1.2)

**v1.2: the website offers Leffa only.** `models` lists Leffa alone, and
`model` other than `leffa` is a 422. FASHN VTON v1.5 stays a research model
(`modal_app/fashn_app.py`, `eval/fashn_eval.py`); try-ons made while it was
offered still report `"model": "fashn"`. The v1.1 text below is kept for history.

Two try-on models: `leffa` (default) and `fashn` (FASHN VTON v1.5, offered only
when `MODAL_FASHN_URL` is set, or always with `VTON_PROVIDER=mock`).

- `GET /api/config` adds `"models": [{"id": "leffa", "label": "Leffa"}, {"id": "fashn", "label": "FASHN v1.5"}]`
  (default first) and `"default_model": "leffa"`.
- `POST /api/tryons` takes an optional form field `model` (`leffa` | `fashn`);
  missing = the default. An unavailable or unknown model → 422
  `"The FASHN v1.5 model isn't available right now."`
- `Tryon` adds `"model": "leffa" | "fashn" | null` (null until finished), read
  from `model_version`.
- Fit options (`length/width/tuck/crop`) are Leffa-only; FASHN ignores them.

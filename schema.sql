-- AI Wardrobe: tables and the storage bucket.
--
-- Paste the whole file into the Supabase SQL editor (Dashboard > SQL Editor >
-- New query) and run it. Safe to run again: everything is "if not exists".
--
-- Access model: the browser never talks to these tables or the bucket. The
-- FastAPI server does, with the secret (service_role) key, and filters every
-- query by the signed-in user's id. Row level security is therefore switched
-- ON with NO policies: the service key bypasses RLS, while the publishable
-- (anon) key that the browser holds for sign-in can read and write nothing.
-- If the browser ever needs direct access, add policies first.

-- ── avatars: photos of the user. One per user is "current". ────────────────
create table if not exists public.avatars (
    id            uuid primary key default gen_random_uuid(),
    user_id       uuid not null references auth.users (id) on delete cascade,
    storage_path  text not null,
    is_current    boolean not null default false,
    created_at    timestamptz not null default now()
);
create index if not exists avatars_user_created_idx
    on public.avatars (user_id, created_at desc);

-- ── garments: the catalog. ─────────────────────────────────────────────────
create table if not exists public.garments (
    id            uuid primary key default gen_random_uuid(),
    user_id       uuid not null references auth.users (id) on delete cascade,
    name          text not null,
    category      text not null check (category in ('upper_body', 'lower_body', 'dresses')),
    storage_path  text not null,
    created_at    timestamptz not null default now()
);
create index if not exists garments_user_created_idx
    on public.garments (user_id, created_at desc);

-- ── tryon_jobs: one row per try-on, from QUEUED to COMPLETED or FAILED. ────
-- Deleting a garment deletes its try-ons (cascade). avatar_id is deliberately
-- not a foreign key: deleting a photo keeps the try-ons that were made with it.
create table if not exists public.tryon_jobs (
    id             uuid primary key default gen_random_uuid(),
    user_id        uuid not null references auth.users (id) on delete cascade,
    avatar_id      uuid not null,
    garment_id     uuid not null references public.garments (id) on delete cascade,
    category       text not null check (category in ('upper_body', 'lower_body', 'dresses')),
    fit            jsonb not null default '{}'::jsonb,
    seed           bigint not null default 1,
    protect_hands  boolean not null default true,
    keep_path      text,
    status         text not null default 'QUEUED'
                   check (status in ('QUEUED', 'RUNNING', 'COMPLETED', 'FAILED')),
    result_path    text,
    mask_path      text,
    applied        jsonb,
    model_version  text,
    error_code     text,
    error_detail   text,
    duration_ms    integer,
    created_at     timestamptz not null default now(),
    started_at     timestamptz,
    completed_at   timestamptz
);
-- history, the per-user running count, and the per-garment counts
create index if not exists tryon_jobs_user_created_idx
    on public.tryon_jobs (user_id, created_at desc);
-- one garment's try-ons, and the cascade when a garment is deleted
create index if not exists tryon_jobs_garment_idx
    on public.tryon_jobs (garment_id);
-- startup recovery: "everything still QUEUED or RUNNING"
create index if not exists tryon_jobs_status_idx
    on public.tryon_jobs (status);

-- ── grants: the server's key only. ─────────────────────────────────────────
-- Explicit, so this works whether or not the project grants API access to new
-- tables automatically. Nothing is granted to anon or authenticated.
grant usage on schema public to service_role;
grant select, insert, update, delete
    on table public.avatars, public.garments, public.tryon_jobs
    to service_role;

-- ── row level security: on, no policies (see the top of this file). ────────
alter table public.avatars    enable row level security;
alter table public.garments   enable row level security;
alter table public.tryon_jobs enable row level security;

-- ── storage: one private bucket; images are served through signed URLs. ────
insert into storage.buckets (id, name, public)
values ('wardrobe', 'wardrobe', false)
on conflict (id) do nothing;

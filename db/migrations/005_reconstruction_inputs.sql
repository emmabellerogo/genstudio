-- 005_reconstruction_inputs.sql
-- For review. Apply AFTER 004, in the Supabase SQL Editor. Safe to re-run.
--
-- 1. reconstruction_inputs: what POST /reconstruct_vae stores. Only the SHA-256
--    of the uploaded bytes (plus a row id and time): no pixels, thumbnail,
--    dimensions or error. The legacy image_metadata table requires those, so it
--    is left untouched and is not used for uploads.
-- 2. At most one GenStudio run per (model family, checkpoint hash), so two
--    registrations of the same checkpoint cannot both succeed.
--    If duplicates already exist, the index creation fails and nothing changes.

begin;

create table if not exists public.reconstruction_inputs (
    id           uuid        primary key default gen_random_uuid(),
    input_sha256 text        not null,
    created_at   timestamptz not null default now(),
    constraint reconstruction_inputs_hash_format_check
        check (input_sha256 ~ '^[0-9a-f]{64}$')
);

-- RLS on with no policies: not publicly readable. A hash lets anyone holding a
-- candidate image confirm that it was uploaded.
alter table public.reconstruction_inputs enable row level security;

do $$
declare r text;
begin
    foreach r in array array['anon', 'authenticated'] loop
        if exists (select 1 from pg_catalog.pg_roles where rolname = r) then
            execute format('revoke all on public.reconstruction_inputs from %I', r);
        end if;
    end loop;
    if exists (select 1 from pg_catalog.pg_roles where rolname = 'service_role') then
        grant select, insert on public.reconstruction_inputs to service_role;
    end if;
end $$;

create unique index if not exists idx_runs_unique_checkpoint
    on public.runs (model_family, (hyperparameters ->> 'checkpoint_sha256'))
    where model_family is not null and (hyperparameters ->> 'checkpoint_sha256') is not null;

notify pgrst, 'reload schema';

commit;

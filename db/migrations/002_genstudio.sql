-- 002_genstudio.sql
-- GenStudio schema: VAE-vs-DDPM runs, per-sample logs, and signed provenance
-- manifests. Apply AFTER 001_init.sql (see README / hand-off notes).
--
-- STATUS: written but NOT yet executed against any Postgres instance.
--
-- Design notes
-- * 001_init.sql is untouched. Its `runs` table is EXTENDED, not replaced, so the
--   existing template code (api/db.py insert_run / latest_runs and the Run
--   History tab) keeps working. The template always supplies dataset_id, lr,
--   batch_size, epochs, recon_loss, kl and elbo and never supplies the new
--   columns.
-- * GenStudio runs (VAE and DDPM) do not have all of those legacy values (a DDPM
--   has no ELBO/KL; hyperparameters differ per family), so the legacy columns are
--   made NULLABLE and a CHECK keeps each kind of row internally consistent:
--     legacy row     : model_family IS NULL  -> all legacy columns required
--     GenStudio row  : model_family NOT NULL -> hyperparameters and
--                      training_duration required
-- * No credentials or signing keys appear here. Private signing keys live only
--   in the API's environment.
-- * No raw/full images or uploaded reconstruction inputs are stored anywhere in
--   this schema: samples keep a SHA-256 hash, generation parameters and a tiny
--   thumbnail; reconstruction inputs keep only a hash (existing image_metadata).

begin;

-- ---------------------------------------------------------------------------
-- runs: add GenStudio fields (all nullable so legacy rows remain valid)
-- ---------------------------------------------------------------------------
alter table runs add column if not exists model_family      text;
alter table runs add column if not exists hyperparameters   jsonb;
alter table runs add column if not exists fid               double precision;
alter table runs add column if not exists is_score          double precision;  -- Inception Score ("IS" is reserved)
alter table runs add column if not exists fid_ci_low        double precision;  -- 95% bootstrap interval, where feasible
alter table runs add column if not exists fid_ci_high       double precision;
alter table runs add column if not exists is_ci_low         double precision;
alter table runs add column if not exists is_ci_high        double precision;
alter table runs add column if not exists training_duration double precision;  -- wall-clock SECONDS

-- Legacy template columns become optional (GenStudio runs need not fill them).
alter table runs alter column dataset_id  drop not null;
alter table runs alter column lr          drop not null;
alter table runs alter column batch_size  drop not null;
alter table runs alter column epochs      drop not null;
alter table runs alter column recon_loss  drop not null;
alter table runs alter column kl          drop not null;
alter table runs alter column elbo        drop not null;

alter table runs drop constraint if exists runs_model_family_check;
alter table runs add constraint runs_model_family_check
    check (model_family is null or model_family in ('vae', 'ddpm'));

alter table runs drop constraint if exists runs_hyperparameters_object_check;
alter table runs add constraint runs_hyperparameters_object_check
    check (hyperparameters is null or jsonb_typeof(hyperparameters) = 'object');

alter table runs drop constraint if exists runs_training_duration_check;
alter table runs add constraint runs_training_duration_check
    check (training_duration is null or training_duration >= 0);

alter table runs drop constraint if exists runs_fid_nonneg_check;
alter table runs add constraint runs_fid_nonneg_check
    check (fid is null or fid >= 0);

alter table runs drop constraint if exists runs_is_positive_check;
alter table runs add constraint runs_is_positive_check
    check (is_score is null or is_score >= 1);   -- Inception Score is >= 1 by definition

alter table runs drop constraint if exists runs_ci_order_check;
alter table runs add constraint runs_ci_order_check
    check ((fid_ci_low is null or fid_ci_high is null or fid_ci_low <= fid_ci_high)
       and (is_ci_low  is null or is_ci_high  is null or is_ci_low  <= is_ci_high));

-- Either a complete legacy row or a complete GenStudio row.
alter table runs drop constraint if exists runs_row_kind_check;
alter table runs add constraint runs_row_kind_check
    check (
        (model_family is null
            and dataset_id is not null and lr is not null and batch_size is not null
            and epochs is not null and recon_loss is not null and kl is not null
            and elbo is not null)
        or
        (model_family is not null
            and hyperparameters is not null and training_duration is not null)
    );

create index if not exists idx_runs_model_family on runs (model_family);

-- ---------------------------------------------------------------------------
-- samples: one row per generated sample. Never holds a full image.
-- ---------------------------------------------------------------------------
create table if not exists samples (
    id            uuid        primary key default gen_random_uuid(),  -- stable sample_id
    run_id        bigint      not null references runs (id) on delete cascade,
    -- SHA-256 of the exact full PNG bytes returned to the user, taken BEFORE base64
    -- encoding, as 64 LOWERCASE hex characters. The signed manifest must record
    -- this hashing convention so downstream consumers can verify it.
    sample_hash   text        not null,
    generation_seed bigint    not null,
    -- DDPM: e.g. {"denoising_steps": 50}; VAE: e.g. {"latent_dim": 2, "z": [..]}
    denoising_steps_or_latent_summary jsonb not null,
    -- Base64 text of a small PNG thumbnail. The limit is measured on the base64
    -- TEXT itself (octet_length of the stored string, i.e. its bytes), not on
    -- the decoded image: at most 4096 bytes.
    thumbnail_b64 text        not null,
    created_at    timestamptz not null default now(),
    constraint samples_hash_format_check
        check (sample_hash ~ '^[0-9a-f]{64}$'),
    constraint samples_thumbnail_size_check
        check (octet_length(thumbnail_b64) <= 4096),
    constraint samples_thumbnail_base64_check
        check (thumbnail_b64 ~ '^[A-Za-z0-9+/]+={0,2}$'),
    constraint samples_summary_check
        check (jsonb_typeof(denoising_steps_or_latent_summary) in ('object', 'number'))
);

create index if not exists idx_samples_run_id     on samples (run_id);
create index if not exists idx_samples_created_at on samples (created_at desc);
create index if not exists idx_samples_hash       on samples (sample_hash);

-- ---------------------------------------------------------------------------
-- provenance_manifests: AT MOST one signed manifest per sample.
-- The primary key on sample_id prevents a second manifest, but nothing here
-- guarantees that every sample HAS one. The API implementation must therefore
-- save each sample and its manifest atomically (one transaction), so a sample
-- is never persisted without its signed manifest.
-- signed_manifest_json is the complete signed envelope (manifest payload plus
-- signature value and key identifier). Only PUBLIC material goes here; the
-- private signing key never touches the database.
-- ---------------------------------------------------------------------------
create table if not exists provenance_manifests (
    sample_id            uuid        primary key references samples (id) on delete cascade,
    signed_manifest_json jsonb       not null,
    signature_alg        text        not null,
    signed_at            timestamptz not null default now(),
    constraint provenance_manifest_object_check
        check (jsonb_typeof(signed_manifest_json) = 'object'),
    constraint provenance_alg_nonempty_check
        check (length(signature_alg) > 0)
);

-- ---------------------------------------------------------------------------
-- Row Level Security. Public (anon) READ on audit data only; no public write
-- policies. The API's service-role key bypasses RLS for all writes.
-- (`runs` already has its anon SELECT policy from 001_init.sql.)
-- ---------------------------------------------------------------------------
alter table samples               enable row level security;
alter table provenance_manifests  enable row level security;

drop policy if exists "anon can read samples" on samples;
create policy "anon can read samples"
    on samples for select
    to anon
    using (true);

drop policy if exists "anon can read provenance manifests" on provenance_manifests;
create policy "anon can read provenance manifests"
    on provenance_manifests for select
    to anon
    using (true);

-- Privileges. Do not rely on Supabase's default table privileges: explicitly
-- grant anon SELECT only, and revoke write privileges from anon/authenticated so
-- a future mistaken policy cannot open writes. RLS stays enabled above. This
-- block skips missing roles, but the file as a whole still needs `anon`: the
-- policies above (and in 001) name it, so plain Postgres must create it first.
do $$
declare r text;
begin
    foreach r in array array['anon', 'authenticated'] loop
        if exists (select 1 from pg_roles where rolname = r) then
            execute format('revoke insert, update, delete, truncate on samples, provenance_manifests from %I', r);
        end if;
    end loop;
    if exists (select 1 from pg_roles where rolname = 'anon') then
        grant select on samples, provenance_manifests to anon;
    end if;
end $$;

commit;

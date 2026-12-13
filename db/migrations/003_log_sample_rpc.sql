-- 003_log_sample_rpc.sql
-- Atomic insert of one sample and its signed manifest. Apply AFTER 001 and 002,
-- in the Supabase SQL Editor. Changes no table; safe to re-run.
--
-- What this function can NOT do: Postgres has no Ed25519 verification here, so
-- the signature is stored but never checked by the database. The checks below
-- only require the sample row to AGREE with the payload the caller claims is
-- signed. Anyone holding the service-role key can store a bad signature; readers
-- must verify with a trusted public key (api.sample_log.verify_sample_audit).
--
-- SECURITY INVOKER: it runs with the caller's own privileges, and only
-- service_role may execute it.
--
-- Errors: 22023 = invalid or disagreeing input, GS409 = sample_id already holds
-- different content. Every error rolls back both inserts.

begin;

create or replace function public.log_sample_with_manifest(
    p_sample_id       uuid,
    p_run_id          bigint,
    p_sample_hash     text,
    p_generation_seed bigint,
    p_summary         jsonb,
    p_thumbnail_b64   text,
    p_signed_manifest jsonb
) returns uuid
language plpgsql
security invoker
set search_path = ''
as $function$
declare
    v_payload  jsonb := p_signed_manifest -> 'payload';
    v_family   text;
    v_inserted uuid;
begin
    if p_sample_id is null or p_run_id is null or p_sample_hash is null
       or p_generation_seed is null or p_summary is null
       or p_thumbnail_b64 is null or p_signed_manifest is null then
        raise exception using errcode = '22023', message = 'no argument may be null';
    end if;
    if pg_catalog.jsonb_typeof(p_signed_manifest) is distinct from 'object'
       or pg_catalog.jsonb_typeof(v_payload) is distinct from 'object' then
        raise exception using errcode = '22023', message = 'signed manifest must be an envelope with an object payload';
    end if;

    -- The row must agree with the signed payload. "is distinct from" also
    -- rejects missing fields.
    if (v_payload ->> 'sample_id') is distinct from p_sample_id::text then
        raise exception using errcode = '22023', message = 'sample_id disagrees with the manifest';
    end if;
    if (v_payload -> 'run_id') is distinct from pg_catalog.to_jsonb(p_run_id) then
        raise exception using errcode = '22023', message = 'run_id disagrees with the manifest';
    end if;
    if (v_payload #>> '{image,sha256}') is distinct from p_sample_hash then
        raise exception using errcode = '22023', message = 'image hash disagrees with the manifest';
    end if;
    if (v_payload -> 'seed') is distinct from pg_catalog.to_jsonb(p_generation_seed) then
        raise exception using errcode = '22023', message = 'seed disagrees with the manifest';
    end if;
    if (v_payload -> 'generation') is distinct from p_summary then
        raise exception using errcode = '22023', message = 'generation settings disagree with the manifest';
    end if;
    if (v_payload #>> '{thumbnail,sha256}') is distinct from
       pg_catalog.encode(pg_catalog.sha256(pg_catalog.decode(p_thumbnail_b64, 'base64')), 'hex') then
        raise exception using errcode = '22023', message = 'thumbnail disagrees with the manifest';
    end if;
    if (p_signed_manifest ->> 'key_id') is distinct from (v_payload ->> 'key_id')
       or (p_signed_manifest ->> 'signature_alg') is distinct from (v_payload ->> 'signature_alg') then
        raise exception using errcode = '22023', message = 'envelope key_id or signature_alg disagrees with the payload';
    end if;

    select r.model_family into v_family from public.runs r where r.id = p_run_id;
    if not found or v_family is distinct from (v_payload #>> '{model,family}') then
        raise exception using errcode = '22023', message = 'run_id is not a run of the manifest''s model family';
    end if;

    -- A concurrent insert of the same id makes this wait, then do nothing.
    insert into public.samples
        (id, run_id, sample_hash, generation_seed, denoising_steps_or_latent_summary, thumbnail_b64)
    values
        (p_sample_id, p_run_id, p_sample_hash, p_generation_seed, p_summary, p_thumbnail_b64)
    on conflict (id) do nothing
    returning id into v_inserted;

    if v_inserted is null then
        -- Retry: succeed only if everything is identical. Never overwrite.
        if exists (
            select 1
            from public.samples s
            join public.provenance_manifests m on m.sample_id = s.id
            where s.id = p_sample_id
              and s.run_id = p_run_id
              and s.sample_hash = p_sample_hash
              and s.generation_seed = p_generation_seed
              and s.denoising_steps_or_latent_summary = p_summary
              and s.thumbnail_b64 = p_thumbnail_b64
              and m.signed_manifest_json = p_signed_manifest
        ) then
            return p_sample_id;
        end if;
        raise exception using errcode = 'GS409', message = 'sample_id already exists with different content';
    end if;

    -- A failure here (e.g. a table constraint) also undoes the sample above.
    insert into public.provenance_manifests
        (sample_id, signed_manifest_json, signature_alg, signed_at)
    values
        (p_sample_id, p_signed_manifest, p_signed_manifest ->> 'signature_alg',
         (v_payload ->> 'created_at')::timestamptz);

    return p_sample_id;
end;
$function$;

-- Postgres grants EXECUTE to PUBLIC by default, and Supabase also grants it to
-- anon and authenticated directly, so both kinds of grant must be revoked.
-- The guards below only skip missing roles. They do not make the migration chain
-- work on plain Postgres: 001 and 002 have policies naming `anon`, so prepare the
-- Supabase roles first.
revoke all on function public.log_sample_with_manifest(uuid, bigint, text, bigint, jsonb, text, jsonb) from public;

do $$
declare r text;
begin
    foreach r in array array['anon', 'authenticated'] loop
        if exists (select 1 from pg_catalog.pg_roles where rolname = r) then
            execute format('revoke all on function public.log_sample_with_manifest(uuid, bigint, text, bigint, jsonb, text, jsonb) from %I', r);
        end if;
    end loop;
    if exists (select 1 from pg_catalog.pg_roles where rolname = 'service_role') then
        grant execute on function public.log_sample_with_manifest(uuid, bigint, text, bigint, jsonb, text, jsonb) to service_role;
        grant select, insert on public.samples, public.provenance_manifests to service_role;
        grant select on public.runs to service_role;
    end if;
end $$;

-- Ask PostgREST (Supabase's REST layer) to see the new function.
notify pgrst, 'reload schema';

commit;

-- 006_evaluations.sql
-- FOR REVIEW. NOT APPLIED. Apply AFTER 005, in the Supabase SQL Editor. Safe to re-run.
--
-- 1. run_evaluations: one immutable row per persisted FID/IS evaluation, with its
--    full protocol. Nothing is overwritten.
-- 2. record_run_evaluation(record): the ONLY write path the API role gets. It
--    inserts the history row and, ONLY for the canonical protocol, copies the
--    values into runs.fid / is_score / *_ci_* in the same transaction.
--
-- Reduced-count evaluations (fewer than 10,000 generated AND 10,000 reference
-- images) are kept in history but NEVER fill the canonical runs columns.
--
-- Privileges: the function is SECURITY DEFINER (owned by whoever runs this file),
-- so service_role gets no INSERT/UPDATE/DELETE on run_evaluations. This file also
-- REVOKES UPDATE and TRUNCATE on runs from the API roles (Supabase default
-- privileges may have granted them; no code here updates runs directly), so the
-- metric columns are written only through the function. Deleting a run (granted
-- in 004) still deletes its history. Check the effective grants AFTER applying:
--   select table_name, grantee, privilege_type from information_schema.role_table_grants
--    where table_schema = 'public' and table_name in ('runs', 'run_evaluations') order by 1, 2, 3;
--   select grantee, column_name from information_schema.column_privileges
--    where table_schema = 'public' and table_name = 'runs' and privilege_type = 'UPDATE';
--   select grantee from information_schema.role_routine_grants
--    where routine_schema = 'public' and routine_name = 'record_run_evaluation';
--
-- The database cannot recompute a metric. It checks types, ranges, the canonical
-- sample counts and agreement with the named run; the remaining protocol checks
-- are in api/evaluation.py.

begin;

-- True only if ``value`` is a finite JSON number within [low, 1e300]. Strings such
-- as "NaN", nulls and missing fields are all false (never SQL NULL).
create or replace function public.evaluation_number_ok(value jsonb, low numeric) returns boolean
language sql immutable
set search_path = ''
as $function$
    select case when pg_catalog.jsonb_typeof(value) = 'number'
                then (value #>> '{}')::numeric >= low and (value #>> '{}')::numeric <= 1e300
                else false end
$function$;

-- An interval is either explicitly unavailable, or has finite ordered bounds.
create or replace function public.evaluation_interval_ok(value jsonb) returns boolean
language sql immutable
set search_path = ''
as $function$
    select case
        when value -> 'available' = 'false'::jsonb then not (value ? 'low') and not (value ? 'high')
        when value -> 'available' = 'true'::jsonb then
            case when public.evaluation_number_ok(value -> 'low', 0)
                  and public.evaluation_number_ok(value -> 'high', 0)
                 then (value ->> 'low')::numeric <= (value ->> 'high')::numeric
                 else false end
        else false
    end is true
$function$;

create or replace function public.evaluation_record_ok(record jsonb, canonical boolean) returns boolean
language sql immutable
set search_path = ''
as $function$
    select coalesce(
        pg_catalog.jsonb_typeof(record) = 'object'
        and record -> 'smoke' = 'false'::jsonb
        and record -> 'canonical' = pg_catalog.to_jsonb(canonical)
        and public.evaluation_number_ok(record #> '{metrics,fid,value}', 0)
        and public.evaluation_number_ok(record #> '{metrics,inception_score,value}', 1)
        and public.evaluation_interval_ok(record #> '{metrics,fid,interval}')
        and public.evaluation_interval_ok(record #> '{metrics,inception_score,interval}')
        and (not canonical or (
            record #> '{protocol,generation,n}' = '10000'::jsonb
            and record #> '{protocol,reference,n}' = '10000'::jsonb
        )),
        false)
$function$;

create table if not exists public.run_evaluations (
    id           uuid        primary key,
    run_id       bigint      not null references public.runs (id) on delete cascade,
    canonical    boolean     not null,
    record       jsonb       not null,
    recorded_at  timestamptz not null default now(),
    constraint run_evaluations_record_check check (public.evaluation_record_ok(record, canonical))
);

create index if not exists idx_run_evaluations_run_id on public.run_evaluations (run_id, recorded_at desc);

alter table public.run_evaluations enable row level security;

create or replace function public.record_run_evaluation(p_record jsonb) returns uuid
language plpgsql
security definer
set search_path = ''
as $function$
declare
    v_id        uuid;
    v_run_id    bigint;
    v_canonical boolean;
    v_inserted  uuid;
begin
    if pg_catalog.jsonb_typeof(p_record -> 'evaluation_id') is distinct from 'string'
       or pg_catalog.jsonb_typeof(p_record #> '{model,run_id}') is distinct from 'number'
       or pg_catalog.jsonb_typeof(p_record -> 'canonical') is distinct from 'boolean' then
        raise exception using errcode = '22023', message = 'evaluation_id, model.run_id and canonical are required';
    end if;
    v_id        := (p_record ->> 'evaluation_id')::uuid;
    v_run_id    := (p_record #>> '{model,run_id}')::bigint;
    v_canonical := (p_record ->> 'canonical')::boolean;
    if not public.evaluation_record_ok(p_record, v_canonical) then
        raise exception using errcode = '22023',
            message = 'record rejected: smoke flag, metrics, intervals or canonical sample counts are invalid';
    end if;
    if not exists (
        select 1 from public.runs r
        where r.id = v_run_id
          and r.model_family = (p_record #>> '{model,family}')
          and r.hyperparameters ->> 'checkpoint_sha256' = (p_record #>> '{model,checkpoint_sha256}')
    ) then
        raise exception using errcode = '22023', message = 'the record does not match the run';
    end if;

    insert into public.run_evaluations (id, run_id, canonical, record)
    values (v_id, v_run_id, v_canonical, p_record)
    on conflict (id) do nothing
    returning id into v_inserted;

    if v_inserted is null then
        -- A retry succeeds only if identical, and never re-promotes an older result.
        if exists (select 1 from public.run_evaluations e where e.id = v_id and e.record = p_record) then
            return v_id;
        end if;
        raise exception using errcode = 'GS409', message = 'evaluation_id already exists with different content';
    end if;

    if v_canonical then
        update public.runs set
            fid         = (p_record #>> '{metrics,fid,value}')::double precision,
            is_score    = (p_record #>> '{metrics,inception_score,value}')::double precision,
            fid_ci_low  = (p_record #>> '{metrics,fid,interval,low}')::double precision,
            fid_ci_high = (p_record #>> '{metrics,fid,interval,high}')::double precision,
            is_ci_low   = (p_record #>> '{metrics,inception_score,interval,low}')::double precision,
            is_ci_high  = (p_record #>> '{metrics,inception_score,interval,high}')::double precision
        where id = v_run_id;
    end if;
    return v_id;
end;
$function$;

revoke all on function public.record_run_evaluation(jsonb) from public;
revoke all on function public.evaluation_number_ok(jsonb, numeric) from public;
revoke all on function public.evaluation_interval_ok(jsonb) from public;
revoke all on function public.evaluation_record_ok(jsonb, boolean) from public;

do $$
declare r text;
begin
    -- Supabase grants new tables and functions to all three roles by default.
    foreach r in array array['anon', 'authenticated', 'service_role'] loop
        if exists (select 1 from pg_catalog.pg_roles where rolname = r) then
            execute format('revoke all on public.run_evaluations from %I', r);
            execute format('revoke all on function public.record_run_evaluation(jsonb) from %I', r);
            execute format('revoke all on function public.evaluation_number_ok(jsonb, numeric) from %I', r);
            execute format('revoke all on function public.evaluation_interval_ok(jsonb) from %I', r);
            execute format('revoke all on function public.evaluation_record_ok(jsonb, boolean) from %I', r);
            execute format('revoke update, truncate on public.runs from %I', r);
        end if;
    end loop;
    if exists (select 1 from pg_catalog.pg_roles where rolname = 'service_role') then
        grant select on public.run_evaluations to service_role;
        grant execute on function public.record_run_evaluation(jsonb) to service_role;
    end if;
end $$;

notify pgrst, 'reload schema';

commit;

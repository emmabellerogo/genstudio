-- 004_runs_service_role_grants.sql
-- Table and sequence privileges the backend (service_role) needs on `runs`.
-- Apply AFTER 003, in the Supabase SQL Editor. Safe to re-run.
--
-- Why: on the team project these privileges were missing and the live audit
-- check did not pass until they were granted. 001-003 do not grant all of them
-- (003 grants only SELECT on runs). Only service_role is affected; anon and
-- authenticated gain nothing.

begin;

grant select, insert, delete on public.runs to service_role;
grant usage, select on sequence public.runs_id_seq to service_role;

commit;

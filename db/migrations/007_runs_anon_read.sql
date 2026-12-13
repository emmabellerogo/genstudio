-- Apply after 006 on a new installation. Emma already applied this GRANT
-- manually to the live project after verifying anon lacked SELECT on runs.
-- Sample Audit reads runs alongside samples and provenance_manifests.
-- Existing runs RLS SELECT policy from 001 remains in force; no writes granted.
begin;
grant select on public.runs to anon;
commit;

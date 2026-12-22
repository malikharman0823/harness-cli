-- Stage 5 immutable scoped evidence. Consent remains in tool_approvals.
do $$
declare t text;
begin
foreach t in array array['verification_runs', 'verification_findings', 'test_runs', 'code_reviews', 'security_decisions', 'recovery_attempts'] loop
  execute format('create table harness.%I (
    user_id uuid not null, project_id uuid not null, id text not null,
    data jsonb not null check(jsonb_typeof(data) = ''object''),
    created_at timestamptz not null default clock_timestamp(),
    updated_at timestamptz not null default clock_timestamp(),
    primary key(user_id,project_id,id),
    foreign key(user_id,project_id) references harness.memberships(user_id,project_id))', t);
  execute format('alter table harness.%I enable row level security',t);
  execute format('alter table harness.%I force row level security',t);
  execute format('create policy scoped on harness.%I to harness_runtime
    using ((user_id,project_id) in (select user_id,project_id from harness.memberships where login=current_user))
    with check ((user_id,project_id) in (select user_id,project_id from harness.memberships where login=current_user))',t);
  execute format('create index on harness.%I(user_id,project_id,created_at)',t);
  execute format('alter table harness.%I add column execution_id text generated always as (data->>''execution_id'') stored not null,
    add foreign key(user_id,project_id,execution_id) references harness.tool_executions(user_id,project_id,id)',t);
  execute format('create index on harness.%I(user_id,project_id,execution_id)',t);
  execute format('grant select,insert on harness.%I to harness_runtime',t);
end loop;
end $$;

-- Stage 4 uses the existing scoped repository and backend membership policy.
do $$
declare t text;
begin
foreach t in array array['tool_definitions','tool_executions','execution_artifacts',
                         'sandboxes','managed_servers','tool_approvals'] loop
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
  execute format('grant select,insert,update,delete on harness.%I to harness_runtime',t);
end loop;
end $$;

create index on harness.tool_executions(user_id,project_id,(data->>'workflow_id'));
create index on harness.tool_executions(user_id,project_id,(data->>'task_id'));
alter table harness.tool_approvals add foreign key(user_id,project_id,id)
  references harness.tool_executions(user_id,project_id,id);
alter table harness.execution_artifacts add column execution_id text generated always as (data->>'execution_id') stored not null,
  add foreign key(user_id,project_id,execution_id) references harness.tool_executions(user_id,project_id,id);
create index on harness.execution_artifacts(user_id,project_id,execution_id);
revoke update,delete on harness.tool_approvals,harness.execution_artifacts from harness_runtime;

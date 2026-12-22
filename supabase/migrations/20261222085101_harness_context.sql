-- Dedicated backend login per user/project. No PostgREST or service role grants.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create schema harness;
revoke all on schema harness from public;
create role harness_runtime nologin;
grant usage on schema harness, extensions to harness_runtime;
create table harness.memberships (
  login name primary key, user_id uuid not null, project_id uuid not null,
  unique(user_id, project_id)
);
alter table harness.memberships enable row level security;
create policy own_login on harness.memberships for select to harness_runtime
  using (login = current_user);
grant select on harness.memberships to harness_runtime;

-- data is the validated model payload. Common columns drive scope, ordering and CAS.
do $$
declare t text;
begin
foreach t in array array['conversations','conversation_messages','memories','memory_embeddings',
                          'execution_states','state_transitions','workflow_checkpoints'] loop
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
revoke update,delete on harness.state_transitions from harness_runtime;
alter table harness.conversation_messages add column conversation_id text generated always as (data->>'conversation_id') stored not null,
  add foreign key(user_id,project_id,conversation_id) references harness.conversations on delete cascade;
create index on harness.conversation_messages(user_id,project_id,conversation_id,created_at);
alter table harness.memory_embeddings add column memory_id text generated always as (data->>'memory_id') stored not null,
  add column embedding extensions.vector(1536) generated always as ((data->>'vector')::extensions.vector(1536)) stored not null,
  add foreign key(user_id,project_id,memory_id) references harness.memories on delete cascade;
create index on harness.memory_embeddings(user_id,project_id,(data->>'model'));
create index on harness.memories using gin(data jsonb_path_ops);
create index on harness.execution_states(user_id,project_id,(data->>'execution_id'));
create index on harness.state_transitions(user_id,project_id,(data->>'execution_id'),created_at);
create index on harness.workflow_checkpoints(user_id,project_id,(data->>'execution_id'),created_at);

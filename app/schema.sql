CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS tickets(
 space text, id text, owner text, tenant text, proposal text, body jsonb,
 PRIMARY KEY(space,id), UNIQUE(space,owner,proposal)
);
CREATE TABLE IF NOT EXISTS chunks(
 corpus text, document_id text, version int, chunk_id int, active bool, scope text, tenant text,
 kind text, title text, content text, embedding vector(384), PRIMARY KEY(corpus,document_id,version,chunk_id)
);
CREATE TABLE IF NOT EXISTS memories(
 space text, owner text, name text, version int, value text, deleted bool,
 PRIMARY KEY(space,owner,name)
);
CREATE TABLE IF NOT EXISTS memory_vectors(
 space text, owner text, name text, version int, embedding vector(384), PRIMARY KEY(space,owner,name)
);
CREATE TABLE IF NOT EXISTS sessions(
 space text, owner text, sid text, epoch int DEFAULT 0, PRIMARY KEY(space,owner,sid)
);
CREATE TABLE IF NOT EXISTS requests(
 id text PRIMARY KEY, space text, owner text, sid text, idem text, question text, profile text,
 started timestamptz DEFAULT now(), status text, answer text, trace jsonb, epoch int,
 UNIQUE(space,owner,idem)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_turn ON requests(space,owner,sid) WHERE status='running';
CREATE TABLE IF NOT EXISTS proposals(
 id text PRIMARY KEY, space text, owner text, sid text, body jsonb, state text, ticket text
);
CREATE TABLE IF NOT EXISTS confirmations(
 space text, owner text, idem text, proposal text, PRIMARY KEY(space,owner,idem)
);
CREATE TABLE IF NOT EXISTS spend(
 id text PRIMARY KEY, created timestamptz DEFAULT now(), ref text, purpose text,
 usd numeric, settled bool DEFAULT false
);
CREATE TABLE IF NOT EXISTS action_log(
 id text PRIMARY KEY, space text, owner text, trace jsonb
);

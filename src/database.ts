export const storeSchema = `
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  configRef TEXT NOT NULL,
  methodRef TEXT NOT NULL,
  rootNodeId TEXT,
  started INTEGER NOT NULL,
  ended INTEGER,
  verdict TEXT NOT NULL DEFAULT 'running',
  error TEXT
);
CREATE TABLE IF NOT EXISTS nodes (
  id TEXT PRIMARY KEY,
  runId TEXT NOT NULL,
  parentId TEXT,
  depth INTEGER NOT NULL,
  key TEXT NOT NULL,
  state TEXT NOT NULL,
  kind TEXT,
  revision INTEGER NOT NULL,
  data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  runId TEXT NOT NULL,
  nodeId TEXT NOT NULL,
  role TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt TEXT NOT NULL,
  assignment TEXT NOT NULL,
  toolsJson TEXT NOT NULL,
  traceRef TEXT,
  outcome TEXT NOT NULL,
  error TEXT,
  failureCode TEXT,
  started INTEGER NOT NULL,
  ended INTEGER
);
CREATE TABLE IF NOT EXISTS requests (
  id TEXT PRIMARY KEY,
  runId TEXT NOT NULL,
  sessionId TEXT NOT NULL,
  purpose TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  status INTEGER,
  inputTokens INTEGER,
  outputTokens INTEGER,
  totalTokens INTEGER,
  reservedTokens INTEGER NOT NULL,
  requestRef TEXT NOT NULL,
  gatewayId TEXT,
  started INTEGER NOT NULL,
  ended INTEGER,
  error TEXT
);
CREATE TABLE IF NOT EXISTS run_owners (
  runId TEXT PRIMARY KEY REFERENCES runs(id),
  pid INTEGER
);
CREATE INDEX IF NOT EXISTS idx_nodes_run ON nodes(runId);
CREATE INDEX IF NOT EXISTS idx_sessions_run ON sessions(runId);
CREATE INDEX IF NOT EXISTS idx_requests_run ON requests(runId);
CREATE TABLE IF NOT EXISTS session_start (
  sessionId TEXT PRIMARY KEY REFERENCES sessions(id),
  revision INTEGER NOT NULL,
  state TEXT NOT NULL,
  kind TEXT,
  verifierRef TEXT NOT NULL,
  parentSessionId TEXT
);
CREATE TABLE IF NOT EXISTS session_targets (
  sessionId TEXT PRIMARY KEY REFERENCES sessions(id),
  childKey TEXT NOT NULL,
  revision INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS session_mounts (
  sessionId TEXT PRIMARY KEY REFERENCES sessions(id),
  mounts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_sources (
  researchId TEXT REFERENCES runs(id),
  developmentId TEXT REFERENCES runs(id),
  PRIMARY KEY(researchId, developmentId)
);
CREATE TABLE IF NOT EXISTS proposals (
  researchId TEXT PRIMARY KEY REFERENCES runs(id),
  candidateRef TEXT NOT NULL,
  summary TEXT NOT NULL,
  evaluation TEXT,
  transfer TEXT
);
`

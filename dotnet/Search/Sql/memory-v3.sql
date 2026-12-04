CREATE TABLE IF NOT EXISTS memory_vector_models
(
    model      TEXT PRIMARY KEY,
    dimensions INTEGER NOT NULL,
    built_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_vectors
(
    id          INTEGER PRIMARY KEY,
    model       TEXT NOT NULL,
    file        TEXT NOT NULL,
    line        INTEGER NOT NULL,
    ts          TEXT,
    theme       TEXT NOT NULL,
    title       TEXT NOT NULL,
    description TEXT NOT NULL,
    text_hash   TEXT NOT NULL,
    vec         BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS memory_vectors_model ON memory_vectors(model);
CREATE INDEX IF NOT EXISTS memory_vectors_anchor ON memory_vectors(model, file, line);

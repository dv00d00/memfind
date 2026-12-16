-- Schema 3 and 4 to 5, after search-v5 created the new tables beside the old ones. Only $model's vectors are
-- kept. chat_fts and memory_fts are contentless and cannot be re-keyed, so chats and memories take the ids of
-- the old full-text rows; a transcript whose full-text and vector items differ is dropped for the next index
-- to read again.
INSERT INTO chat_files(id, path, file_size, length, lines, last_write, prefix_hash, items_count)
SELECT id, path, file_size, length, lines, last_write, prefix_hash, items_count
FROM chat_vector_files WHERE model = $model;

CREATE INDEX chat_rows_anchor ON chat_rows (file, line, chunk);
CREATE TEMP TABLE chat_match AS
SELECT v.id AS vector_id, v.file_id AS file_id,
       (SELECT min(r.id) FROM chat_rows r WHERE r.file = f.path AND r.line = v.line AND r.chunk = v.chunk) AS id
FROM chat_vectors v JOIN chat_files f ON f.id = v.file_id;

CREATE TEMP TABLE chat_stale AS
SELECT g.file_id AS file_id FROM chat_match g GROUP BY g.file_id
HAVING count(g.id) <> count(*) OR count(DISTINCT g.id) <> count(*)
    OR count(*) <> (SELECT count(*) FROM chat_rows r JOIN chat_files f ON f.path = r.file WHERE f.id = g.file_id)
UNION
SELECT f.id FROM chat_files f
WHERE NOT EXISTS (SELECT 1 FROM chat_match m WHERE m.file_id = f.id)
  AND EXISTS (SELECT 1 FROM chat_rows r WHERE r.file = f.path);

INSERT INTO chats(id, file_id, line, chunk, source, session, cwd, role, ts, uuid, preview, vec)
SELECT m.id, v.file_id, v.line, v.chunk, v.source, v.session, v.cwd, v.role, v.ts, v.uuid, v.preview, v.vec
FROM chat_match m JOIN chat_vectors v ON v.id = m.vector_id
WHERE m.file_id NOT IN (SELECT file_id FROM chat_stale)
ORDER BY m.id;

DELETE FROM chat_files WHERE id IN (SELECT file_id FROM chat_stale);
DELETE FROM chat_fts WHERE rowid IN (SELECT r.id FROM chat_rows r WHERE NOT EXISTS (SELECT 1 FROM chats c WHERE c.id = r.id));

CREATE TEMP TABLE memory_match AS
SELECT v.id AS vector_id,
       (SELECT min(r.id) FROM memory_rows r WHERE r.file = v.file AND r.line = v.line) AS id
FROM memory_vectors v WHERE v.model = $model;

CREATE TEMP TABLE memory_keyed AS
SELECT count(id) = count(*) AND count(DISTINCT id) = count(*)
       AND count(*) = (SELECT count(*) FROM memory_rows) AS keyed
FROM memory_match;

INSERT INTO memories(id, file, line, ts, theme, title, description, text_hash, vec)
SELECT CASE WHEN (SELECT keyed FROM memory_keyed) THEN m.id ELSE v.id END,
       v.file, v.line, v.ts, v.theme, v.title, v.description, v.text_hash, v.vec
FROM memory_match m JOIN memory_vectors v ON v.id = m.vector_id
ORDER BY v.id;

-- Unmatched memory full text is rewritten whole by the next index.
INSERT INTO memory_fts(memory_fts) SELECT 'delete-all' FROM memory_keyed WHERE NOT keyed;

INSERT INTO doc_vec(passage_id, v)
SELECT passage_id, v FROM doc_vec_v4 WHERE model = $model;

DELETE FROM settings WHERE key = 'chats';
INSERT INTO settings(key, value)
SELECT 'model', $model
WHERE EXISTS (SELECT 1 FROM chat_vector_models WHERE model = $model)
   OR EXISTS (SELECT 1 FROM memory_vector_models WHERE model = $model)
   OR EXISTS (SELECT 1 FROM doc_vec);
INSERT INTO settings(key, value)
SELECT 'dim', CAST(coalesce(
    (SELECT dim FROM chat_vector_models WHERE model = $model),
    (SELECT dimensions FROM memory_vector_models WHERE model = $model),
    $dim) AS TEXT)
WHERE EXISTS (SELECT 1 FROM settings WHERE key = 'model');
INSERT INTO settings(key, value)
SELECT 'include_agents', CAST(include_agents AS TEXT) FROM chat_vector_models WHERE model = $model;
INSERT INTO settings(key, value)
SELECT 'sources', CAST(sources AS TEXT) FROM chat_vector_models WHERE model = $model;
INSERT INTO settings(key, value)
SELECT 'built_at', built_at FROM memory_vector_models WHERE model = $model;

DROP TABLE chat_match;
DROP TABLE chat_stale;
DROP TABLE memory_match;
DROP TABLE memory_keyed;
DROP TABLE chat_rows;
DROP TABLE chat_vectors;
DROP TABLE chat_vector_files;
DROP TABLE chat_vector_models;
DROP TABLE memory_rows;
DROP TABLE memory_vectors;
DROP TABLE memory_vector_models;
DROP TABLE doc_vec_v4;

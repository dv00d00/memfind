DROP TABLE IF EXISTS memory_fts;
DROP TABLE IF EXISTS memory_rows;
DROP TABLE IF EXISTS memory_vectors;
DROP TABLE IF EXISTS memory_vector_models;
DROP TABLE IF EXISTS chat_fts;
DROP TABLE IF EXISTS chat_prefix;
DROP TABLE IF EXISTS chat_rows;
DROP TABLE IF EXISTS chat_files;
DROP TABLE IF EXISTS chat_vectors;
DROP TABLE IF EXISTS chat_vector_files;
DROP TABLE IF EXISTS chat_vector_models;
DROP TABLE IF EXISTS doc_fts;
DROP TABLE IF EXISTS doc_vec;
DROP TABLE IF EXISTS doc_passages;
DROP TABLE IF EXISTS doc_files;
-- Collection roots are user registrations and cannot be recovered by indexing.
DROP TABLE IF EXISTS settings;

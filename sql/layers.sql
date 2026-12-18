-- Raw layer: unmodified extracts from sprint CSV files
CREATE TABLE IF NOT EXISTS raw.user_stories (
    id              BIGSERIAL PRIMARY KEY,
    source_file     TEXT NOT NULL,
    raw_payload     JSONB NOT NULL,
    loaded_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Cleaned layer: parsed description + effort
CREATE TABLE IF NOT EXISTS cleaned.user_stories (
    id              BIGSERIAL PRIMARY KEY,
    description     TEXT NOT NULL,
    effort          DOUBLE PRECISION NOT NULL CHECK (effort > 0),
    module          TEXT,
    source_file     TEXT,
    cleaned_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cleaned_effort ON cleaned.user_stories (effort);
CREATE INDEX IF NOT EXISTS idx_cleaned_source ON cleaned.user_stories (source_file);

-- Features layer: ML-ready engineered attributes
CREATE TABLE IF NOT EXISTS features.story_features (
    id                  BIGSERIAL PRIMARY KEY,
    description         TEXT NOT NULL,
    effort              DOUBLE PRECISION NOT NULL,
    module              TEXT,
    source_file         TEXT,
    sprint              INTEGER,
    text_len            INTEGER,
    word_count          INTEGER,
    module_hash         INTEGER,
    has_colon           INTEGER,
    module_effort_mean  DOUBLE PRECISION,
    module_effort_std   DOUBLE PRECISION,
    module_count        INTEGER,
    emb_norm            DOUBLE PRECISION,
    emb_mean            DOUBLE PRECISION,
    emb_std             DOUBLE PRECISION,
    emb_max             DOUBLE PRECISION,
    emb_min             DOUBLE PRECISION,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_features_sprint ON features.story_features (sprint);
CREATE INDEX IF NOT EXISTS idx_features_module_hash ON features.story_features (module_hash);

-- Enriched layer: domain tags and complexity heuristics
CREATE TABLE IF NOT EXISTS enriched.story_enriched (
    id                  BIGSERIAL PRIMARY KEY,
    description         TEXT NOT NULL,
    effort              DOUBLE PRECISION NOT NULL,
    module              TEXT,
    source_file         TEXT,
    sprint              INTEGER,
    text_len            INTEGER,
    word_count          INTEGER,
    module_hash         INTEGER,
    has_colon           INTEGER,
    module_effort_mean  DOUBLE PRECISION,
    module_effort_std   DOUBLE PRECISION,
    module_count        INTEGER,
    emb_norm            DOUBLE PRECISION,
    emb_mean            DOUBLE PRECISION,
    emb_std             DOUBLE PRECISION,
    emb_max             DOUBLE PRECISION,
    emb_min             DOUBLE PRECISION,
    domain_tag          TEXT,
    complexity_score    DOUBLE PRECISION,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Offline feature store entity table (5+ key features)
CREATE TABLE IF NOT EXISTS feature_store.story_offline (
    entity_id           TEXT PRIMARY KEY,
    sprint              INTEGER,
    text_len            INTEGER,
    word_count          INTEGER,
    module_hash         INTEGER,
    module_effort_mean  DOUBLE PRECISION,
    emb_norm            DOUBLE PRECISION,
    emb_mean            DOUBLE PRECISION,
    domain_tag          TEXT,
    complexity_score    DOUBLE PRECISION,
    effort              DOUBLE PRECISION,
    description         TEXT,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

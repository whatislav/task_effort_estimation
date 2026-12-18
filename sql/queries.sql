-- Useful analytical / backfill queries for the feature store

-- Historical backfill from features layer into offline feature store
INSERT INTO feature_store.story_offline AS t (
    entity_id,
    sprint,
    text_len,
    word_count,
    module_hash,
    module_effort_mean,
    emb_norm,
    emb_mean,
    domain_tag,
    complexity_score,
    effort,
    description,
    updated_at
)
SELECT DISTINCT ON (md5(f.description || ':' || COALESCE(f.source_file, '') || ':' || f.effort::text))
    md5(f.description || ':' || COALESCE(f.source_file, '') || ':' || f.effort::text) AS entity_id,
    f.sprint,
    f.text_len,
    f.word_count,
    f.module_hash,
    f.module_effort_mean,
    f.emb_norm,
    f.emb_mean,
    e.domain_tag,
    e.complexity_score,
    f.effort,
    f.description,
    NOW()
FROM features.story_features f
LEFT JOIN enriched.story_enriched e
    ON e.description = f.description
   AND e.effort = f.effort
   AND COALESCE(e.source_file, '') = COALESCE(f.source_file, '')
ORDER BY md5(f.description || ':' || COALESCE(f.source_file, '') || ':' || f.effort::text)
ON CONFLICT (entity_id) DO UPDATE SET
    sprint = EXCLUDED.sprint,
    text_len = EXCLUDED.text_len,
    word_count = EXCLUDED.word_count,
    module_hash = EXCLUDED.module_hash,
    module_effort_mean = EXCLUDED.module_effort_mean,
    emb_norm = EXCLUDED.emb_norm,
    emb_mean = EXCLUDED.emb_mean,
    domain_tag = EXCLUDED.domain_tag,
    complexity_score = EXCLUDED.complexity_score,
    effort = EXCLUDED.effort,
    description = EXCLUDED.description,
    updated_at = NOW();

-- Target balance / distribution check
SELECT
    WIDTH_BUCKET(effort, 1, 13, 6) AS bucket,
    COUNT(*) AS n,
    ROUND(AVG(effort)::numeric, 2) AS avg_effort
FROM cleaned.user_stories
GROUP BY 1
ORDER BY 1;

-- Layer row counts
SELECT 'raw' AS layer, COUNT(*) FROM raw.user_stories
UNION ALL
SELECT 'cleaned', COUNT(*) FROM cleaned.user_stories
UNION ALL
SELECT 'features', COUNT(*) FROM features.story_features
UNION ALL
SELECT 'enriched', COUNT(*) FROM enriched.story_enriched
UNION ALL
SELECT 'feature_store', COUNT(*) FROM feature_store.story_offline;

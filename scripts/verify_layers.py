from sqlalchemy import create_engine, text
import pandas as pd
from src.utils.config import get_settings

get_settings.cache_clear()
engine = create_engine(get_settings().sqlalchemy_url)
q = text(
    """
    SELECT 'raw' AS layer, COUNT(*) AS n FROM raw.user_stories
    UNION ALL SELECT 'cleaned', COUNT(*) FROM cleaned.user_stories
    UNION ALL SELECT 'features', COUNT(*) FROM features.story_features
    UNION ALL SELECT 'enriched', COUNT(*) FROM enriched.story_enriched
    UNION ALL SELECT 'feature_store', COUNT(*) FROM feature_store.story_offline
    """
)
print(pd.read_sql(q, engine))

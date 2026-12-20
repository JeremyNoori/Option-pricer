-- Option pricer: Supabase schema (run once in the SQL editor).
-- Only the shared market-data cache is used by the app and the refresh job.
--
-- Access model: the app connects with the publishable (anon) key. That key can
-- read the cache and upsert rows, but cannot delete, and every row must look
-- like a cache entry (key format + size limit). Row Level Security is on, and
-- nothing else in the database is exposed to the anon key.

CREATE TABLE IF NOT EXISTS public.market_data_cache (
    cache_key  TEXT PRIMARY KEY
               CHECK (cache_key ~ '^[A-Za-z0-9_:.\-]{1,120}$'),
    data       JSONB NOT NULL
               CHECK (pg_column_size(data) < 2000000),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_mdc_updated ON public.market_data_cache (updated_at);

ALTER TABLE public.market_data_cache ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Allow all"    ON public.market_data_cache;
DROP POLICY IF EXISTS "cache read"   ON public.market_data_cache;
DROP POLICY IF EXISTS "cache insert" ON public.market_data_cache;
DROP POLICY IF EXISTS "cache update" ON public.market_data_cache;

CREATE POLICY "cache read"   ON public.market_data_cache FOR SELECT TO anon USING (true);
CREATE POLICY "cache insert" ON public.market_data_cache FOR INSERT TO anon WITH CHECK (true);
CREATE POLICY "cache update" ON public.market_data_cache FOR UPDATE TO anon USING (true) WITH CHECK (true);
-- No DELETE policy, so the anon key cannot delete rows.

-- Table-level privileges to match the policies (no DELETE / TRUNCATE).
REVOKE ALL ON public.market_data_cache FROM anon, authenticated;
GRANT SELECT, INSERT, UPDATE ON public.market_data_cache TO anon;

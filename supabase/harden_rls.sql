-- Tighten Row Level Security for the option pricer.
-- Before: every table had  FOR ALL USING (true)  — anyone holding the
-- publishable key could read, rewrite or delete every row, including the
-- market data the pricer trusts.
-- After:  the app (publishable / anon key) can read the market data cache and
-- upsert it, but cannot delete anything. The unused user tables are closed to
-- the anon key entirely; the service role bypasses RLS as before.

DROP POLICY IF EXISTS "Allow all" ON market_data_cache;
DROP POLICY IF EXISTS "Allow all" ON saved_quotes;
DROP POLICY IF EXISTS "Allow all" ON vol_snapshots;
DROP POLICY IF EXISTS "Allow all" ON strategy_results;

CREATE POLICY "anon read cache"   ON market_data_cache FOR SELECT TO anon USING (true);
CREATE POLICY "anon insert cache" ON market_data_cache FOR INSERT TO anon WITH CHECK (true);
CREATE POLICY "anon update cache" ON market_data_cache FOR UPDATE TO anon USING (true) WITH CHECK (true);
-- No DELETE policy: deletes are refused for the anon key.
-- saved_quotes / vol_snapshots / strategy_results: no anon policies, so the
-- anon key can't touch them (RLS stays enabled).

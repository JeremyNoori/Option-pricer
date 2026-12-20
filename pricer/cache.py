"""Caching: Supabase shared cache, per-session cache, and the manual-refresh switch."""
import time as _time_mod
import warnings

import streamlit as st

warnings.filterwarnings("ignore")
from pricer.config import _NO_EXPIRY_S  # noqa: F401



# Supabase backend (optional — loaded lazily to avoid SessionInfo errors)
_SUPABASE_IMPORTS_OK = False



def _force_live():
    try:
        return bool(st.session_state.get("_force_live", False))
    except Exception:
        return False


def _request_live_refresh():
    """Clear every cache and make the next run pull fresh data from the APIs."""
    st.cache_data.clear()
    st.session_state["_force_live"] = True


def _db_get(cache_key, max_age_s=None):
    """Read from Supabase DB cache. Ignores age; bypassed after a Refresh click."""
    if _force_live():
        return None
    try:
        from supabase_config import db_cache_get
        return db_cache_get(cache_key, _NO_EXPIRY_S)
    except Exception:
        return None


def _db_set(cache_key, data):
    """Write to Supabase DB cache. Fire-and-forget."""
    try:
        from supabase_config import db_cache_set
        db_cache_set(cache_key, data)
    except Exception:
        pass




def _cache_get(key):
    """Read from session_state cache with TTL check."""
    entry = st.session_state.get(f"_cache_{key}")
    if entry is None:
        return None
    data, expiry = entry
    if _time_mod.time() > expiry:
        return None  # expired
    return data


def _cache_set(key, data, ttl):
    """Write to session_state cache with TTL."""
    st.session_state[f"_cache_{key}"] = (data, _time_mod.time() + ttl)




def _cache_clear_all():
    """Clear all cache entries from session_state."""
    keys_to_delete = [k for k in st.session_state if k.startswith("_cache_")]
    for k in keys_to_delete:
        del st.session_state[k]


def cache_stats():
    """Return summary of cached entries."""
    entries = {}
    for k, v in st.session_state.items():
        if k.startswith("_cache_"):
            clean_key = k[7:]  # strip _cache_ prefix
            _, expiry = v
            remaining = max(0, expiry - _time_mod.time())
            entries[clean_key] = {
                'remaining_s': int(remaining),
                'alive': remaining > 0,
            }
    return entries

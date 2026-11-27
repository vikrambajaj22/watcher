import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from app.auth.trakt_auth import refresh_token
from app.config.settings import settings
from app.dao.history import get_watch_history, store_watch_history
from app.dao.watchlist import (
    clear_watchlist_items_in_history,
    remove_watchlist_items_from_trakt,
)
from app.tmdb_client import get_metadata
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Trakt paginates /sync/watched (default 100/page) as of 2026-07-03. Fetch all pages.
TRAKT_PAGE_LIMIT = 100


def _fetch_trakt_paginated(url, params=None):
    """Fetch all pages of a paginated Trakt endpoint, following X-Pagination headers.

    Returns (items, ok): the concatenated list and whether the first request succeeded.
    """
    items = []
    page = 1
    while True:
        query = {"page": page, "limit": TRAKT_PAGE_LIMIT, **(params or {})}
        resp = requests.get(url, headers=settings.trakt_headers, params=query)
        if resp.status_code != 200:
            if page == 1:
                logger.warning("Failed to fetch %s: %s", url, resp.status_code)
                return [], False
            logger.warning(
                "Failed to fetch page %s of %s: %s", page, url, resp.status_code
            )
            break
        items.extend(resp.json() or [])
        page_count = int(resp.headers.get("X-Pagination-Page-Count") or 1)
        if page >= page_count:
            break
        page += 1
    return items, True


def _ensure_valid_token():
    """Refresh Trakt token if it's expired or about to expire."""
    token_file = settings.TRAKT_TOKEN_FILE
    if not os.path.exists(token_file):
        logger.warning("Token file not found. Sync will fail.")
        return

    try:
        with open(token_file) as f:
            data = json.load(f)

        created_at = data.get("created_at", 0)
        expires_in = data.get("expires_in", 604800)  # default 7 days
        current_time = int(time.time())
        token_age = current_time - created_at

        # refresh if token is expired or will expire within 1 hour (3600 seconds)
        if token_age > (expires_in - 3600):
            logger.info(
                "Token expired or expiring soon (age: %s seconds, expires_in: %s). Refreshing...",
                token_age,
                expires_in,
            )
            refresh_token()
            logger.info("Token refreshed successfully.")
    except Exception as e:
        logger.error("Error checking/refreshing token: %s", repr(e), exc_info=True)
        # continue anyway - let the API call fail if token is actually invalid



_METADATA_FIELDS = (
    "poster_path", "overview", "runtime_minutes", "episode_runtime_minutes",
    "tmdb_keywords", "genres", "popularity", "vote_average", "total_episodes",
    "tmdb_season_episode_counts", "tmdb_status", "tmdb_fetched_at",
)
_DAY = 86400


def _cached_metadata(item):
    fields = {field: item[field] for field in _METADATA_FIELDS if field in item}
    if "tmdb_season_episode_counts" not in fields and item.get("season_completion_count"):
        fields["tmdb_season_episode_counts"] = {
            season: stats["total_episodes"]
            for season, stats in item["season_completion_count"].items()
            if stats.get("total_episodes")
        }
    return fields


def _sync_metadata(media_type, tmdb_id, previous, now, episodes):
    cached = _cached_metadata(previous)
    season_counts = cached.get("tmdb_season_episode_counts") or {}
    ttl = 30 * _DAY
    if media_type == "tv" and cached.get("tmdb_status") not in {"Ended", "Canceled"}:
        ttl = _DAY
    new_episode = any(
        episode > season_counts.get(str(season), 0)
        for season, episode in episodes
        if season > 0
    )
    fetched_at = cached.get("tmdb_fetched_at")
    if fetched_at is not None and now - fetched_at < ttl and not new_episode:
        return cached

    try:
        meta = get_metadata(tmdb_id, media_type=media_type)
        if not meta:
            return cached
        keyword_key = "keywords" if media_type == "movie" else "results"
        fields = {
            "poster_path": meta.get("poster_path"),
            "overview": meta.get("overview", ""),
            "tmdb_keywords": [
                k["name"].lower()
                for k in ((meta.get("keywords") or {}).get(keyword_key) or [])
                if k.get("name")
            ],
            "genres": [g["name"] for g in (meta.get("genres") or []) if g.get("name")],
            "tmdb_fetched_at": now,
        }
        for key in ("popularity", "vote_average"):
            if meta.get(key) is not None:
                fields[key] = float(meta[key])
        if media_type == "movie" and meta.get("runtime"):
            fields["runtime_minutes"] = int(meta["runtime"])
        if media_type == "tv":
            fields["total_episodes"] = meta.get("number_of_episodes")
            fields["tmdb_status"] = meta.get("status")
            fields["tmdb_season_episode_counts"] = {
                str(season["season_number"]): season["episode_count"]
                for season in (meta.get("seasons") or [])
                if season.get("season_number") is not None and season.get("episode_count") is not None
            }
            runtimes = meta.get("episode_run_time") or []
            if runtimes:
                fields["episode_runtime_minutes"] = int(runtimes[0])
        return fields
    except Exception as exc:
        logger.warning("Could not fetch TMDB metadata for %s %s: %r", media_type, tmdb_id, exc)
        return cached


def _apply_metadata(item, metadata):
    for key, value in metadata.items():
        if key not in {"poster_path", "overview"} or not item.get(key):
            item[key] = value


def sync_trakt_history():
    # ensure token is valid before syncing
    _ensure_valid_token()

    all_history = []
    seen_movies = {}
    seen_shows = {}
    unique = set()
    # --- Movies: use /sync/watched/movies for full watched list ---
    try:
        movies_data, ok = _fetch_trakt_paginated(
            settings.TRAKT_WATCHED_MOVIES_API_URL
        )
        if ok:
            logger.info("Fetched %s watched movies from Trakt", len(movies_data))
            for item in movies_data:
                movie = item.get("movie") or {}
                ids = movie.get("ids") or {}
                raw_tmdb_movie_id = ids.get("tmdb")
                if raw_tmdb_movie_id is None:
                    continue
                try:
                    tmdb_movie_id = int(raw_tmdb_movie_id)
                except (TypeError, ValueError):
                    logger.warning("Skipping movie with invalid TMDB id: %r", raw_tmdb_movie_id)
                    continue
                unique.add(("movie", tmdb_movie_id))
                watched_at = item.get("last_watched_at")
                plays = int(item.get("plays") or 0)
                movie_entry = seen_movies.setdefault(
                    tmdb_movie_id,
                    {
                        "item": item,
                        "count": 0,
                        "earliest": watched_at,
                        "latest": watched_at,
                    },
                )
                movie_entry["count"] += plays
                if watched_at:
                    if (
                        not movie_entry["earliest"]
                        or watched_at < movie_entry["earliest"]
                    ):
                        movie_entry["earliest"] = watched_at
                    if not movie_entry["latest"] or watched_at > movie_entry["latest"]:
                        movie_entry["latest"] = watched_at
    except Exception as e:
        logger.error("Error fetching Trakt watched movies: %s", repr(e), exc_info=True)

    # --- Shows: use /sync/watched/shows for full watched list + per-episode plays ---
    # extended=progress is required for per-season/episode data (new Trakt default omits it).
    try:
        shows_data, ok = _fetch_trakt_paginated(
            settings.TRAKT_WATCHED_SHOWS_API_URL,
            params={"extended": "progress"},
        )
        if ok:
            logger.info("Fetched %s watched shows from Trakt", len(shows_data))
            for item in shows_data:
                show = item.get("show") or {}
                ids = show.get("ids") or {}
                raw_tmdb_show_id = ids.get("tmdb")
                if raw_tmdb_show_id is None:
                    continue
                try:
                    tmdb_show_id = int(raw_tmdb_show_id)
                except (TypeError, ValueError):
                    logger.warning("Skipping show with invalid TMDB id: %r", raw_tmdb_show_id)
                    continue
                unique.add(("tv", tmdb_show_id))

                # Build episode watch map from seasons/episodes
                episodes_map = {}
                episode_watch_total = 0
                earliest = None
                latest = None
                seasons = item.get("seasons") or []
                saw_watch_activity = bool(item.get("last_watched_at")) or int(item.get("plays") or 0) > 0
                for season in seasons:
                    season_number = season.get("number")
                    if season_number is None:
                        continue
                    for ep in season.get("episodes") or []:
                        ep_number = ep.get("number")
                        if ep_number is None:
                            continue
                        ep_key = (season_number, ep_number)
                        plays = int(ep.get("plays") or 0)
                        episodes_map[ep_key] = episodes_map.get(ep_key, 0) + plays
                        episode_watch_total += plays
                        ep_last = ep.get("last_watched_at") or item.get(
                            "last_watched_at"
                        )
                        if ep_last:
                            if not earliest or ep_last < earliest:
                                earliest = ep_last
                            if not latest or ep_last > latest:
                                latest = ep_last

                if not episodes_map and not saw_watch_activity:
                    # no usable episode data and no item-level watch activity; skip
                    continue

                show_entry = seen_shows.setdefault(
                    tmdb_show_id,
                    {
                        "item": item,
                        "episodes": {},
                        "episode_watch_total": 0,
                        "earliest": earliest,
                        "latest": latest,
                    },
                )
                # merge episodes and totals in case of duplicates
                for k, v in episodes_map.items():
                    show_entry["episodes"][k] = show_entry["episodes"].get(k, 0) + v
                show_entry["episode_watch_total"] += episode_watch_total
                if earliest:
                    if not show_entry["earliest"] or earliest < show_entry["earliest"]:
                        show_entry["earliest"] = earliest
                if latest:
                    if not show_entry["latest"] or latest > show_entry["latest"]:
                        show_entry["latest"] = latest
    except Exception as e:
        logger.error("Error fetching Trakt watched shows: %s", repr(e), exc_info=True)

    logger.info("Total unique items from Trakt watched lists: %s", len(unique))

    if not seen_movies and not seen_shows:
        return
    current_history = get_watch_history()
    current_map = {(item.get("media_type"), item.get("id")): item for item in current_history}
    now = time.time()
    with ThreadPoolExecutor(max_workers=6) as executor:
        metadata = {
            (media_type, tmdb_id): executor.submit(
                _sync_metadata, media_type, tmdb_id,
                current_map.get((media_type, tmdb_id), {}), now, entry.get("episodes", {}),
            )
            for media_type, entries in (("movie", seen_movies), ("tv", seen_shows))
            for tmdb_id, entry in entries.items()
        }

    for tmdb_id, movie in seen_movies.items():
        item = movie["item"]
        movie_data = item.copy()
        if "movie" in movie_data and isinstance(movie_data["movie"], dict):
            for k, v in movie_data["movie"].items():
                if k not in movie_data:
                    movie_data[k] = v
            del movie_data["movie"]
        movie_data["media_type"] = "movie"
        movie_data["id"] = tmdb_id
        if "type" in movie_data:
            del movie_data["type"]
        movie_data["watch_count"] = movie["count"]
        movie_data["earliest_watched_at"] = movie["earliest"]
        movie_data["latest_watched_at"] = movie["latest"]
        # for movies, rewatch_engagement = watch_count (they're always 100% completion)
        movie_data["rewatch_engagement"] = float(movie["count"])
        _apply_metadata(movie_data, metadata["movie", tmdb_id].result())
        all_history.append(movie_data)

    for tmdb_id, show in seen_shows.items():
        item = show["item"]
        show_data = item.copy()
        show_data["media_type"] = "tv"
        if "show" in show_data and isinstance(show_data["show"], dict):
            for k, v in show_data["show"].items():
                if k not in show_data:
                    show_data[k] = v
            del show_data["show"]
        if "episode" in show_data:
            del show_data["episode"]
        show_data["id"] = tmdb_id

        _apply_metadata(show_data, metadata["tv", tmdb_id].result())
        total_episodes = show_data.get("total_episodes")
        season_episode_counts = show_data.get("tmdb_season_episode_counts") or {}
        watched_episodes = len(show["episodes"])
        show_data["watched_episodes"] = watched_episodes
        show_data["total_episodes"] = total_episodes
        # calculate show completion ratio: unique episodes watched / total episodes
        show_data["completion_ratio"] = (
            watched_episodes / total_episodes if total_episodes else 0.0
        )
        # calculate watch_count (number of times all episodes were watched)
        if total_episodes and watched_episodes == total_episodes:
            watch_count = min(show["episodes"].values())
        else:
            watch_count = 0
        show_data["watch_count"] = watch_count
        show_data["episode_watch_count"] = show["episode_watch_total"]
        show_data["earliest_watched_at"] = show["earliest"]
        show_data["latest_watched_at"] = show["latest"]
        # rewatch_engagement for TV shows
        # = average_watches_per_episode * completion_ratio
        # this represents the effective engagement multiplier
        if watched_episodes > 0:
            avg_watches_per_episode = show["episode_watch_total"] / watched_episodes
            rewatch_engagement = avg_watches_per_episode * show_data["completion_ratio"]
        else:
            rewatch_engagement = 0.0
        show_data["rewatch_engagement"] = rewatch_engagement
        # calculate season completion counts
        season_completion_count = {}
        # build a mapping: season -> [episode watch counts]
        season_episode_watches = {}
        for (season, episode), count in show["episodes"].items():
            season_episode_watches.setdefault(str(season), []).append(count)
        for season, episode_counts in season_episode_watches.items():
            num_episodes = season_episode_counts.get(season)
            if num_episodes:
                episodes_watched = len(episode_counts)
                min_watch_count = min(episode_counts) if episode_counts else 0
                # calculate completion ratio: unique episodes watched / total episodes
                completion_ratio = (
                    episodes_watched / num_episodes if num_episodes else 0.0
                )
                # calculate average watch count for the season
                avg_watch_count = (
                    sum(episode_counts) / num_episodes if num_episodes else 0.0
                )
                entry = {
                    "episodes_watched": episodes_watched,
                    "total_episodes": num_episodes,
                    "min_watch_count": min_watch_count,
                    "completion_ratio": completion_ratio,
                    "avg_watch_count": avg_watch_count,
                }
                entry["partial"] = episodes_watched == num_episodes
                season_completion_count[str(season)] = entry
        show_data["media_type"] = "tv"
        if "type" in show_data:
            del show_data["type"]
        show_data["season_completion_count"] = season_completion_count
        all_history.append(show_data)

    logger.info(
        "Total unique movies: %s, unique shows: %s", len(seen_movies), len(seen_shows)
    )
    if not current_history:
        logger.info("No existing watch history found, updating database.")
        store_watch_history(all_history)
        return

    def hash_history(hist):
        def item_key(item):
            if item.get("media_type") == "movie":
                return (
                    "movie",
                    item.get("id"),
                    item.get("watch_count"),
                    item.get("rewatch_engagement"),
                    item.get("earliest_watched_at"),
                    item.get("latest_watched_at"),
                    item.get("runtime_minutes"),
                )
            else:
                # for shows, include season_completion_count as a sorted tuple for hash stability
                season_completion = item.get("season_completion_count", {})
                # convert to sorted tuple of (season, tuple(sorted(entry.items())))
                season_completion_tuple = tuple(
                    sorted(
                        (season, tuple(sorted(entry.items())))
                        for season, entry in season_completion.items()
                    )
                )
                return (
                    "tv",
                    item.get("id"),
                    item.get("watch_count"),
                    item.get("rewatch_engagement"),
                    item.get("episode_watch_count"),
                    item.get("watched_episodes"),
                    item.get("total_episodes"),
                    item.get("earliest_watched_at"),
                    item.get("latest_watched_at"),
                    item.get("episode_runtime_minutes"),
                    season_completion_tuple,
                )

        sorted_hist = sorted(hist, key=item_key)
        return hashlib.sha256(
            json.dumps(
                [item_key(item) for item in sorted_hist], sort_keys=True
            ).encode()
        ).hexdigest()

    def metadata_changed(item):
        previous = current_map.get((item.get("media_type"), item.get("id")), {})
        return any(item.get(field) != previous.get(field) for field in _METADATA_FIELDS)

    if any(map(metadata_changed, all_history)) or hash_history(all_history) != hash_history(current_history):
        logger.info("Watch history changed or new enrichment fields added, updating database.")
        store_watch_history(all_history)
    else:
        logger.info("Watch history unchanged, not updating database.")

    watched_by_type = {
        "movie": set(seen_movies.keys()),
        "tv": set(seen_shows.keys()),
    }
    logger.info(
        "Checking watchlist cleanup for %d movie id(s) and %d show id(s).",
        len(watched_by_type.get("movie", set())),
        len(watched_by_type.get("tv", set())),
    )
    local_cleared = clear_watchlist_items_in_history(watched_by_type)
    trakt_cleared = remove_watchlist_items_from_trakt(watched_by_type)
    cleared = local_cleared + trakt_cleared
    if cleared:
        logger.info(
            "Removed %d watchlist item(s) now in watch history (%d local, %d from Trakt).",
            cleared,
            local_cleared,
            trakt_cleared,
        )
    else:
        logger.info("No watchlist items needed cleanup during this sync.")
    return {"watchlist_cleared": cleared}

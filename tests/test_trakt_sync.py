import unittest
from unittest.mock import patch

from app import trakt_sync


class DummyResponse:
    def __init__(self, payload, headers=None):
        self._payload = payload
        self.headers = headers or {"X-Pagination-Page-Count": "1"}
        self.status_code = 200

    def json(self):
        return self._payload


class TraktSyncTests(unittest.TestCase):
    def test_metadata_cache_refreshes_for_new_episode_and_keeps_data_on_failure(self):
        now = 1_000_000
        cached = {
            "tmdb_fetched_at": now - 60,
            "tmdb_status": "Returning Series",
            "tmdb_season_episode_counts": {"1": 8},
            "total_episodes": 8,
        }
        with patch.object(trakt_sync, "get_metadata") as fetch:
            self.assertEqual(trakt_sync._sync_metadata("tv", 1, cached, now, [(1, 8)]), cached)
            fetch.assert_not_called()
            fetch.side_effect = RuntimeError("TMDB unavailable")
            self.assertEqual(trakt_sync._sync_metadata("tv", 1, cached, now, [(1, 9)]), cached)
            fetch.assert_called_once_with(1, media_type="tv")

        with patch.object(trakt_sync, "get_metadata", return_value={
            "status": "Returning Series",
            "number_of_episodes": 9,
            "seasons": [{"season_number": 1, "episode_count": 9}],
        }) as fetch:
            refreshed = trakt_sync._sync_metadata("tv", 1, cached, now, [(1, 9)])
            self.assertEqual(refreshed["total_episodes"], 9)
            self.assertEqual(refreshed["tmdb_fetched_at"], now)
            self.assertEqual(trakt_sync._sync_metadata("tv", 1, refreshed, now, [(1, 9)]), refreshed)
            fetch.assert_called_once()

    def test_sync_passes_integer_tmdb_ids_to_watchlist_cleanup(self):
        movies_payload = [
            {
                "movie": {"ids": {"tmdb": "101"}},
                "last_watched_at": "2024-01-01T00:00:00Z",
                "plays": 1,
            }
        ]
        shows_payload = [
            {
                "show": {"ids": {"tmdb": "202"}},
                "seasons": [
                    {
                        "number": 1,
                        "episodes": [{"number": 1, "plays": 1, "last_watched_at": "2024-01-01T00:00:00Z"}],
                    }
                ],
                "last_watched_at": "2024-01-01T00:00:00Z",
            }
        ]

        with patch.object(
            trakt_sync.requests,
            "get",
            side_effect=[DummyResponse(movies_payload), DummyResponse(shows_payload)],
        ), patch.object(trakt_sync, "get_watch_history", return_value=[{"id": 1, "media_type": "movie"}]), patch.object(trakt_sync, "store_watch_history"), patch.object(trakt_sync, "get_metadata", return_value={}), patch.object(trakt_sync, "clear_watchlist_items_in_history") as cleanup_mock, patch.object(trakt_sync, "remove_watchlist_items_from_trakt", return_value=0):
            trakt_sync.sync_trakt_history()

        watched_ids = cleanup_mock.call_args.args[0]
        self.assertEqual(watched_ids["movie"], {101})
        self.assertEqual(watched_ids["tv"], {202})


if __name__ == "__main__":
    unittest.main()

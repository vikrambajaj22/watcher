import json
import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.env")),
        extra="allow",
    )

    TRAKT_CLIENT_ID: str
    TRAKT_CLIENT_SECRET: str
    TRAKT_TOKEN_FILE: str = ".env.trakt_token"
    TRAKT_REDIRECT_URI: str
    TMDB_API_KEY: str
    OPENAI_API_KEY: str
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DB_NAME: str = "watcher"
    TRAKT_LAST_ACTIVITIES_API_URL: str = "https://api.trakt.tv/sync/last_activities"
    TRAKT_HISTORY_API_URL: str = "https://api.trakt.tv/sync/history"  # legacy, not used for full sync
    TRAKT_WATCHED_MOVIES_API_URL: str = (
        "https://api.trakt.tv/sync/watched/movies"
    )
    TRAKT_WATCHED_SHOWS_API_URL: str = "https://api.trakt.tv/sync/watched/shows"
    TRAKT_CALENDAR_SHOWS_API_URL: str = "https://api.trakt.tv/calendars/my/shows"
    TRAKT_MOVIE_LIST_ID: str = "watchlist-movies"
    TRAKT_TV_LIST_ID: str = "watchlist-shows"
    TMDB_API_URL: str = "https://api.themoviedb.org/3"
    OPENAI_API_BASE_URL: str = "https://api.openai.com/v1"
    # Responses API models and reasoning (overridable via .env).
    LLM_MODEL: str = "gpt-6-luna"
    LLM_REASONING_EFFORT: str = "none"
    CHAT_MODEL: str = "gpt-6-luna"
    CHAT_REASONING_EFFORT: str = "none"
    CHAT_VERIFY_MODEL: str = "gpt-6-luna"
    # Browser UI origin after Trakt OAuth (Vite dev and Trakt app should use this port, e.g. http://localhost:8501).
    UI_BASE_URL: str = "http://localhost:8501"

    @property
    def TRAKT_ACCESS_TOKEN(self):
        if os.path.exists(self.TRAKT_TOKEN_FILE):
            with open(self.TRAKT_TOKEN_FILE) as f:
                data = json.load(f)
                return data.get("access_token", "")
        return ""

    @property
    def trakt_headers(self):
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.TRAKT_ACCESS_TOKEN}",
            "trakt-api-version": "2",
            "trakt-api-key": self.TRAKT_CLIENT_ID,
        }


settings = Settings()

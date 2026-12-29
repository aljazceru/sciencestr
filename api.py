"""ScienceStr HTTP API entrypoint."""

from sciencestr.api import create_app
from sciencestr.config import Settings

settings = Settings()
app = create_app(settings=settings)

if __name__ == "__main__":
    app.run(host=settings.api_host, port=settings.api_port)

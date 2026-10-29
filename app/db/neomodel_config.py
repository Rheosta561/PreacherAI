import logging
from urllib.parse import quote

from neomodel import get_config

from app.core.config import settings

logger = logging.getLogger(__name__)


def configure_neomodel() -> None:
    try:
        username = quote(settings.NEO4J_USERNAME, safe="")
        password = quote(settings.NEO4J_PASSWORD, safe="")

        database_url = (
            f"{settings.NEO4J_URI.split('://')[0]}://"
            f"{username}:{password}@"
            f"{settings.NEO4J_URI.split('://', 1)[1]}"
        )

        config = get_config()
        config.database_url = database_url
        config.database_name = settings.NEO4J_DATABASE

        logger.info("Neomodel configuration initialized successfully.")

    except Exception:
        logger.exception("Failed to configure Neomodel.")
        raise
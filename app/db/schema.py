"""Schema installation for Neomodel models.

Installs indexes and constraints for all registered ``StructuredNode``
subclasses using Neomodel's built-in schema support. The operation is
idempotent: existing constraints and indexes are left in place.
"""

import logging
import sys
from typing import TextIO

from neomodel import db

logger = logging.getLogger(__name__)


def install_schema(stdout: TextIO | None = None) -> None:
    """Install indexes and constraints for all registered Neomodel models.

    Imports the application models so they are registered as
    ``StructuredNode`` subclasses before schema installation. Idempotent:
    repeated calls do not recreate existing constraints and indexes.

    Arguments:
        stdout: Output stream used by Neomodel's schema installer.
    """
    if stdout is None:
        stdout = sys.stdout

    # Import all application models so they are registered as
    # StructuredNode subclasses before schema installation.
    from app.models import Exercise, User, Workout  # noqa: F401

    logger.info("Installing Neomodel indexes and constraints for registered models.")
    db.install_all_labels(stdout=stdout)
    logger.info("Neomodel indexes and constraints installation complete.")

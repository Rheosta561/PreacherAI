import logging 
from neo4j import GraphDatabase 
from neo4j.exceptions import Neo4jError

from app.core.config import settings

logger = logging.getLogger(__name__)
neo4j_driver = None

try:
    neo4j_driver = GraphDatabase.driver(
        settings.NEO4J_URI,
        auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD),
    )
    neo4j_driver.verify_connectivity()
    logger.info("Successfully connected to Neo4j database.")
except Exception as e:
    logger.exception("Failed to connect to Neo4j.")

    if neo4j_driver is not None:
        neo4j_driver.close()

    neo4j_driver = None
    raise

def close_neo4j_connection() -> None:
    global neo4j_driver

    if neo4j_driver is not None:
        neo4j_driver.close()
        neo4j_driver = None
        logger.info("Neo4j connection closed.")
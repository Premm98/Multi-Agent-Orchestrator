from agents.health_agent import HealthAgent
from agents.finance_agent import FinanceAgent
from agents.sports_agent import SportsAgent
from agents.videogames_agent import VideoGamesAgent

DOMAIN_AGENTS = {
    "health": HealthAgent,
    "finance": FinanceAgent,
    "sports": SportsAgent,
    "videogames": VideoGamesAgent,
}

__all__ = ["HealthAgent", "FinanceAgent", "SportsAgent", "VideoGamesAgent", "DOMAIN_AGENTS"]

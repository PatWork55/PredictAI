"""Contrats de requête et de réponse du service de prédiction."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.inference import WINDOW_SIZE


FiniteMeasure = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class Cycle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cycle: Annotated[int, Field(strict=True, ge=1)]
    sensors: dict[str, FiniteMeasure]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cycles: Annotated[list[Cycle], Field(min_length=WINDOW_SIZE, max_length=WINDOW_SIZE)]

    @field_validator("cycles")
    @classmethod
    def validate_continuity(cls, cycles: list[Cycle]) -> list[Cycle]:
        start = cycles[0].cycle
        if any(row.cycle != start + offset for offset, row in enumerate(cycles)):
            raise ValueError("Les 30 cycles doivent être consécutifs et dans l’ordre croissant.")
        return cycles

    def measurements(self, sensors: tuple[str, ...]) -> list[dict[str, float]]:
        """Vérifie les noms par rapport au manifeste chargé par le service."""
        expected = set(sensors)
        for observation in self.cycles:
            names = set(observation.sensors)
            if names != expected:
                missing = ", ".join(sorted(expected - names)) or "aucun"
                unexpected = ", ".join(sorted(names - expected)) or "aucun"
                raise ValueError(
                    f"Cycle {observation.cycle}. Capteurs manquants ({missing}) et inattendus ({unexpected})."
                )
        return [observation.sensors for observation in self.cycles]


class PredictionResponse(BaseModel):
    rul_cycles: float
    model_version: str
    last_cycle: int

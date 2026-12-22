"""Shared camera activity retrieval helpers for agent flows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


def camera_area_name(hass: HomeAssistant, camera_entity_id: str) -> str | None:
    """Return the name of the area a camera entity is in, if it has one."""
    entity_entry = er.async_get(hass).async_get(camera_entity_id)
    if entity_entry is None or not entity_entry.area_id:
        return None
    area_entry = ar.async_get(hass).async_get_area(entity_entry.area_id)
    return area_entry.name if area_entry else None


def get_camera_last_events_from_states(
    hass: HomeAssistant, camera_entity_id: str | None = None
) -> list[dict[str, Any]]:
    """Collect latest camera event attributes exposed by image entities."""
    results: list[dict[str, Any]] = []
    for image_state in hass.states.async_all("image"):
        cam_id = image_state.attributes.get("camera_id")
        if not isinstance(cam_id, str):
            continue
        if camera_entity_id is not None and cam_id != camera_entity_id:
            continue

        results.append(
            {
                "camera_entity_id": cam_id,
                "area": camera_area_name(hass, cam_id),
                "last_event": image_state.attributes.get("last_event"),
                "summary": image_state.attributes.get("summary"),
                "recognized_people": image_state.attributes.get(
                    "recognized_people", []
                ),
            }
        )

    return results

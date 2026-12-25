"""Transport-independent service state: model loading, readiness, metadata, inference."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .codec import decode_request, encode_outputs, encode_response
from .config import SERVER_NAME, Settings
from .errors import NotFound, Unavailable, preview
from .features import FeatureStore
from .model import Model, ModelLoadError, load_model

log = logging.getLogger("oip_server")


class InferenceService:
    def __init__(self, settings: Settings, loader: Callable[[Path], Model] = load_model) -> None:
        self.settings = settings
        self._loader = loader
        self.model: Model | None = None
        self.feature_store = FeatureStore.from_settings(settings)

    # ---- loading -----------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self.model is not None

    def try_load(self) -> bool:
        """One load attempt; returns True once the model is loaded."""
        if self.model is None:
            self.model = self._loader(self.settings.model_path)
            log.info(
                "model %s (version %s) loaded from %s",
                self.settings.model_name,
                self.settings.model_version,
                self.settings.model_path,
            )
        return True

    async def load_until_ready(self) -> None:
        """Retry loading every ``load_interval`` seconds until it succeeds (readiness gate)."""
        last_error = None
        while self.model is None:
            try:
                await asyncio.to_thread(self.try_load)
            except ModelLoadError as exc:
                if str(exc) != last_error:
                    log.warning("model not loaded yet: %s; retrying", exc)
                    last_error = str(exc)
            except Exception:
                log.exception("unexpected error while loading the model; retrying")
                last_error = None
            if self.model is None:
                await asyncio.sleep(self.settings.load_interval)

    # ---- lookups -----------------------------------------------------------------------

    def check_model(self, name: str, version: str | None = None) -> None:
        if name != self.settings.model_name:
            raise NotFound(f"model {preview(name)} not found")
        if version is not None and version != self.settings.model_version:
            raise NotFound(f"version {preview(version)} of model '{name}' not found")

    def require_model(self) -> Model:
        if self.model is None:
            raise Unavailable(f"model '{self.settings.model_name}' is not loaded yet")
        return self.model

    # ---- protocol responses -------------------------------------------------------------

    def server_metadata(self) -> dict[str, Any]:
        return {"name": SERVER_NAME, "version": self.settings.service_version, "extensions": []}

    def model_ready(self, name: str, version: str | None = None) -> dict[str, Any]:
        self.check_model(name, version)
        self.require_model()
        return {"name": name, "ready": True}

    def model_metadata(self, name: str, version: str | None = None) -> dict[str, Any]:
        self.check_model(name, version)
        model = self.require_model()
        return {
            "name": self.settings.model_name,
            "versions": [self.settings.model_version],
            "platform": model.platform,
            "inputs": [spec.to_dict() for spec in model.signature.inputs],
            "outputs": [spec.to_dict() for spec in model.signature.outputs],
        }

    def model_index(self) -> list[dict[str, str]]:
        return [
            {
                "name": self.settings.model_name,
                "version": self.settings.model_version,
                "state": "READY" if self.ready else "UNAVAILABLE",
                "reason": "" if self.ready else "model is not loaded yet",
            }
        ]

    async def infer(self, payload: Any) -> dict[str, Any]:
        """Validate a parsed JSON request, run the model and build the JSON response."""
        model = self.require_model()
        request = decode_request(
            payload, model.signature, allow_entity=self.feature_store is not None
        )
        spec = model.signature.inputs[0]
        parameters = None
        if request.entity_id is None:
            image = request.inputs[spec.name]
        else:
            image = await self.feature_store.features(request.entity_id, spec)
            parameters = {"entity_id": request.entity_id}
        results = model.run(image)
        return encode_response(
            model_name=self.settings.model_name,
            model_version=self.settings.model_version,
            request_id=request.id,
            outputs=encode_outputs(results, request.outputs, model.signature),
            parameters=parameters,
        )

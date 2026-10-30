"""Local request reservations selected by profile, independently of RoB prompts."""

import json
import math
from collections.abc import Mapping
from typing import Any

from rob.model.client import ImageAttachment, Message
from rob.model.profiles import ImagePolicy


def image_token_bound(image: ImageAttachment, policy: ImagePolicy) -> int:
    """Reserve visual tokens; estimates are not guarantees of provider usage."""
    if not policy.supported:
        raise ValueError("O perfil selecionado não aceita imagens. Nenhum anexo foi omitido.")
    if policy.estimator == "fixed_v1":
        assert policy.tokens_per_image is not None
        return policy.tokens_per_image
    if policy.estimator == "gemini_2_5_v1":
        # https://ai.google.dev/gemini-api/docs/image-understanding#token_calculation
        # Preserve the pilot's tile estimate, doubled with a per-image margin.
        crop = max(1, min(768, math.floor(min(image.width, image.height) / 1.5)))
        tiles = (
            1
            if max(image.width, image.height) <= 384
            else math.ceil(image.width / crop) * math.ceil(image.height / crop)
        )
        return tiles * 258 * 2 + 1024
    raise ValueError("O orçamento de imagens ainda não foi definido para este perfil.")


def token_bound(
    items: list[Message],
    images: ImagePolicy,
    *,
    response_format: Mapping[str, Any] | None = None,
) -> int:
    """Reserve for text and images; base64 transport bytes are not text tokens."""
    # The API schema is transmitted separately, even if also described in the prompt.
    format_size = (
        len(json.dumps(response_format, ensure_ascii=False).encode("utf-8"))
        if response_format
        else 0
    )
    wire_size = format_size + sum(
        len(json.dumps(m.content, ensure_ascii=False).encode("utf-8")) + 1024 for m in items
    )
    wire_size += sum(4 * ((len(image.data) + 2) // 3) + 256 for m in items for image in m.images)
    if wire_size > 18 * 1024 * 1024:
        raise ValueError("A solicitação excede 18 MiB. Texto e imagens não foram cortados.")
    return (
        sum(len(m.content.encode("utf-8")) + 128 for m in items)
        + 1024
        + format_size
        + sum(image_token_bound(image, images) for m in items for image in m.images)
    )

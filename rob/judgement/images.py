"""Pin preserved MinerU images and attach their bytes without rewriting originals."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from rob.model.client import ImageAttachment

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


@dataclass(frozen=True)
class ArticleImage:
    id: str
    path: str
    source: str
    sha256: str
    mime_type: str
    width: int
    height: int
    size: int
    locations: list[dict[str, Any]]

    def attachment(self) -> ImageAttachment:
        """Verify pinned bytes again immediately before constructing a request."""
        path = Path(self.path)
        if not path.is_file() or path.stat().st_size != self.size:
            raise ValueError("Uma imagem da extração foi removida ou alterada.")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.sha256:
            raise ValueError("Uma imagem não corresponde à versão agendada.")
        return ImageAttachment(self.id, payload, self.mime_type, self.width, self.height)

    def descriptor(self) -> dict[str, Any]:
        return {
            "image_id": self.id,
            "source": self.source,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "origins": [
                {k: v for k, v in location.items() if k != "bbox"} for location in self.locations
            ],
        }


def load_images(
    root: Path, manifest: dict[str, Any], blocks: list[dict[str, Any]]
) -> list[ArticleImage]:
    """Include every referenced image and preserved image asset, including table crops."""
    sources: dict[str, list[dict[str, Any]]] = {}
    for block in blocks:
        source = block.get("image_source")
        if not source:
            continue
        relative = Path("files") / Path(block["native_file"]).parent / source
        name = relative.as_posix()
        captions = [
            c.get("content", "") if isinstance(c, dict) else c
            for c in (block.get("captions") or [])
        ]
        sources.setdefault(name, []).append(
            {
                "page": block["page"],
                "bbox": block.get("bbox"),
                "locator": block["locator"],
                "type": block["type"],
                "captions": captions,
            }
        )
    for name in sorted(manifest["files"]):
        path = Path(name)
        if "images" in path.parts and not any(part.startswith(".") for part in path.parts):
            sources.setdefault(name, [])
    total = 0
    images: list[ArticleImage] = []
    for name, locations in sources.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or name not in manifest["files"] or not path.is_file():
            raise ValueError("Uma imagem referenciada não está nos artefatos preservados.")
        mime = MIME_TYPES.get(path.suffix.lower())
        if mime is None:
            raise ValueError("Formato de imagem ainda não suportado; nenhum anexo foi omitido.")
        total += path.stat().st_size
        if total > MAX_IMAGE_BYTES:
            raise ValueError("As imagens excedem 10 MiB. Nenhuma imagem foi reduzida ou omitida.")
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != manifest["files"][name]["sha256"]:
            raise ValueError("Uma imagem não corresponde ao manifesto da extração.")
        signatures = {
            "image/png": payload.startswith(b"\x89PNG\r\n\x1a\n"),
            "image/jpeg": payload.startswith(b"\xff\xd8\xff"),
            "image/webp": payload.startswith(b"RIFF") and payload[8:12] == b"WEBP",
        }
        if not signatures[mime]:
            raise ValueError("O formato de uma imagem não corresponde à extensão preservada.")
        try:
            pixmap = pymupdf.Pixmap(payload)
            width, height = pixmap.width, pixmap.height
            del pixmap
        except Exception as exc:
            raise ValueError("Uma imagem preservada não pôde ser lida.") from exc
        if width <= 0 or height <= 0:
            raise ValueError("Dimensões de imagem inválidas.")
        images.append(
            ArticleImage(
                f"img{len(images):05d}",
                str(path),
                name,
                digest,
                mime,
                width,
                height,
                len(payload),
                locations,
            )
        )
    return images


def locate_image(images: list[ArticleImage], image_id: str, observation: str) -> dict[str, Any]:
    image = next((image for image in images if image.id == image_id), None)
    locations = image.locations if image else []
    return {
        "kind": "visual",
        "image_id": image_id,
        "observation": observation,
        "quote": None,
        "text_match": "not_applicable",
        "markdown_ranges": [],
        "locations": locations,
        "located": len(locations) == 1,
        "ambiguous": len(locations) > 1,
        "support": "not_assessed",
        "image_sha256": image.sha256 if image else None,
    }

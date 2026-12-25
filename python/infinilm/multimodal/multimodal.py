import base64
import binascii
import hashlib
from io import BytesIO
from typing import List, Union

from PIL import Image


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


_MEDIA_DIGEST_DOMAIN = b"InfiniLM-media-digest-v1\0"


def image_content_digest(image) -> bytes:
    """Content digest of a decoded image, independent of its URL/path."""
    if not isinstance(image, Image.Image):
        raise TypeError("image_content_digest expects a PIL.Image.Image")
    image = image.convert("RGB")
    hasher = hashlib.sha256()
    hasher.update(_MEDIA_DIGEST_DOMAIN)
    hasher.update(b"image\0")
    hasher.update(f"{image.width}x{image.height}".encode())
    hasher.update(image.tobytes())
    return hasher.digest()


def _video_content_digest(video):
    """Digest of an already-decoded video (frame sequence); None if not decodable."""
    if isinstance(video, str) or video is None:
        return None
    hasher = hashlib.sha256()
    hasher.update(_MEDIA_DIGEST_DOMAIN)
    hasher.update(b"video\0")
    try:
        frames = list(video)
    except TypeError:
        return None
    hasher.update(len(frames).to_bytes(4, "little"))
    for frame in frames:
        if isinstance(frame, Image.Image):
            hasher.update(image_content_digest(frame))
        else:
            hasher.update(repr(frame).encode())
    return hasher.digest()


def media_content_digests(mm_inputs) -> dict:
    """Map media identifier -> content digest for the decoded payloads.

    Only payloads that are already in memory are digested; a URL/path that was
    never loaded falls back to identifier-based keying upstream.
    """
    digests = {}
    images = zip(mm_inputs.get("images", ()), mm_inputs.get("image_urls", ()))
    for image, identifier in images:
        digests[identifier] = image_content_digest(image)
    videos = zip(mm_inputs.get("videos", ()), mm_inputs.get("video_urls", ()))
    for video, identifier in videos:
        digest = _video_content_digest(video)
        if digest is not None:
            digests[identifier] = digest
    return digests


def mm_bidirectional_media_kinds(hf_config) -> tuple:
    """Media kinds whose attention runs bidirectionally inside the span.

    ``gemma4_unified`` sets ``use_bidirectional_attention="vision"`` (under
    ``text_config``): image/video tokens attend to each other in both
    directions, so K/V of a token in the span depends on the whole span and the
    prefix cache has to treat the span as atomic. Models without the field keep
    the upstream causal assumption and return an empty tuple.
    """
    configs = [hf_config]
    for key in ("text_config", "vision_config"):
        nested = hf_config.get(key) if hasattr(hf_config, "get") else None
        if isinstance(nested, dict):
            configs.append(nested)
    for config in configs:
        mode = (
            config.get("use_bidirectional_attention")
            if hasattr(config, "get")
            else None
        )
        if mode in ("vision", "all"):
            return ("image", "video")
        if mode == "audio":
            return ("audio",)
    return ()


def attach_media_digests(
    mm_token_index_mappings, mm_inputs, bidirectional_kinds: tuple = ()
):
    """Attach media content digests to ``mm_token_index_mappings`` entries.

    The prefix cache keys multimodal blocks on the media payload, so two turns
    that reuse a URL/path hit the same blocks while two identical placeholders
    over different bytes never collide. Entries without a known digest keep the
    upstream identifier-based behaviour.

    ``bidirectional_kinds`` names the media kinds whose span attends
    bidirectionally; their entries are flagged so the cache keeps the span
    atomic (see ``prefix_cache.publishable_block_count`` / ``clamp_hit_blocks``).
    """
    if not mm_token_index_mappings:
        return mm_token_index_mappings
    if bidirectional_kinds:
        kinds = set(bidirectional_kinds)
        keys = {"image": "image_urls", "video": "video_urls", "audio": "audio_urls"}
        flagged = {
            identifier
            for kind in kinds
            for identifier in mm_inputs.get(keys[kind], ())
        }
        for mapping in mm_token_index_mappings:
            if mapping.get("identifier") in flagged:
                mapping["bidirectional"] = True
    digests = media_content_digests(mm_inputs)
    if not digests:
        return mm_token_index_mappings
    for mapping in mm_token_index_mappings:
        digest = digests.get(mapping.get("identifier"))
        if digest is not None:
            mapping["digest"] = digest
    return mm_token_index_mappings


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in ["image_url", "video_url", "audio_url"]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            else:  # TODO support audio
                raise NotImplementedError("Only image/video input is supported for now")

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }

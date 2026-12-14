"""Decode browser attachments into job-local files and keep roles explicit."""

import base64
import io
import json
import subprocess
import soundfile as sf
from PIL import Image, ImageOps
from omni_llm.specialists import MEDIA


def store_media(work, fields):
    saved = {}
    for role, value in fields.items():
        if role == "transcript":
            if len(value) > 4000:
                raise ValueError("The reference transcript exceeds 4,000 characters.")
            if value.strip():
                saved[role] = value.strip()
            continue
        kind = MEDIA[role]
        payload = value.partition(",")[2]
        if not payload or len(payload) > 45_000_000:
            raise ValueError("Choose a media file under 32 MB.")
        raw = base64.b64decode(payload, validate=True)
        if len(raw) > 32 * 1024**2:
            raise ValueError("Choose a media file under 32 MB.")
        if kind == "image":
            path = work / (role + ".png")
            with Image.open(io.BytesIO(raw)) as im:
                if im.width * im.height > 20_000_000:
                    raise ValueError("Image exceeds 20 megapixels.")
                im = ImageOps.exif_transpose(im).convert("RGBA")
                im.thumbnail((2048, 2048))
                im.save(path)
        elif kind == "audio":
            path = work / (role + ".wav")
            with sf.SoundFile(io.BytesIO(raw)) as f:
                if (
                    f.channels > 2
                    or f.samplerate > 96000
                    or not 0 < len(f) <= 60 * f.samplerate
                ):
                    raise ValueError("Use up to 60 seconds of mono or stereo audio.")
                sf.write(path, f.read(dtype="float32"), f.samplerate)
        else:
            path = work / (role + ".mp4")
            path.write_bytes(raw)
            meta = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-f",
                    "mov",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,duration",
                    "-of",
                    "json",
                    str(path),
                ],
                capture_output=True,
                timeout=12,
                check=True,
            )
            streams = json.loads(meta.stdout)["streams"]
            if (
                not streams
                or not 0 < float(streams[0].get("duration", 0)) <= 60
                or streams[0]["width"] * streams[0]["height"] > 9_000_000
            ):
                raise ValueError("Use an MP4 driving clip of up to 60 seconds.")
        saved[role] = str(path.relative_to(work.parent))
    return saved

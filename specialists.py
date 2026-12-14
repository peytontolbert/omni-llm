"""Local specialist contracts shared by the chat, planner and isolated workers."""


# Input names are role-specific so conditioned generators cannot accidentally swap them.
TOOLS = {
    "z-image": ("Z-Image Turbo", [], "Generate an image from a caption."),
    "features": ("DINOv3 · spatial features", ["image"], "Extract a spatial feature grid."),
    "metric": ("HyDEN · metric points", ["image"], "Estimate metric depth and 3D points."),
    "normal": ("HyDEN · surface normals", ["image"], "Estimate surface normals."),
    "relative": ("HyDEN · relative depth", ["image"], "Estimate relative depth."),
    "segment": (
        "SAM 3.1 · named instances",
        ["image"],
        "Separate every instance of the named object; prompt is only its short noun phrase.",
    ),
    "detect": (
        "PE Mask R-CNN · COCO instances",
        ["image"],
        "Detect and mask objects from the COCO categories.",
    ),
    "parts": ("Sapiens2 0.4B · human parts", ["image"], "Label human body parts."),
    "matte": ("Sapiens2 1B · person matte", ["image"], "Soft person or hair alpha."),
    "biref": (
        "BiRefNet · foreground",
        ["image"],
        "Alternative foreground alpha and cutout.",
    ),
    "hunyuan": (
        "Hunyuan3D-2mv · mesh from views",
        ["image"],
        "Build one mesh from a front view and any supplied side or back views.",
    ),
    "animate": (
        "Wan2.2 Animate · driven motion",
        ["image", "pose", "face"],
        "Animate a character using aligned driving pose and face clips.",
    ),
    "s2v": (
        "Wan2.2 S2V · audio-driven video",
        ["image", "audio"],
        "Animate a reference image to supplied audio.",
    ),
    "flf": (
        "Wan2.2 · first and last frame",
        ["image", "end"],
        "Generate motion connecting supplied first and last images.",
    ),
    "sound": (
        "AudioGen Medium · sound effects",
        [],
        "Generate environmental sounds or sound effects.",
    ),
    "music": ("MusicGen Small · music", [], "Compose music from a description."),
    "separate": (
        "SAM Audio · isolate sound",
        ["audio"],
        "Separate the sound named in the prompt from a recording.",
    ),
    "speech": (
        "F5-TTS · reference voice",
        ["audio", "transcript"],
        "Speak the requested words using a supplied voice reference; prompt is the exact words to speak.",
    ),
}
OPTIONAL = {"hunyuan": ["left", "back", "right"]}
FIELDS = {
    "end": "Last frame",
    "left": "Left view",
    "back": "Back view",
    "right": "Right view",
    "pose": "Driving pose clip",
    "face": "Aligned face clip",
    "audio": "Audio recording",
    "transcript": "Transcript of reference recording",
}
MEDIA = {
    "pose": "video",
    "face": "video",
    "audio": "audio",
    "end": "image",
    "left": "image",
    "right": "image",
    "back": "image",
}

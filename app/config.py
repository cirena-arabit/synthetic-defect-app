"""Project paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

WORKBOOK = ROOT / "VADD_Material_Damage_Condensed_50_Scenarios_Starting_Point.xlsx"

# Folders of original photos (never modified by the app)
SOURCE_FOLDERS = {
    "Good Samples": "base",          # default "type" pre-filled in the catalog
    "Bad Samples": "defect",
    "More Defect Images": "defect",
    "Uploads/Clean": "base",         # photos added through the web app
    "Uploads/Defect": "defect",
}

CATALOG = ROOT / "photo_catalog.xlsx"

ASSETS = ROOT / "assets"
BASE_DIR = ASSETS / "base"
DEFECT_DIR = ASSETS / "defects"
DEFECTS_CSV = DEFECT_DIR / "defects.csv"
BASE_CSV = BASE_DIR / "base.csv"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------------------
# Automated generation pipeline (generate.py)
# ---------------------------------------------------------------------------
# Cache of what the vision model found in each photo, keyed by file content hash,
# so a photo is only analyzed once.
ANALYSIS_CACHE = ASSETS / "analysis.json"
RUNS_DIR = ROOT / "output" / "runs"

# Models. Change here if your account uses different ones.
VISION_MODEL = "gpt-5.5"                 # finds panels + defects in photos
IMAGE_MODEL = "gpt-image-2.6-sunburst"   # re-renders the defect (method "ai")

# Photos are analyzed at this long side (the boxes returned are scaled back up).
ANALYZE_MAX_SIDE = 1536

# Defect size on the target panel, as a fraction of the panel's short side,
# chosen from the scenario's "Size / Amount" text. First keyword that matches wins.
SIZE_RULES = [
    (("broad", "large", "long", "greater than 3/8", "network"), (0.30, 0.45)),
    (("medium", "greater than", "more than", "deep"), (0.16, 0.28)),
    (("fine", "light", "hairline", "up to", "1/64", "1/32", "small", "tiny", "spot"),
     (0.07, 0.15)),
]
DEFAULT_SIZE = (0.12, 0.22)
# A real defect shrunk much below its photographed size loses the fine detail that makes
# it visible (a scratch at 1/4 size vanishes into the grain). Never shrink it below this.
MIN_DOWNSCALE = 0.5

# Quality check on every generated image. A defect must stand out from the panel's own
# texture (grain, weave, speckle) by at least MIN_VISIBILITY (its colour/brightness change
# divided by the texture's variation; below ~2 a scratch is lost in the grain, 3+ = clearly visible), and
# be at least MIN_DEFECT_SIZE of the photo's long side. If not, the app tries another spot
# and then a somewhat bigger defect, up to RETRIES times, before giving up on that image.
MIN_VISIBILITY = 2.5
MIN_DEFECT_SIZE = 0.015
RETRIES = 4
RETRY_GROW = [1.0, 1.0, 1.3, 1.6]    # size multiplier for attempt 1, 2, 3, 4

# ---------------------------------------------------------------------------
# Which engine does what. "local" = free, runs on this computer (GPU if available).
# "openai" = paid API: only used when switched on here or with --analyzer/--method.
# ---------------------------------------------------------------------------
ANALYZER = "local"                                   # "local" or "openai"
LOCAL_DETECTOR = "florence-community/Florence-2-large"
LOCAL_CLASSIFIER = "google/siglip2-base-patch16-224"
LOCAL_INPAINTER = "stable-diffusion-v1-5/stable-diffusion-inpainting"
LOCAL_DEVICE = "auto"        # "auto" (GPU if present), "cuda" or "cpu"
LOCAL_DTYPE = "float32"      # this laptop's T500 ran float16 ~3x slower than float32
INPAINT_DTYPE = "float32"   # this T500 gives black/NaN images and 7x slower math in float16
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"   # few-step add-on for the inpainter

# Outline model: use the decoder trained on your own outlines (train_sam.py) when it exists.
# Set False to go back to the original model. Restart the app after changing.
SAM_FINETUNED = True

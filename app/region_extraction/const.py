"""
Module-specific constants for the regions app
"""
from ..shared.utils.fileutils import create_dirs_if_not, download_model_if_not
from ..config.base import BASE_DIR, API_DATA_FOLDER, IS_CUDA

DEMO_NAME = "region_extraction"

# Path to regions/ folder
DEMO_DIR = BASE_DIR / "app" / DEMO_NAME
LIB_PATH = DEMO_DIR / "lib"

EXT_QUEUE = "queue0"  # see docker-confs/supervisord.conf

EXT_DATA_FOLDER = API_DATA_FOLDER / DEMO_NAME
# EXT_XACCEL_PREFIX = Path(ENV("EXT_XACCEL_PREFIX", default="/media/regions"))
# SHARED_XACCEL_PREFIX is used for exposing annotations

MODEL_PATH = EXT_DATA_FOLDER / "models"

create_dirs_if_not([MODEL_PATH])

# TODO retrieve available model instead
download_model_if_not(
    {
        "repo_id": "seglinglin/Historical-Illustration-Extraction",
        "filename": "illustration_extraction.pt",
    },
    MODEL_PATH / "illustration_extraction.pt",
)
download_model_if_not(
    {
        "repo_id": "seglinglin/Historical-Illustration-Extraction",
        "filename": "diagram_extraction.pt",
    },
    MODEL_PATH / "diagram_extraction.pt",
)
download_model_if_not(
    {
        "repo_id": "seglinglin/Historical-Illustration-Extraction",
        "filename": "fasterrcnn_watermark_extraction.pth",
    },
    MODEL_PATH / "fasterrcnn_watermark_extraction.pth",
)
download_model_if_not(
    {
        "repo_id": "Anarchiviste/GenHisDoc_model",
        "filename": "genhisdoc.pt",
    },
    MODEL_PATH / "genhisdoc.pt",
)

# [GENHISDOC] Ajout du modèle dans la constante MODEL_PATH


if IS_CUDA:
    download_model_if_not(
        {
            "repo_id": "seglinglin/Historical-Illustration-Extraction",
            "filename": "line_extraction.pth",
        },
        MODEL_PATH / "line_extraction.pth",
    )
    download_model_if_not(
        {
            "repo_id": "seglinglin/Historical-Illustration-Extraction",
            "filename": "character_line_extraction.pth",
        },
        MODEL_PATH / "character_line_extraction.pth",
    )
    download_model_if_not(
        {
            "repo_id": "seglinglin/Line-Extraction",
            "filename": "labels_icdar.pkl",
        },
        MODEL_PATH / "labels_icdar.pkl",
    )

DEFAULT_MODEL = "illustration_extraction.pt"

DEFAULT_MODEL_INFOS = {
    "illustration_extraction": {
        "name": "Illustration extraction",
        "model": "illustration_extraction",
        "desc": "YOLO model fine-tuned on historical illustrations.",
    },
    "diagram_extraction": {
        "name": "Diagram extraction",
        "model": "diagram_extraction",
        "desc": "YOLO model fine-tuned on historical diagrams.",
    },
    "fasterrcnn_watermark_extraction": {
        "name": "Watermark extraction",
        "model": "fasterrcnn_watermark_extraction",
        "desc": "Faster-RCNN model trained to detect watermark in historical documents.",
    },
    "genhisdoc": {
        "name": "Illustration extraction GenHisDoc",
        "model": "genhisdoc",
        "desc": "YOLO model fine-tuned on the GenHisDoc dataset",
    },
}

# [GENHISDOC] Ajout du modèle dans la constante DEFAULT_MODEL_INFOS

if IS_CUDA:
    DEFAULT_MODEL_INFOS["line_extraction"] = {
        "name": "Line extraction",
        "model": "line_extraction",
        "desc": "DINO-DETR model trained to extract line from historical documents.",
    }
    DEFAULT_MODEL_INFOS["character_line_extraction"] = {
        "name": "Character extraction",
        "model": "character_line_extraction",
        "desc": "DINO-DETR model trained to extract characters from historical documents. ⚠️ Will work only if used with cropped lines as input. Lines can be extracted using the Line extraction model.",
    }

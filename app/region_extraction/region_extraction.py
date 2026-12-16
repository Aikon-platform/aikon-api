import gc
import json
import os
import torch
from pathlib import Path
from typing import Optional, Dict

from ..config import IS_CUDA
from .const import DEFAULT_MODEL, MODEL_PATH, DEFAULT_MODEL_INFOS
from .lib.extract import (
    YOLOExtractor,
    FasterRCNNExtractor,
    LineExtractor,
    DtlrExtractor,
    YOLO26Extractor,  # [GENHISDOC] Ajout classe YOLO26Extractor
)

# if IS_CUDA:
#     from .lib.extract import (
#         LineExtractor,
#         DtlrExtractor,
#     )

from ..shared.tasks import (
    LoggedTask,
)  # [GENHISDOC] C'est la surclasse de extractregions
from ..shared.dataset import Document, Dataset, Image as DImage
from ..shared.utils.fileutils import (
    get_model,
    list_known_models,
)  # [GENHISDOC] c'est par ici que le modèle rentre

# EXTRACTOR_POSTPROCESS_KWARGS = {
#     "watermarks": {
#         "squarify": True,
#         "margin": 0.05,  # same margin for all sides
#     },
#     "character_line_extraction": {
#         "squarify": False,
#         "margin": [0.1, 0.3],  # [<horizontal margins>, <vertical margins>]
#     },
# }

# add the extractor model class to DEFAULT_MODEL_INFOS.
def extend_with_model_class(model_key: str, model_infos: Dict) -> Dict:
    return {
        "model_class": (
            DtlrExtractor
            if ("character" in model_key and IS_CUDA)
            else LineExtractor
            if ("line" in model_key and IS_CUDA)
            else FasterRCNNExtractor
            if "rcnn" in model_key
            else YOLO26Extractor
            if "genhisdoc"
            in model_key  # [GENHISDOC] Ajout de la classe YOLO26Extractor avec comme key 'genhisdoc comme c'est ce qui nommé dans const
            else YOLOExtractor
        ),
        **model_infos,
    }


# [GENHISDOC] Ici il faut ajouter dans model_class le YOLO26Extractor
# [GENHISDOC] Mais il faut trouver la manière dont ce truc intéragit avec le reste

MODEL_MAPPER = {
    k: extend_with_model_class(k, v)  # [GENHISDOC] Ici c'est utilisé
    for k, v in list_known_models(MODEL_PATH, DEFAULT_MODEL_INFOS).items()
}


class ExtractRegions(
    LoggedTask
):  # [GENHISDOC] Tout ça termine dans cette classe qui va être utilisé après dans task.py
    """
    Task to extract regions from a dataset

    Args:
        dataset (Dataset): The dataset to process
        model (str, optional): The model filename stem to use for extraction (default: DEFAULT_MODEL)
    """

    def __init__(
        self,
        dataset: Dataset,
        model: Optional[str] = None,
        postprocess: Optional[dict] = {},
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dataset = dataset
        self._model = model
        self._extraction_model: Optional[str] = None

        self.result_dir = Path()
        self.results_url = []
        self.annotations = {}
        self.extractor = None

        if type(postprocess) is not dict:
            postprocess = {}

        self.extractor_kwargs = {
            "squarify": postprocess.get("squarify", False),
            "margin": [postprocess.get("h_margin", 0), postprocess.get("v_margin", 0)],
        }

    def initialize(self):
        """
        Initialize the extractor, based on the model's name
        """
        if (
            self.model not in MODEL_MAPPER
        ):  # [GENHISDOC] Faire en sorte que ça trouve le modèle
            raise ValueError(f"Model {self.model} is not supported for extraction.")

        if self.weights is None or not Path(self.weights).exists():
            raise FileNotFoundError(
                f"Weights for {self.model} not found (download likely failed)"
            )

        self.extractor = MODEL_MAPPER[self.model]["model_class"](  # [GENHISDOC]
            self.weights, **self.extractor_kwargs
        )

    def terminate(self):
        """
        Clear memory
        """
        # self.annotations = {}
        del self.extractor
        self.extractor = None
        torch.cuda.empty_cache()
        gc.collect()

    @property
    def model(
        self,
    ) -> str:  # [GENHISDOC] je ne sais pas ce que c'est mais ça semble important
        return DEFAULT_MODEL if self._model is None else self._model

    @property
    def weights(self) -> Path:
        return get_model(self.model, MODEL_PATH)  # [GENHISDOC]

    @property
    def extraction_model(self) -> str:  # [GENHISDOC]
        if self._extraction_model is None:
            self._extraction_model = self.model.split(".")[0]
        return self._extraction_model

    def check_doc(self) -> bool:
        # TODO improve check regarding dataset content
        if not self.dataset.documents:
            return False
        return True

    def process_img(self, img: DImage, extraction_ref: str, doc_uid: str) -> bool:
        """
        Process a single image, appends the annotations to self.annotations[extraction_ref]
        """
        self.print_and_log(f"====> Processing {img.path.name} 🔍")
        anno = self.extractor.extract_one(img)  # [GENHISDOC]
        anno["doc_uid"] = doc_uid
        self.annotations[extraction_ref].append(anno)
        return True

    def process_doc_imgs(self, doc: Document, extraction_ref: str) -> bool:
        """
        Process all images in a document, store the annotations in self.annotations[extraction_ref] (clears it first)
        """
        self.annotations[extraction_ref] = []
        for img in self.jlogger.iterate(doc.list_images(), "Analyzing images"):
            self.process_img(img, extraction_ref, doc.uid)
        return True

    def store(self, doc, extraction_ref):
        with open(self.result_dir / f"{extraction_ref}.json", "w") as f:
            json.dump(self.annotations[f"{doc.uid}@@{extraction_ref}"], f, indent=2)

        doc_results = {
            "doc_id": doc.uid,
            "result_url": doc.get_annotations_url(extraction_ref),
        }

        self.results_url.append(doc_results)
        self.notifier(
            "PROGRESS",
            output={
                "dataset_url": self.dataset.get_absolute_url(),
                "results_url": [doc_results],
            },
        )

    def process_doc(self, doc: Document) -> bool:
        """
        Process a whole document, download it, process all images, save annotations
        """
        self.log(f"Downloading {doc.uid}...")

        doc.download()
        if not doc.has_images():
            self.log_error(f"No images were extracted from {doc.uid}")
            return False

        self.result_dir = doc.annotations_path
        os.makedirs(self.result_dir, exist_ok=True)

        # This way, same dataset can be extracted twice with same extraction model
        # is it what we want?
        extraction_ref = f"{self.extraction_model}+{self.experiment_id}"
        annotation_file = self.result_dir / f"{extraction_ref}.json"
        with open(annotation_file, "w"):
            pass

        extraction_id = f"{doc.uid}@@{extraction_ref}"

        self.print_and_log(f"DETECTING VISUAL ELEMENTS FOR {doc.uid} 🕵️")
        if self.process_doc_imgs(doc, extraction_id):
            self.store(doc, extraction_ref)
        return True

    def run_task(
        self,
    ) -> bool:  # [GENHISDOC] c'est cette méthode qui s'execute dans task.py
        """
        Run the extraction task
        """
        if not self.check_doc():
            self.print_and_log_warning("[task.extract_regions] No dataset to annotate")
            self.task_update(
                "ERROR",
                message=f"[API ERROR] Failed to download dataset for {self.dataset}",
                exception=Exception("No images where to extract regions"),
            )
            return False

        self.task_update("STARTED")
        self.log(f"Extraction task triggered with {self.model}!")

        try:
            self.initialize()

            for doc in self.jlogger.iterate(
                self.dataset.documents, "Processing documents"
            ):
                self.log(f"Processing document {doc.uid}...")
                self.process_doc(doc)

            self.log(f"Task completed with status: SUCCESS!")
            return True
        except Exception as e:
            self.task_update(
                "ERROR",
                message=[f"Error while extracting regions: {e}"] + self.error_list,
                exception=e,
            )
            return False
        finally:
            self.terminate()
            return True

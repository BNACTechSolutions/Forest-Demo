# =============================================================================
# ai_server.py  —  Camera Trap Identification API  v3.0
# =============================================================================
#
# Pipeline
# ────────
#  1. MegaDetector v5a  →  person / animal boxes (YOLOv5), run on the
#                          night-enhanced image
#  2. SpeciesNet        →  Google's camera-trap species classifier, run on each
#                          animal box of the original image
#  3. Simple labels     →  breeds and varieties are merged into one label
#                          (any dog → dog, any deer → deer) but different species
#                          never are (a leopard is never "cat", a wolf never "dog").
#                          Weak predictions are reported as "unknown animal".
#
# Notes
# ─────
#  • Every person box from the detector is kept: missing a person is worse than a
#    false alert. An animal box SpeciesNet calls human becomes a person unless the
#    photo already has one.
#  • Client severity is applied later, by the BFF, so no species is hidden here.
#  • Night / dusk photos (by measured brightness) get a lower species threshold.
#  • Inference failures return HTTP 5xx, never an empty result, so the caller can
#    retry and flag the image for manual review.
#  • Runs on CPU; uses the GPU automatically when CUDA is available.
#
# =============================================================================

import io
import logging
import os
import threading
import time
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception:
    OPENCV_AVAILABLE = False


# =============================================================================
# App & Logging
# =============================================================================

app = FastAPI(
    title="CameraTrap Real-Time Identification API",
    version="3.0.0",
    description="MegaDetector + SpeciesNet species identification for camera trap systems.",
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ai_server")

cors_origins = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Configuration  —  all tuneable via environment variables
# =============================================================================

MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "15"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
Image.MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "120000000"))

# CPU threads used by PyTorch. Set this to the container's CPU limit: PyTorch
# otherwise sizes itself to the host's cores and the threads fight each other.
if os.getenv("TORCH_NUM_THREADS"):
    torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))

DEVICE = os.getenv("INFERENCE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# oneDNN (mkldnn) is extremely slow or fails on CPUs without AVX, e.g. a generic "QEMU Virtual CPU".
# DISABLE_MKLDNN: "auto" (default: off only on such CPUs), "1" always off, "0" always on.
_mkldnn_setting = os.getenv("DISABLE_MKLDNN", "auto").strip().lower()
_cpu_capability = torch.backends.cpu.get_cpu_capability()
if DEVICE == "cpu" and (_mkldnn_setting in ("1", "true") or (_mkldnn_setting == "auto" and _cpu_capability == "DEFAULT")):
    torch.backends.mkldnn.enabled = False
logger.info("CPU capability %s, oneDNN %s", _cpu_capability, "on" if torch.backends.mkldnn.enabled else "off")

# ── Detector ──────────────────────────────────────────────────────────────────
DETECTOR_MODEL_PATH = (
    os.getenv("DETECTOR_MODEL_PATH")
    or os.getenv("YOLO_MODEL_PATH", "models/md_v5a.0.0.pt")
)
DETECTOR_INPUT_SIZE = int(os.getenv("DETECTOR_INPUT_SIZE", "640"))
DETECTOR_CONFIDENCE_DEFAULT = float(os.getenv("DETECTOR_CONFIDENCE_DEFAULT", "0.40"))

# ── Species classifier (SpeciesNet) ───────────────────────────────────────────
# A Kaggle id (downloaded once into KAGGLEHUB_CACHE) or a local model folder.
SPECIESNET_MODEL = os.getenv("SPECIESNET_MODEL", "kaggle:google/speciesnet/pyTorch/v4.0.3a/1")

# Minimum probability for the top label. Below it the animal is "unknown animal".
# On a 322-photo camera-trap test, 0.5 gave 275 right, 25 wrong, 22 unknown.
SPECIES_CONFIDENCE_THRESHOLD = float(os.getenv("SPECIES_CONFIDENCE_THRESHOLD", "0.50"))

# An animal box is turned into a person when SpeciesNet's "human" probability
# reaches this and no person was already detected in the photo.
HUMAN_RELABEL_THRESHOLD = float(os.getenv("HUMAN_RELABEL_THRESHOLD", "0.60"))

# Boxes classified per photo, largest-confidence first. Bounds CPU time on busy
# scenes; the rest are reported as "unknown animal".
MAX_CLASSIFIED_BOXES = int(os.getenv("MAX_CLASSIFIED_BOXES", "5"))

# ── Lighting-adaptive species threshold ───────────────────────────────────────
# Mean luminance (0–255) below NIGHT is night, below DAY is dusk / dawn.
NIGHT_LUMINANCE_THRESHOLD = float(os.getenv("NIGHT_LUMINANCE_THRESHOLD", "60"))
DAY_LUMINANCE_THRESHOLD = float(os.getenv("DAY_LUMINANCE_THRESHOLD", "110"))
NIGHT_CONFIDENCE_SCALE = float(os.getenv("NIGHT_CONFIDENCE_SCALE", "0.78"))
DUSK_CONFIDENCE_SCALE = float(os.getenv("DUSK_CONFIDENCE_SCALE", "0.90"))

# CLAHE enhancement before detection (classification always uses the original).
ENABLE_NIGHT_ENHANCEMENT_DEFAULT = (
    os.getenv("ENABLE_NIGHT_ENHANCEMENT_DEFAULT", "true").lower() == "true"
)


# =============================================================================
# Simple Labels
# =============================================================================

UNKNOWN_ANIMAL = "unknown animal"
PERSON = "person"

# SpeciesNet common name → label shown to users (breeds / domestic forms).
_COMMON_NAME_LABELS: Dict[str, str] = {
    "human": PERSON,
    "domestic dog": "dog",
    "dingo": "dog",
    "domestic cat": "cat",
    "domestic cattle": "cow",
    "domestic water buffalo": "buffalo",
    "domestic goat": "goat",
    "domestic sheep": "sheep",
    "domestic pig": "pig",
    "domestic horse": "horse",
    "domestic donkey": "donkey",
    "domestic mule": "mule",
}

# Whole families reported under one everyday name, at any taxonomic level.
_FAMILY_LABELS: Dict[str, str] = {
    "cervidae": "deer",
    "ursidae": "bear",
    "elephantidae": "elephant",
    # Monkeys (not apes, which keep their own names)
    "cercopithecidae": "monkey",
    "cebidae": "monkey",
    "atelidae": "monkey",
    "pitheciidae": "monkey",
    "aotidae": "monkey",
    "callitrichidae": "monkey",
}
_FAMILY_EXCEPTIONS = {"giant panda"}   # in ursidae, but not a "bear" to users


@lru_cache(maxsize=None)
def simple_label(speciesnet_label: str) -> Optional[str]:
    """
    Map one SpeciesNet label to the label we report, or None when it does not name
    a specific animal (blank, vehicle, or only a genus / order / class).

    SpeciesNet labels look like:
      "<uuid>;mammalia;carnivora;felidae;panthera;tigris;tiger"
    """
    parts = speciesnet_label.split(";")
    if len(parts) != 7:
        return None
    _, _cls, _order, family, _genus, species, common = (p.strip().lower() for p in parts)

    if common in _COMMON_NAME_LABELS:
        return _COMMON_NAME_LABELS[common]
    if family in _FAMILY_LABELS and common not in _FAMILY_EXCEPTIONS:
        return _FAMILY_LABELS[family]
    if not species:
        return None
    return common


# =============================================================================
# Model State  (module-level singletons, lazily initialised)
# =============================================================================

_detector_model = None
_detector_lock = threading.Lock()

_classifier = None
_classifier_lock = threading.Lock()

# One inference at a time: the detector threshold is shared state, and parallel runs
# on CPU only slow each other down and multiply memory use.
_inference_lock = threading.Lock()


# =============================================================================
# Pydantic Models
# =============================================================================

class Detection(BaseModel):
    bbox: List[float]
    label: str                              # "person" | "animal"
    detector_confidence: float
    species: Optional[str] = None           # simple label | "unknown animal"
    species_confidence: Optional[float] = None
    top_species: Optional[List[dict]] = None    # best labels, even when below threshold


class IdentifyResponse(BaseModel):
    detections: List[Detection]
    warnings: Optional[List[str]] = None
    image_condition: Optional[str] = None               # "day" | "dusk" | "night"
    image_luminance: Optional[float] = None             # mean pixel luminance 0–255
    effective_confidence_threshold: Optional[float] = None  # after adaptive scaling


class HealthResponse(BaseModel):
    status: str
    detector_loaded: bool
    classifier_loaded: bool
    device: str


# =============================================================================
# Model Loading
# =============================================================================

def get_detector_model():
    global _detector_model
    if _detector_model is not None:
        return _detector_model
    with _detector_lock:
        if _detector_model is None:
            logger.info("Loading MegaDetector from: %s on %s", DETECTOR_MODEL_PATH, DEVICE)
            t0 = time.time()
            model = torch.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=DETECTOR_MODEL_PATH,
                force_reload=False,
                verbose=False,
            )
            model.to(DEVICE)
            model.eval()
            _detector_model = model
            logger.info("MegaDetector ready in %.2fs", time.time() - t0)
    return _detector_model


def get_classifier():
    global _classifier
    if _classifier is not None:
        return _classifier
    with _classifier_lock:
        if _classifier is None:
            from speciesnet.classifier import SpeciesNetClassifier

            logger.info("Loading SpeciesNet classifier %s on %s", SPECIESNET_MODEL, DEVICE)
            t0 = time.time()
            _classifier = SpeciesNetClassifier(SPECIESNET_MODEL, device=DEVICE)
            logger.info("SpeciesNet ready in %.2fs", time.time() - t0)
    return _classifier


# =============================================================================
# Image Utilities
# =============================================================================

def _enhance_low_light(img: Image.Image) -> Image.Image:
    """CLAHE-based night enhancement via OpenCV (no-op if OpenCV unavailable)."""
    if not OPENCV_AVAILABLE:
        return img
    rgb = np.array(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    l_ch = cv2.convertScaleAbs(l_ch, alpha=1.08, beta=8)
    enhanced = cv2.merge((l_ch, a_ch, b_ch))
    enhanced = cv2.cvtColor(cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
    return Image.fromarray(enhanced)


def _estimate_image_condition(img: Image.Image) -> Tuple[str, float, float]:
    """
    Classify lighting from mean luminance, measured before enhancement.
    Returns (condition, luminance, multiplier for the species threshold).
    """
    lum = float(np.array(img.convert("L"), dtype=np.float32).mean())
    if lum < NIGHT_LUMINANCE_THRESHOLD:
        return "night", round(lum, 2), NIGHT_CONFIDENCE_SCALE
    if lum < DAY_LUMINANCE_THRESHOLD:
        return "dusk", round(lum, 2), DUSK_CONFIDENCE_SCALE
    return "day", round(lum, 2), 1.0


# =============================================================================
# Inference
# =============================================================================

def detect_objects(
    img: Image.Image, confidence_threshold: float
) -> Tuple[List[Tuple[List[float], float]], List[Tuple[List[float], float]]]:
    """
    Run MegaDetector and return (persons, animals), each a list of
    (xyxy_box, confidence). Vehicle detections are discarded.
    """
    model = get_detector_model()
    model.conf = confidence_threshold
    results = model(img, size=DETECTOR_INPUT_SIZE)

    persons: List[Tuple[List[float], float]] = []
    animals: List[Tuple[List[float], float]] = []
    for x1, y1, x2, y2, conf, cls in results.xyxy[0].tolist():
        name = str(model.names[int(cls)]).strip().lower()
        box = [float(x1), float(y1), float(x2), float(y2)]
        if name == "person":
            persons.append((box, float(conf)))
        elif name == "animal":
            animals.append((box, float(conf)))
    return persons, animals


def classify_boxes(img: Image.Image, boxes: List[List[float]]) -> List[List[Tuple[str, float]]]:
    """
    Classify each xyxy box with SpeciesNet. For every box, return
    (label, probability) pairs, highest first, where probabilities of SpeciesNet
    classes sharing a simple label are added together. Classes that do not name a
    specific animal are left out, so the probabilities need not sum to 1.
    """
    if not boxes:
        return []
    from speciesnet.utils import BBox

    classifier = get_classifier()
    w, h = img.size
    norm = []
    for x1, y1, x2, y2 in boxes:
        x0 = min(max(x1 / w, 0.0), 1.0)
        y0 = min(max(y1 / h, 0.0), 1.0)
        bw = max(min(x2 / w, 1.0) - x0, 1.0 / w)
        bh = max(min(y2 / h, 1.0) - y0, 1.0 / h)
        norm.append(BBox(x0, y0, bw, bh))

    crops = classifier.preprocess(img, bboxes=norm)
    result = classifier.predict("upload", crops, num_classes=None)
    per_box = result.get("classifications_list")
    if per_box is None or len(per_box) != len(boxes):
        raise RuntimeError(f"SpeciesNet returned no classifications: {result.get('failures')}")

    out: List[List[Tuple[str, float]]] = []
    for cls in per_box:
        totals: Dict[str, float] = {}
        for raw, score in zip(cls["classes"], cls["scores"]):
            label = simple_label(raw)
            if label:
                totals[label] = totals.get(label, 0.0) + float(score)
        out.append(sorted(totals.items(), key=lambda kv: kv[1], reverse=True))
    return out


# =============================================================================
# FastAPI Lifecycle & Endpoints
# =============================================================================

@app.on_event("startup")
def _preload_models() -> None:
    """Load both models at startup, not on the first request."""
    for name, loader in (("MegaDetector", get_detector_model), ("SpeciesNet", get_classifier)):
        try:
            loader()
        except Exception as exc:
            logger.error("%s preload failed: %s", name, exc)


@app.get("/health", response_model=HealthResponse)
def health_check(response: Response) -> HealthResponse:
    ready = _detector_model is not None and _classifier is not None
    if not ready:
        response.status_code = 503
    return HealthResponse(
        status="ok" if ready else "unavailable",
        detector_loaded=_detector_model is not None,
        classifier_loaded=_classifier is not None,
        device=DEVICE,
    )


@app.post("/identify", response_model=IdentifyResponse)
def identify(   # sync on purpose: FastAPI runs it in a worker thread, so /health stays responsive
    file: UploadFile = File(...),
    detector_threshold: float = Form(DETECTOR_CONFIDENCE_DEFAULT),
    species_confidence_threshold: float = Form(SPECIES_CONFIDENCE_THRESHOLD),
    topk_species: int = Form(3),
    enhance_night: bool = Form(ENABLE_NIGHT_ENHANCEMENT_DEFAULT),
) -> IdentifyResponse:
    request_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    # ── Input validation ──────────────────────────────────────────────────────
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")
    if file.content_type not in {"image/jpeg", "image/jpg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Unsupported file type. Use jpg/png/webp.")

    detector_threshold = float(np.clip(detector_threshold, 0.05, 1.0))
    species_confidence_threshold = float(np.clip(species_confidence_threshold, 0.05, 1.0))
    topk_species = int(np.clip(topk_species, 1, 5))

    img_bytes = file.file.read()
    if len(img_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large. Max {MAX_UPLOAD_MB} MB.")

    warnings: List[str] = []

    t0 = time.perf_counter()
    _inference_lock.acquire()
    stage_timings["queue_wait"] = time.perf_counter() - t0
    try:
        with Image.open(io.BytesIO(img_bytes)) as raw_img:
            original_img = raw_img.convert("RGB")

        # Lighting is measured on the original, not the enhanced, image.
        image_condition, image_luminance, conf_scale = _estimate_image_condition(original_img)
        effective_conf_threshold = round(species_confidence_threshold * conf_scale, 4)
        if image_condition != "day":
            warnings.append(
                f"Image condition detected as '{image_condition}' "
                f"(luminance={image_luminance:.1f}/255). Species confidence threshold "
                f"relaxed: {species_confidence_threshold:.3f} → {effective_conf_threshold:.3f}."
            )

        # ── Detection (on the enhanced image) ─────────────────────────────────
        t0 = time.perf_counter()
        detect_img = _enhance_low_light(original_img) if enhance_night else original_img
        person_dets, animal_dets = detect_objects(detect_img, detector_threshold)
        stage_timings["detector"] = time.perf_counter() - t0

        # ── Species (on the original image) ───────────────────────────────────
        t0 = time.perf_counter()
        order = sorted(range(len(animal_dets)), key=lambda i: animal_dets[i][1], reverse=True)
        to_classify = order[:MAX_CLASSIFIED_BOXES]
        scores_by_box: Dict[int, List[Tuple[str, float]]] = dict(
            zip(to_classify, classify_boxes(original_img, [animal_dets[i][0] for i in to_classify]))
        )
        stage_timings["classifier"] = time.perf_counter() - t0
        if len(animal_dets) > len(to_classify):
            warnings.append(
                f"{len(animal_dets) - len(to_classify)} animal box(es) beyond the first "
                f"{MAX_CLASSIFIED_BOXES} were not classified."
            )

        # ── Build output ──────────────────────────────────────────────────────
        detections_out: List[Detection] = [
            Detection(bbox=box, label=PERSON, detector_confidence=conf)
            for box, conf in person_dets
        ]
        person_present = bool(person_dets)
        kept_as_animal = 0

        for i, (box, conf) in enumerate(animal_dets):
            scores = scores_by_box.get(i, [])
            ranked = [(name, p) for name, p in scores if name != PERSON]
            human_prob = next((p for name, p in scores if name == PERSON), 0.0)

            if human_prob >= HUMAN_RELABEL_THRESHOLD:
                if not person_present:
                    detections_out.append(Detection(bbox=box, label=PERSON, detector_confidence=conf))
                    person_present = True
                    continue
                kept_as_animal += 1   # mixed scene: keep the box as an animal too

            top = [{"species": name, "confidence": round(p, 4)} for name, p in ranked[:topk_species]]
            species, species_conf = UNKNOWN_ANIMAL, None
            if ranked and ranked[0][1] >= effective_conf_threshold:
                species, species_conf = ranked[0][0], round(ranked[0][1], 4)

            detections_out.append(
                Detection(
                    bbox=box,
                    label="animal",
                    detector_confidence=conf,
                    species=species,
                    species_confidence=species_conf,
                    top_species=top or None,
                )
            )

        # ── Warnings ──────────────────────────────────────────────────────────
        if kept_as_animal:
            warnings.append(
                f"{kept_as_animal} animal box(es) looked human but were kept as animal "
                "because a person was already detected."
            )
        unknown_count = sum(1 for d in detections_out if d.species == UNKNOWN_ANIMAL)
        if unknown_count:
            warnings.append(
                f"{unknown_count} animal(s) detected but not identified confidently — "
                f"reported as '{UNKNOWN_ANIMAL}'."
            )
        if not detections_out:
            warnings.append("No persons or animals detected above the configured thresholds.")

        detections_out.sort(key=lambda d: 0 if d.label == PERSON else 1)
        stage_timings["total"] = time.perf_counter() - request_start
        logger.info(
            "identify: %d person(s), %d animal(s); timings %s",
            sum(d.label == PERSON for d in detections_out),
            sum(d.label == "animal" for d in detections_out),
            ", ".join(f"{k}={v:.3f}s" for k, v in stage_timings.items()),
        )
        return IdentifyResponse(
            detections=detections_out,
            warnings=warnings or None,
            image_condition=image_condition,
            image_luminance=image_luminance,
            effective_confidence_threshold=effective_conf_threshold,
        )

    except Exception as exc:
        # Never return an empty success here: it would look like an empty photo.
        logger.exception("Unexpected error in /identify")
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc
    finally:
        _inference_lock.release()


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    logger.info("Starting CameraTrap API on http://0.0.0.0:%d", port)
    uvicorn.run(app, host="0.0.0.0", port=port)

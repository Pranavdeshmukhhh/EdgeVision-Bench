"""JSON contracts. Detection inputs use absolute COCO xywh, inference outputs use xyxy."""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Id = Annotated[int, Field(ge=0)]
Rate = Annotated[float, Field(ge=0, le=1)]
Box = Annotated[list[float], Field(min_length=4, max_length=4)]
Count = Annotated[int, Field(ge=0)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Image(Strict):
    id: Id
    width: int | None = Field(None, gt=0)
    height: int | None = Field(None, gt=0)
    file_name: str | None = None
    license: int | None = None
    coco_url: str | None = None
    flickr_url: str | None = None
    date_captured: str | None = None


class Category(Strict):
    id: Id
    name: str = Field(min_length=1, max_length=256)
    supercategory: str | None = None


class Region(Strict):
    image_id: Id
    category_id: Id
    bbox: Box

    @model_validator(mode="after")
    def valid_box(self) -> Self:
        if max(map(abs, self.bbox)) > 1e9 or min(self.bbox[2:]) <= 0:
            raise ValueError("expected [x, y, width, height] with positive dimensions <= 1e9")
        return self


class Annotation(Region):
    id: Id
    iscrowd: int = Field(0, ge=0, le=1)
    area: float | None = Field(None, ge=0)
    segmentation: list[list[float]] | dict[str, Any] | None = None


class Prediction(Region):
    score: Rate


class GroundTruth(Strict):
    images: list[Image] = Field(min_length=1)
    categories: list[Category] = Field(min_length=1)
    annotations: list[Annotation]
    info: dict[str, Any] | None = None
    licenses: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        for field in ("images", "categories", "annotations"):
            rows = getattr(self, field)
            if len({r.id for r in rows}) != len(rows):
                raise ValueError(f"duplicate id in {field}")
        return self


class AnalysisRequest(Strict):
    ground_truth: GroundTruth
    fp32: list[Prediction]
    int8: list[Prediction]
    confidence: Rate = 0.25

    @model_validator(mode="after")
    def references(self) -> Self:
        images = {i.id for i in self.ground_truth.images}
        categories = {c.id for c in self.ground_truth.categories}
        counts: dict[tuple[int, int], int] = {}
        for ann in self.ground_truth.annotations:
            key = (ann.image_id, ann.category_id)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > 2000:
                raise ValueError("too many annotations for one image and category")
        for name, rows in (
            ("annotations", self.ground_truth.annotations),
            ("fp32", self.fp32),
            ("int8", self.int8),
        ):
            for i, row in enumerate(rows):
                if row.image_id not in images:
                    raise ValueError(f"{name}[{i}]: unknown image_id {row.image_id}")
                if row.category_id not in categories:
                    raise ValueError(f"{name}[{i}]: unknown category_id {row.category_id}")
        return self


class ReliabilityBin(Strict):
    low: Rate
    high: Rate
    count: Count
    confidence: Rate | None
    accuracy: Rate | None


class Metrics(Strict):
    ap50: Rate | None
    ap50_95: Rate | None
    precision: Rate
    recall: Rate | None
    mean_iou: Rate | None
    tp: Count
    fp: Count
    fn: Count
    ece: Rate | None
    reliability: list[ReliabilityBin] = Field(min_length=10, max_length=10)


class ClassResult(Strict):
    category_id: Id
    name: str
    support: Count
    fp32: Metrics
    int8: Metrics
    delta_map_pp: float | None
    delta_ap50_pp: float | None
    delta_precision: float
    delta_recall: float | None
    iou_shift: float | None
    ece_drift: float | None
    fp_added: Count
    fp_removed: Count
    fn_added: Count
    fn_removed: Count


class Analysis(Strict):
    confidence: Rate
    classes: list[ClassResult]
    fp32_map: Rate | None
    int8_map: Rate | None
    delta_map_pp: float | None


class Detection(Strict):
    bbox: Box
    class_id: Id
    class_name: str
    confidence: Rate


class Frame(Strict):
    model: str
    image_shape: list[int] = Field(min_length=2, max_length=2)
    count: Count
    detections: list[Detection]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    queue_wait_ms: float
    total_ms: float


class Comparison(Strict):
    fp32: Frame
    int8: Frame


class Backend(Strict):
    name: str
    mean_ms: float
    fps: float
    model_size_mb: float
    speedup_vs_pytorch_fp32: float
    map50_95: Rate
    trial_means_ms: list[float]


class ClassAP(Strict):
    category_id: Id
    name: str
    support: Count
    fp32_ap: Rate
    int8_ap: Rate
    delta_map_pp: float


class Summary(Strict):
    dataset: str
    images: Count
    openvino: Literal["2026.5"]
    compression: float
    delta_map_pp: float
    ci95_pp: list[float] = Field(min_length=2, max_length=2)
    models: list[Backend]
    classes: list[ClassAP]

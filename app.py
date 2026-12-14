import base64
import csv
import io
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hasil_YOLOv8n_cabai" / "YOLOv8n" / "weights" / "best.pt"
EVAL_DIR = BASE_DIR / "hasil_YOLOv8n_cabai"
SAMPLES_DIR = EVAL_DIR / "hasil_testing_YOLOv8n"
STATIC_DIR = BASE_DIR / "static"

IMG_SIZE = 640
MAX_FILE_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DISEASE_INFO = {
    "Anthracnose": {
        "nama_id": "Antraknosa (Patek)",
        "status": "tinggi",
        "deskripsi": "Infeksi jamur Colletotrichum yang menimbulkan bercak cekung kehitaman atau busuk pada buah dan daun cabai.",
        "penanganan": "Petik dan musnahkan bagian tanaman yang terinfeksi, kurangi kelembapan berlebih, perbaiki jarak tanam/drainase, dan aplikasikan fungisida berbahan aktif mankozeb, azoksistrobin, atau tembaga sesuai dosis anjuran.",
    },
    "Aphid": {
        "nama_id": "Kutu Daun (Aphids)",
        "status": "waspada",
        "deskripsi": "Hama pengisap cairan tanaman yang sering bergerombol di pucuk atau balik daun, menyebabkan daun keriting serta menjadi vektor virus.",
        "penanganan": "Semprotkan air bertekanan ringan atau insektisida nabati (minyak nimba/sabun kalium), manfaatkan predator alami (kumbang koksi), atau gunakan insektisida selektif bila populasi melewati ambang kendali.",
    },
    "Armyworm": {
        "nama_id": "Ulat Grayak",
        "status": "tinggi",
        "deskripsi": "Larva pemakan daun dan buah yang membuat lubang tidak beraturan dan dapat menggunduli daun dengan cepat.",
        "penanganan": "Kumpulkan ulat dan kelompok telur secara manual pada pagi/sore hari, pasang perangkap feromon, atau aplikasikan biopestisida (Bacillus thuringiensis) / insektisida yang direkomendasikan.",
    },
    "Healthy": {
        "nama_id": "Daun / Tanaman Sehat",
        "status": "sehat",
        "deskripsi": "Tidak ditemukan gejala penyakit atau serangan hama yang signifikan pada area yang terdeteksi.",
        "penanganan": "Pertahankan pemupukan berimbang, penyiraman teratur, sanitasi gulma, dan lakukan pemantauan rutin setiap 3-5 hari.",
    },
    "Leaf spot": {
        "nama_id": "Bercak Daun (Leaf Spot)",
        "status": "waspada",
        "deskripsi": "Penyakit jamur/bakteri (umumnya Cercospora) yang ditandai bercak bulat kecokelatan atau kelabu dengan tepi gelap pada daun.",
        "penanganan": "Buang daun yang terinfeksi berat, hindari penyiraman dari atas tajuk pada sore hari, dan gunakan fungisida protektif/sistemik sesuai anjuran.",
    },
    "Whitefly": {
        "nama_id": "Kutu Kebul (Whitefly)",
        "status": "tinggi",
        "deskripsi": "Serangga kecil berwarna putih di balik daun yang mengisap cairan daun dan menularkan virus kuning (Gemini/Begomovirus).",
        "penanganan": "Pasang perangkap likat kuning (yellow sticky trap), bersihkan gulma inang di sekitar lahan, gunakan mulsa plastik perak, dan kendalikan dengan minyak nimba atau insektisida terarah.",
    },
    "Yellowish": {
        "nama_id": "Daun Menguning (Yellowish / Virus Kuning)",
        "status": "tinggi",
        "deskripsi": "Gejala klorosis atau daun menguning yang sering berkaitan dengan infeksi virus kuning yang dibawa kutu kebul atau defisiensi nutrisi.",
        "penanganan": "Cabut tanaman yang terserang parah agar tidak menular, kendalikan vektor kutu kebul di lahan, dan pastikan kecukupan unsur hara (N, Mg, Fe).",
    },
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model weights tidak ditemukan di: {MODEL_PATH}")
    app.state.model = YOLO(str(MODEL_PATH))
    yield


app = FastAPI(
    title="Deteksi Penyakit & Hama Cabai (YOLOv8n)",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/assets/eval", StaticFiles(directory=str(EVAL_DIR)), name="eval_assets")


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _validate_threshold(value: float, name: str) -> float:
    if not (0.05 <= value <= 0.95):
        raise HTTPException(status_code=400, detail=f"Parameter {name} harus di antara 0.05 dan 0.95.")
    return value


def _load_image_from_upload(upload: UploadFile, raw_bytes: bytes) -> Image.Image:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Format file tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP.",
        )
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran file melebihi batas maksimum 10 MB.")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid.") from exc


def _load_image_from_sample(sample_name: str) -> Image.Image:
    clean_name = Path(sample_name).name
    if clean_name != sample_name or not clean_name:
        raise HTTPException(status_code=400, detail="Nama sampel tidak valid.")
    target = (SAMPLES_DIR / clean_name).resolve()
    if target.parent != SAMPLES_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="Gambar sampel tidak ditemukan.")
    try:
        return Image.open(target).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=500, detail="Gagal membaca gambar sampel.") from exc


def _encode_annotated_jpeg(bgr_array) -> str:
    rgb_array = bgr_array[:, :, ::-1]
    pil_img = Image.fromarray(rgb_array)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    model = getattr(app.state, "model", None)
    names = list(model.names.values()) if model is not None else []
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH.relative_to(BASE_DIR)),
        "imgsz": IMG_SIZE,
        "classes": names,
    }


@app.get("/api/samples")
async def get_samples():
    if not SAMPLES_DIR.is_dir():
        return {"samples": []}
    files = sorted(
        f for f in SAMPLES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
    )
    return {
        "samples": [
            {
                "name": f.name,
                "label": f.name.split("_jpg")[0].replace("-", " "),
                "url": f"/assets/eval/hasil_testing_YOLOv8n/{f.name}",
            }
            for f in files
        ]
    }


@app.get("/api/evaluation")
async def get_evaluation():
    return {
        "evaluation_summary": _read_csv_rows(EVAL_DIR / "ringkasan_evaluasi_YOLOv8n.csv"),
        "dataset_stats": _read_csv_rows(EVAL_DIR / "statistik_dataset.csv"),
        "charts": [
            {"title": "Kurva Training & Validasi", "url": "/assets/eval/YOLOv8n/results.png"},
            {"title": "Confusion Matrix", "url": "/assets/eval/YOLOv8n/confusion_matrix.png"},
            {"title": "Precision-Recall Curve", "url": "/assets/eval/YOLOv8n/BoxPR_curve.png"},
        ],
    }


@app.post("/api/predict")
async def predict(
    file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
    conf: float = Form(default=0.25),
    iou: float = Form(default=0.45),
):
    conf = _validate_threshold(conf, "conf")
    iou = _validate_threshold(iou, "iou")

    if file is not None and file.filename:
        raw_bytes = await file.read()
        image = _load_image_from_upload(file, raw_bytes)
        source_name = file.filename
    elif sample_name:
        image = _load_image_from_sample(sample_name)
        source_name = sample_name
    else:
        raise HTTPException(status_code=400, detail="Harap unggah gambar atau pilih gambar sampel.")

    model: YOLO = app.state.model
    start = time.perf_counter()
    results = model.predict(image, imgsz=IMG_SIZE, conf=conf, iou=iou, verbose=False)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    result = results[0]
    detections = []
    class_counter: Counter[str] = Counter()

    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = str(model.names.get(cls_id, cls_id))
            confidence = round(float(box.conf[0].item()), 4)
            coords = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            class_counter[cls_name] += 1
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": confidence,
                    "bbox": coords,
                }
            )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    recommendations = [
        {"class_name": cls_name, "count": count, **DISEASE_INFO.get(cls_name, {})}
        for cls_name, count in class_counter.items()
    ]

    annotated_data_url = _encode_annotated_jpeg(result.plot())

    return {
        "source": source_name,
        "image_width": image.width,
        "image_height": image.height,
        "conf": conf,
        "iou": iou,
        "inference_ms": elapsed_ms,
        "total_detections": len(detections),
        "counts": dict(class_counter),
        "detections": detections,
        "recommendations": recommendations,
        "annotated_image": annotated_data_url,
    }

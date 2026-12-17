import json
import math
import os
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

st.set_page_config(page_title="Plant Disease Detector (Calibrated + Grad-CAM)", page_icon="🌿", layout="centered")

MODEL_PATH = "models/best_mobilenet_model.pth"
CALIBRATION_PATH = "models/calibration.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

DISEASE_INFO = {
    "healthy": {
        "info": "The leaf appears healthy with normal green coloration and no visible lesions or mold.",
        "management": [
            "Continue regular watering and balanced fertilization.",
            "Inspect leaves periodically for early signs of spots or pests.",
            "Maintain good plant spacing for airflow.",
        ],
    },
    "apple_scab": {
        "info": "Apple scab is a fungal disease causing olive-green to dark brown velvety spots on leaves and fruit.",
        "management": ["Rake and destroy fallen infected leaves.", "Prune trees to improve sunlight and airflow.", "Consult local extension guidelines for preventive spring sprays."],
    },
    "black_rot": {
        "info": "Black rot is a fungal infection causing dark circular leaf lesions and rotting/mummified fruit.",
        "management": ["Remove dead wood and mummified fruit.", "Avoid overhead watering that keeps leaves wet.", "Use recommended preventive fungicides if advised locally."],
    },
    "cedar_apple_rust": {
        "info": "Cedar apple rust produces bright yellow-orange spots on apple leaves.",
        "management": ["Remove nearby wild cedar/juniper galls when practical.", "Choose rust-resistant apple varieties.", "Consult local orchard guidance for spring protection."],
    },
    "powdery_mildew": {
        "info": "Powdery mildew forms white or gray powdery patches on leaf surfaces.",
        "management": ["Increase airflow by pruning and spacing plants.", "Water at the base instead of wetting foliage.", "Remove heavily infected leaves."],
    },
    "gray_leaf_spot": {
        "info": "Gray leaf spot causes rectangular gray-to-tan lesions along leaf veins.",
        "management": ["Rotate crops away from corn for 1-2 seasons.", "Manage crop residue after harvest.", "Select disease-tolerant hybrids."],
    },
    "common_rust": {
        "info": "Common rust produces small cinnamon-brown powdery pustules on leaves.",
        "management": ["Plant rust-resistant varieties.", "Monitor crops early during cool, humid weather.", "Consult an agronomist before applying fungicides."],
    },
    "northern_leaf_blight": {
        "info": "Northern leaf blight causes long, cigar-shaped grayish-green or tan lesions on corn leaves.",
        "management": ["Practice crop rotation and residue management.", "Use resistant hybrids suited to your region.", "Seek local agronomic advice if infection spreads quickly."],
    },
    "esca": {
        "info": "Esca (Black Measles) is a grapevine trunk fungal disease causing tiger-striped leaf discoloration.",
        "management": ["Prune during dry weather and protect large pruning wounds.", "Remove dead wood and sanitize pruning tools.", "Seek specialist viticulture inspection."],
    },
    "leaf_blight": {
        "info": "Leaf blight causes irregular dark reddish-brown spots on older leaves.",
        "management": ["Remove fallen leaves and improve canopy airflow.", "Avoid excessive overhead irrigation.", "Follow local vineyard management schedules."],
    },
    "haunglongbing": {
        "info": "Huanglongbing (Citrus Greening) is a bacterial disease spread by psyllid insects, causing yellow mottling.",
        "management": ["Control Asian citrus psyllid insects.", "Use certified disease-free nursery plants.", "Report suspected trees to local agricultural authorities."],
    },
    "bacterial_spot": {
        "info": "Bacterial spot causes small dark water-soaked spots on leaves and fruit.",
        "management": ["Use disease-free seeds/transplants and sanitize tools.", "Avoid handling wet plants to prevent spreading bacteria.", "Water at soil level and remove infected debris."],
    },
    "early_blight": {
        "info": "Early blight causes dark brown spots with concentric 'target-ring' patterns on older leaves.",
        "management": ["Remove lower infected leaves and mulch soil.", "Rotate tomato/potato crops every 2-3 years.", "Water at the base in the morning."],
    },
    "late_blight": {
        "info": "Late blight is a fast-spreading disease producing dark water-soaked lesions and white mold under leaves.",
        "management": ["Remove and destroy infected plants immediately.", "Avoid overhead watering and improve ventilation.", "Contact an agricultural advisor promptly."],
    },
    "leaf_mold": {
        "info": "Leaf mold causes pale yellow upper leaf spots and olive-green fuzzy mold underneath.",
        "management": ["Reduce humidity with better ventilation and spacing.", "Water at the root zone and avoid wetting leaves.", "Remove affected lower leaves."],
    },
    "septoria_leaf_spot": {
        "info": "Septoria leaf spot causes small circular spots with dark borders and gray centers on lower leaves.",
        "management": ["Prune infected lower leaves and mulch around plants.", "Rotate crops and clear debris after harvest.", "Avoid overhead watering."],
    },
    "spider_mites": {
        "info": "Two-spotted spider mites cause fine yellow stippling, bronzing, and tiny webbing under leaves.",
        "management": ["Inspect leaf undersides and gently rinse foliage with water.", "Encourage natural predators.", "Use insecticidal soap or horticultural oil carefully if needed."],
    },
    "target_spot": {
        "info": "Target spot causes brown lesions with concentric rings and yellow halos.",
        "management": ["Improve airflow and avoid prolonged leaf wetness.", "Remove heavily affected debris and rotate crops.", "Consult local extension advice for targeted control."],
    },
    "yellow_leaf_curl": {
        "info": "Tomato Yellow Leaf Curl Virus (TYLCV) is spread by whiteflies, causing upward leaf curling and yellowing.",
        "management": ["Control whitefly populations with traps or approved methods.", "Remove infected plants early to protect nearby crops.", "Plant virus-resistant tomato varieties."],
    },
    "mosaic_virus": {
        "info": "Tomato mosaic virus causes mottled light- and dark-green patterns and leaf distortion.",
        "management": ["Wash hands and disinfect tools after touching plants.", "Remove and dispose of infected plants (do not compost).", "Choose mosaic-resistant cultivars."],
    },
}

def parse_class(raw_name):
    plant_raw, disease_raw = raw_name.split("___", 1) if "___" in raw_name else (raw_name, "Unknown")
    plant = " ".join(plant_raw.replace("_", " ").split())
    disease = " ".join(disease_raw.replace("_", " ").split())
    status = "Healthy" if "healthy" in disease.lower() else "Diseased"
    return plant, disease, status

def get_info(raw_name):
    lowered = raw_name.lower()
    for key, val in DISEASE_INFO.items():
        if key in lowered:
            return val
    return {
        "info": "Plant leaf condition identified by the deep learning model.",
        "management": ["Monitor the plant closely and isolate affected foliage.", "Maintain good watering and airflow.", "Consult a local agricultural expert for confirmation."],
    }

def apply_heat_colormap(heatmap):
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

def generate_gradcam_overlay(model, input_tensor, original_image, target_class, alpha=0.45):
    activations = []
    def hook_fn(_m, _inp, out):
        out.retain_grad()
        activations.append(out)

    handle = model.features.register_forward_hook(hook_fn)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            inp = input_tensor.clone().detach().requires_grad_(True)
            logits = model(inp)
            logits[0, target_class].backward()

        act_t = activations[0]
        act = act_t[0].detach()
        grad = act_t.grad[0].detach()
        weights = grad.mean(dim=(1, 2))
        cam = F.relu(torch.sum(weights[:, None, None] * act, dim=0)).cpu().numpy()
        cmin, cmax = cam.min(), cam.max()
        cam = (cam - cmin) / (cmax - cmin) if (cmax - cmin) > 1e-8 else np.zeros_like(cam)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    base = original_image.convert("RGB")
    heat = Image.fromarray(apply_heat_colormap(cam)).resize(base.size, resample=Image.Resampling.BILINEAR)
    return Image.blend(base, heat, alpha=alpha)

def evaluate_ood_and_calibrate(logits, feat_vec, profile, num_classes, override_min_prob):
    T = float(profile.get("temperature", 1.35))
    min_prob = float(override_min_prob)
    max_ent = float(profile.get("max_normalized_entropy", 0.35))
    max_eng = float(profile.get("max_energy", -4.0))
    min_cos = float(profile.get("min_cosine_similarity", 0.55))

    logits_1d = logits.detach().float().cpu().squeeze(0)
    scaled = logits_1d / T
    cal_probs = F.softmax(scaled, dim=0)

    max_p = float(torch.max(cal_probs).item())
    ent = float(-torch.sum(cal_probs * torch.log(cal_probs + 1e-12)).item()) / math.log(max(num_classes, 2))
    eng = float(-T * torch.logsumexp(scaled, dim=0).item())

    cos_sim = None
    centroids = profile.get("centroids")
    if centroids is not None and feat_vec is not None:
        c_arr = np.asarray(centroids, dtype=np.float32)
        f_norm = feat_vec / (np.linalg.norm(feat_vec) + 1e-8)
        cos_sim = float(np.max(c_arr @ f_norm))

    reasons = []
    if max_p < min_prob:
        reasons.append(f"Calibrated confidence {max_p*100:.2f}% < {min_prob*100:.0f}% threshold")
    if ent > max_ent:
        reasons.append(f"Normalized entropy {ent:.3f} > {max_ent:.3f} (uncertain probability spread)")
    if eng > max_eng:
        reasons.append(f"OOD energy score {eng:.2f} > {max_eng:.2f} (weak class activation)")
    if cos_sim is not None and cos_sim < min_cos:
        reasons.append(f"Feature cosine similarity {cos_sim:.3f} < {min_cos:.3f} (far from known crop embeddings)")

    return {
        "cal_probs": cal_probs,
        "cal_conf": round(max_p * 100, 2),
        "entropy": round(ent, 4),
        "energy": round(eng, 3),
        "cos_sim": round(cos_sim, 4) if cos_sim is not None else None,
        "T": T,
        "is_known": len(reasons) == 0,
        "reasons": reasons,
    }

def analyze_with_botanical_api(image, api_key):
    from google import genai
    client = genai.Client(api_key=api_key)
    prompt = (
        "You are a botanist and plant health specialist. Analyze this plant image.\n"
        "Respond ONLY with valid JSON (no markdown fences) using these exact keys:\n"
        '{\n'
        '  "plant": "Common plant name and scientific name if recognizable",\n'
        '  "botanical_summary": "1-2 sentences of botanical background (plant family, typical foliage/habitat).",\n'
        '  "status": "Healthy or Diseased or Unclear",\n'
        '  "disease": "Likely visible issue/symptom or Healthy",\n'
        '  "confidence_label": "High, Medium, or Low",\n'
        '  "info": "2 sentences describing the visible leaf symptoms.",\n'
        '  "management": ["General care / precaution 1", "General care / precaution 2", "General care / precaution 3"]\n'
        '}'
    )
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=[prompt, image])
    txt = resp.text.strip()
    if txt.startswith("```"):
        txt = "\n".join(line for line in txt.splitlines() if not line.strip().startswith("```")).strip()
    return json.loads(txt)

@st.cache_resource
def load_model_and_calibration():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]

    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.classifier[1].in_features, len(class_names)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    if os.path.exists(CALIBRATION_PATH):
        with open(CALIBRATION_PATH) as f:
            cal_profile, has_cal = json.load(f), True
    else:
        cal_profile, has_cal = {"temperature": 1.35, "min_calibrated_prob": 0.72, "max_normalized_entropy": 0.35, "max_energy": -4.0, "min_cosine_similarity": 0.55, "centroids": None}, False

    return model, class_names, device, cal_profile, has_cal

st.title("🌿 AI-Based Plant Disease Detection")
st.write(
    "Upload a leaf image to run our **MobileNetV2 baseline CNN** with **Temperature Calibration**, "
    "**OOD Unknown-Plant Rejection**, **Grad-CAM visualization**, and **Botanical API lookup**."
)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found at {MODEL_PATH}. Please mount Google Drive.")
    st.stop()

model, class_names, device, cal_profile, has_cal = load_model_and_calibration()

with st.sidebar:
    st.header("Calibration & OOD Settings")
    if has_cal:
        st.success(f"Loaded calibration.json (T = {cal_profile['temperature']})")
    else:
        st.info(f"Using default calibration (T = {cal_profile['temperature']})")

    min_prob_pct = st.slider(
        "Min Calibrated Confidence (%)", 50, 95,
        int(round(cal_profile.get("min_calibrated_prob", 0.72) * 100)), 5
    )
    show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)

    st.divider()
    st.header("Botanical API Status")
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""
    if api_key.strip():
        st.success("Botanical API connected (server secret)")
    else:
        st.warning("Botanical API not configured on server")
    st.caption("**CNN Supported Crops (14):** Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato.")

uploaded_file = st.file_uploader("Upload a plant leaf image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        img = Image.open(uploaded_file)
        img.verify()
        uploaded_file.seek(0)
        leaf_img = Image.open(uploaded_file).convert("RGB")
        if leaf_img.size[0] < 32 or leaf_img.size[1] < 32:
            st.error("Image is too small. Please upload a clearer photo.")
            st.stop()
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Unsupported or corrupted image file.")
        st.stop()

    st.image(leaf_img, caption="Uploaded Leaf Image", use_container_width=True)

    if st.button("Predict Disease", type="primary", use_container_width=True):
        tensor = eval_transform(leaf_img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            raw_probs = F.softmax(logits, dim=1)[0]
            feat_vec = F.adaptive_avg_pool2d(model.features(tensor), (1, 1)).flatten(1).squeeze(0).cpu().numpy()

        ood = evaluate_ood_and_calibrate(logits, feat_vec, cal_profile, len(class_names), min_prob_pct / 100.0)
        top_idx = int(torch.argmax(ood["cal_probs"]).item())
        raw_class = class_names[top_idx]
        plant, disease, status = parse_class(raw_class)

        st.divider()

        if show_gradcam:
            st.subheader("CNN Visual Explanation (Grad-CAM)")
            cam_img = generate_gradcam_overlay(model, tensor, leaf_img, target_class=top_idx)
            c1, c2 = st.columns(2)
            c1.image(leaf_img, caption="Original Leaf", use_container_width=True)
            c2.image(cam_img, caption=f"Grad-CAM Focus ({plant} — {disease})", use_container_width=True)

        if ood["is_known"]:
            details = get_info(raw_class)
            st.success("Verified In-Distribution Crop — **MobileNetV2 Baseline CNN**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Plant Name", plant)
            col2.metric("Health Status", status)
            col3.metric("Calibrated Confidence", f"{ood['cal_conf']:.2f}%")

            if status == "Healthy":
                st.success(f"**Predicted Condition:** {disease}")
            else:
                st.error(f"**Detected Disease:** {disease}")

            st.subheader("Basic Disease Information")
            st.write(details["info"])
            st.subheader("General Management Suggestions")
            for tip in details["management"]:
                st.write(f"- {tip}")

            with st.expander("Calibration & OOD Diagnostics"):
                st.write(f"- **Raw Softmax:** {float(torch.max(raw_probs).item())*100:.2f}% -> **Calibrated (T={ood['T']}):** {ood['cal_conf']:.2f}%")
                st.write(f"- **Normalized Entropy:** {ood['entropy']}")
                st.write(f"- **Energy Score:** {ood['energy']}")
                if ood["cos_sim"] is not None:
                    st.write(f"- **Centroid Cosine Similarity:** {ood['cos_sim']}")
        else:
            st.error("**Unknown / Out-of-Distribution Plant Detected — CNN Disease Prediction Rejected**")
            st.write("This image failed our calibrated OOD checks for the 14 supported PlantVillage crops, so the CNN refused to guess a misleading disease.")
            with st.expander("Why Was It Rejected? (OOD Check Details)"):
                for r in ood["reasons"]:
                    st.write(f"- {r}")
                st.write(f"- *Rejected top CNN candidate:* {plant} — {disease} (Calibrated: {ood['cal_conf']:.2f}%)")

            if not api_key.strip():
                st.warning("Add `GEMINI_API_KEY` in Colab Secrets or the sidebar to identify unknown plants via the Botanical API.")
            else:
                try:
                    with st.spinner("Identifying plant & botanical info via Botanical API..."):
                        bot = analyze_with_botanical_api(leaf_img, api_key.strip())
                    st.info("Identified via **Botanical API (Plant Identification & Botanical Info)**")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Identified Plant", bot.get("plant", "Unknown"))
                    col2.metric("Visual Condition", bot.get("status", "Unclear"))
                    col3.metric("Botanical Certainty", bot.get("confidence_label", "Medium"))
                    if bot.get("botanical_summary"):
                        st.subheader("Botanical Information")
                        st.write(bot["botanical_summary"])
                    st.subheader("Observed Leaf Symptoms")
                    st.write(f"**Likely Issue:** {bot.get('disease', 'Needs inspection')}")
                    st.write(bot.get("info", ""))
                    st.subheader("General Care & Precautions")
                    for tip in bot.get("management", []):
                        st.write(f"- {tip}")
                except Exception as exc:
                    st.error(f"Botanical API lookup failed: {exc}")

        st.warning("**Disclaimer:** Predictions are AI-assisted and for educational/informational support only. Please confirm any diagnosis with a qualified agricultural expert.")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model import load_models, preprocess_input, predict
from groq_explainer import explain_attack

app = FastAPI(title="ARIA - Automated Risk Intelligence Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load all models on startup
rf_model, xgb_model, scaler, selected_features, class_names, cat_encoders = load_models()

class NetworkLog(BaseModel):
    duration: float = 0
    protocol_type: str = "tcp"
    service: str = "http"
    flag: str = "SF"
    src_bytes: float = 0
    dst_bytes: float = 0
    land: float = 0
    wrong_fragment: float = 0
    urgent: float = 0
    hot: float = 0
    num_failed_logins: float = 0
    logged_in: float = 0
    num_compromised: float = 0
    root_shell: float = 0
    su_attempted: float = 0
    num_root: float = 0
    num_file_creations: float = 0
    num_shells: float = 0
    num_access_files: float = 0
    num_outbound_cmds: float = 0
    is_host_login: float = 0
    is_guest_login: float = 0
    count: float = 0
    srv_count: float = 0
    serror_rate: float = 0
    srv_serror_rate: float = 0
    rerror_rate: float = 0
    srv_rerror_rate: float = 0
    same_srv_rate: float = 0
    diff_srv_rate: float = 0
    srv_diff_host_rate: float = 0
    dst_host_count: float = 0
    dst_host_srv_count: float = 0
    dst_host_same_srv_rate: float = 0
    dst_host_diff_srv_rate: float = 0
    dst_host_same_src_port_rate: float = 0
    dst_host_srv_diff_host_rate: float = 0
    dst_host_serror_rate: float = 0
    dst_host_srv_serror_rate: float = 0
    dst_host_rerror_rate: float = 0
    dst_host_srv_rerror_rate: float = 0

@app.post("/analyze")
async def analyze(log: NetworkLog):
    try:
        raw_input = log.model_dump()
        
        features_scaled = preprocess_input(
            raw_input, scaler, selected_features, cat_encoders
        )
        
        result = predict(features_scaled, rf_model, xgb_model, class_names)
        
        explanation = explain_attack(
            result["prediction"],
            result["confidence"],
            result["model_used"]
        )
        
        return {
            "attack_type": result["prediction"],
            "model_used": result["model_used"],
            "confidence": result["confidence"],
            "severity": explanation["severity"],
            "explanation": explanation["explanation"],
            "impact": explanation["impact"],
            "remediation": explanation["remediation"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {
        "status": "running",
        "project": "ARIA",
        "version": "1.0.0"
    }

@app.get("/classes")
def get_classes():
    return {"classes": class_names}
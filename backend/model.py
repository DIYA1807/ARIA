import joblib
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

def load_models():
    rf_model         = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
    xgb_model        = joblib.load(os.path.join(MODEL_DIR, "xgb_model.pkl"))
    scaler           = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    selected_features = joblib.load(os.path.join(MODEL_DIR, "selected_features.pkl"))
    class_names      = joblib.load(os.path.join(MODEL_DIR, "class_names.pkl"))
    cat_encoders     = joblib.load(os.path.join(MODEL_DIR, "cat_encoders.pkl"))

    return rf_model, xgb_model, scaler, selected_features, class_names, cat_encoders

def preprocess_input(raw_input: dict, scaler, selected_features, cat_encoders):
    CAT_COLS = ["protocol_type", "service", "flag"]
    
    ALL_FEATURES = [
        "duration", "protocol_type", "service", "flag", "src_bytes",
        "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
        "num_failed_logins", "logged_in", "num_compromised", "root_shell",
        "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate",
        "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
        "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
        "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate", "failed_login_ratio", "root_shell_ratio",
        "suspicion_score"
    ]

    # Encode categorical
    for col in CAT_COLS:
        le = cat_encoders[col]
        val = raw_input[col]
        if val in le.classes_:
            raw_input[col] = int(le.transform([val])[0])
        else:
            raw_input[col] = 0

    # Engineer features
    raw_input["failed_login_ratio"] = raw_input["num_failed_logins"] / (raw_input["count"] + 1)
    raw_input["root_shell_ratio"]   = raw_input["root_shell"] / (raw_input["duration"] + 1)
    raw_input["suspicion_score"]    = (raw_input["num_failed_logins"] + 
                                       raw_input["root_shell"] + 
                                       raw_input["su_attempted"])

    # Step 1: ALL 44 features array banao
    all_features_array = np.array([raw_input[f] for f in ALL_FEATURES]).reshape(1, -1)
    
    # Step 2: Pehle scale karo (44 features)
    scaled_all = scaler.transform(all_features_array)
    
    # Step 3: Phir selected 30 features pick karo
    selected_indices = [ALL_FEATURES.index(f) for f in selected_features]
    features_final = scaled_all[:, selected_indices]
    
    return features_final

def predict(features_scaled, rf_model, xgb_model, class_names):
    rf_proba  = rf_model.predict_proba(features_scaled)[0]
    xgb_proba = xgb_model.predict_proba(features_scaled)[0]

    rf_pred  = np.argmax(rf_proba)
    xgb_pred = np.argmax(xgb_proba)
    rf_conf  = max(rf_proba)
    xgb_conf = max(xgb_proba)

    if rf_conf >= xgb_conf:
        final_pred = rf_pred
        model_used = "Random Forest"
        confidence = rf_conf
    else:
        final_pred = xgb_pred
        model_used = "XGBoost"
        confidence = xgb_conf

    return {
        "prediction": class_names[int(final_pred)],
        "model_used": model_used,
        "confidence": round(float(confidence) * 100, 2)
    }
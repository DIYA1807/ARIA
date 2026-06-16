import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SEVERITY_MAP = {
    "normal": "None",
    "neptune": "Critical",
    "satan": "High",
    "ipsweep": "High",
    "portsweep": "High",
    "smurf": "Critical",
    "nmap": "Medium",
    "back": "High",
    "teardrop": "High",
    "warezclient": "Medium",
    "pod": "Medium",
    "guess_passwd": "Critical",
    "buffer_overflow": "Critical",
    "warezmaster": "Medium",
    "land": "High",
    "imap": "Medium",
    "rootkit": "Critical",
    "loadmodule": "High",
    "ftp_write": "High",
    "multihop": "High",
    "phf": "Medium",
    "perl": "High",
    "spy": "Critical"
}

def explain_attack(attack_type: str, confidence: float, model_used: str) -> dict:
    
    if attack_type == "normal":
        return {
            "explanation": "No attack detected. Network traffic appears normal.",
            "severity": "None",
            "impact": "No impact. System is safe.",
            "remediation": [
                "Continue monitoring network traffic",
                "Keep security patches up to date",
                "Maintain regular security audits"
            ]
        }

    severity = SEVERITY_MAP.get(attack_type.lower(), "High")

    prompt = f"""
You are ARIA, an expert cybersecurity AI analyst.

A network intrusion detection system detected:
- Attack Type: {attack_type}
- Severity: {severity}
- Detection Confidence: {confidence}%
- Model Used: {model_used}

Respond ONLY with a valid JSON object with these exact keys:
{{
    "explanation": "2-3 line simple explanation of what this attack is and how it works",
    "impact": "1-2 lines on what damage this attack can cause to the system",
    "remediation": ["step 1", "step 2", "step 3"]
}}

No extra text, no markdown, only JSON.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    raw = response.choices[0].message.content.strip()
    
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {
            "explanation": f"{attack_type} attack detected with {confidence}% confidence.",
            "impact": "Potential security breach. Immediate action recommended.",
            "remediation": [
                "Block suspicious IP immediately",
                "Review system logs",
                "Contact security team"
            ]
        }

    result["severity"] = severity
    return result
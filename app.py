import os
import re
import json
import PyPDF2
import docx
import pdfplumber
from docx import Document
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

app = Flask(__name__)
CORS(app)

# Configure Gemini
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

# --- TEXT EXTRACTION ---
def extract_text_from_file(file):
    filename = file.filename.lower()
    text = ""
    
    if filename.endswith('.pdf'):
        with pdfplumber.open(file) as pdf:
            text = "\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
    elif filename.endswith('.docx'):
        doc = Document(file)
        text = "\n".join([para.text for para in doc.paragraphs])
    else:
        text = file.read().decode('utf-8', errors='ignore')
    return text

# --- AI BRAIN ---

def get_ai_analysis(resume_text, job_desc=""):
    # Define the system instruction for the model persona
    # Everything below must be indented by 4 spaces
    system_instruction = (
    "You are an expert ATS and career coach. Return ONLY a valid JSON object. "
    "Use this exact schema (include all keys, even if empty): "
    '{'
    '"overall_score": int, '
    '"score_breakdown": {"experience_quality": int, "skills_breadth": int, "impact_demonstration": int, "education": int, "presentation": int, "innovation": int}, '
    '"candidate": {"name": str, "email": str, "phone": str, "location": str, "linkedin": str, "github": str, "summary": str}, '
    '"skills": {"technical": [], "languages": [], "tools": [], "soft": []}, '
    '"experience": [{"role": str, "company": str, "duration": str, "impact_score": int, "highlights": []}], '
    '"education": [{"degree": str, "institution": str, "year": str}], '
    '"strengths": [], '
    '"growth_areas": [], '
    '"bias_check": {"career_gaps_detected": bool, "non_linear_path": bool, "notes": str}, '
    '"job_match": {"match_score": int, "matched_skills": [], "missing_skills": [], "recommendation": str}'
    '}'
    )

    # Initialize the model
    model = genai.GenerativeModel(
        model_name='gemini-2.5-flash',
        system_instruction=system_instruction
    )

    prompt = f"Parse this resume word-by-word:\n{resume_text}\n\nJob Description: {job_desc}"
    
    # Generate content
    response = model.generate_content(
    prompt,
    generation_config=genai.types.GenerationConfig(temperature=0.0) # Set to 0
    )
    
    # Clean and parse
    raw_text = response.text.replace('```json', '').replace('```', '').strip()
    
    try:
        data = json.loads(raw_text)
        print(f"DEBUG: Insights found: Strengths={len(data.get('strengths', []))}, Growth={len(data.get('growth_areas', []))}")
        print("--- AI RESPONSE DATA ---")
        print(json.dumps(data, indent=2))
        return data
        
    except json.JSONDecodeError:
        print("ERROR: Failed to parse JSON from AI.")
        return {"overall_score": 0, "candidate": {"name": "Error"}}

# --- ROUTES ---
@app.route('/', methods=['GET'])
def index():
    return jsonify({"status": "success", "message": "ResumeIQ API is live!"}), 200

@app.route('/api/parse', methods=['POST'])
def parse_resume():
    if 'resume' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400
    
    file = request.files['resume']
    job_desc = request.form.get('job_description', '')
    
    try:
        # 1. Extract
        text = extract_text_from_file(file)
        if not text.strip():
            raise Exception("Could not extract text from file.")
            
        # 2. Analyze
        analysis_result = get_ai_analysis(text, job_desc)
        
        return jsonify({"success": True, "data": analysis_result})
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)

import streamlit as st
import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------
# LOAD ENVIRONMENT
# ---------------------------------

load_dotenv()

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: white;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #8b9cff;
}

.subtitle {
    color: #aab4ca;
    font-size: 17px;
}

div.stButton > button {
    background: #635bff;
    color: white;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background: #172238;
    padding: 20px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# HEADER
# ---------------------------------

st.markdown(
    '<div class="main-title">📄 AI Resume Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Resume Analysis Powered by Google Gemini AI</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------
# SIDEBAR
# ---------------------------------

with st.sidebar:
    st.title("⚙️ Settings")
    st.info("Upload your resume and select your target job.")
    st.success("AI Engine: Gemini")
    st.caption("Your resume is processed for analysis.")

# ---------------------------------
# INPUT SECTION
# ---------------------------------

st.subheader("📌 Resume Details")

col1, col2 = st.columns(2)

with col1:
    role = st.text_input(
        "Target Job Role",
        placeholder="e.g. Software Developer"
    )

with col2:
    experience = st.selectbox(
        "Experience Level",
        [
            "Fresher",
            "0-2 Years",
            "2-5 Years",
            "5+ Years"
        ]
    )

resume = st.file_uploader(
    "📎 Upload Your Resume",
    type=["pdf", "txt"]
)

# ---------------------------------
# GEMINI ANALYSIS FUNCTION
# ---------------------------------

def analyze_resume(uploaded_file, role, experience):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "Gemini API key missing. Check your .env file."
        )

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are an expert technical recruiter and resume analyst.

Analyze the uploaded resume for the target job role.

TARGET JOB ROLE: {role}

EXPERIENCE LEVEL: {experience}

Read all available resume content, including text in scanned
PDF pages and images.

Return ONLY valid JSON in this exact structure:

{{
    "match_score": 75,
    "summary": "Overall resume analysis",
    "matched_skills": [
        "Python",
        "SQL"
    ],
    "skill_gaps": [
        "Data Structures",
        "REST API"
    ],
    "strengths": [
        "Good academic projects"
    ],
    "actionable_improvements": [
        "Add measurable achievements"
    ],
    "bullet_rewrites": [
        {{
            "original": "Original resume sentence",
            "improved": "Improved truthful version"
        }}
    ]
}}

IMPORTANT RULES:

1. Match score must be an integer between 0 and 100.
2. Analyze only information actually present in the resume.
3. Never invent qualifications or experience.
4. Give practical job-specific suggestions.
5. Identify missing skills relevant to the target role.
6. Return valid JSON only.
7. If the resume is unreadable, explain that in summary.
"""

    file_bytes = uploaded_file.getvalue()

    if uploaded_file.name.lower().endswith(".pdf"):

        file_part = types.Part.from_bytes(
            data=file_bytes,
            mime_type="application/pdf"
        )

        contents = [prompt, file_part]

    else:

        resume_text = file_bytes.decode(
            "utf-8",
            errors="replace"
        )

        contents = [
            prompt + "\n\nRESUME CONTENT:\n" + resume_text[:25000]
        ]

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config={
            "response_mime_type": "application/json"
        }
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    result = json.loads(response.text)

    required_keys = [
        "match_score",
        "summary",
        "matched_skills",
        "skill_gaps",
        "strengths",
        "actionable_improvements",
        "bullet_rewrites"
    ]

    for key in required_keys:
        if key not in result:
            raise ValueError(f"Missing AI response field: {key}")

    if not isinstance(result["match_score"], (int, float)):
        raise ValueError("Invalid match score received.")

    return result


# ---------------------------------
# ANALYZE BUTTON
# ---------------------------------

if st.button("🚀 Analyze My Resume"):

    if not resume:
        st.warning("Please upload your resume.")

    elif not role.strip():
        st.warning("Please enter your target job role.")

    else:

        try:

            with st.spinner(
                "🤖 Gemini AI is analyzing your resume..."
            ):

                result = analyze_resume(
                    resume,
                    role,
                    experience
                )

            # ---------------------------------
            # RESULTS
            # ---------------------------------

            st.success("✅ Resume Analysis Completed!")

            st.divider()

            # SCORE
            st.subheader("📊 Resume Match Score")

            score = max(
                0,
                min(100, int(result["match_score"]))
            )

            st.metric(
                label="Overall Match",
                value=f"{score}/100"
            )

            st.progress(score)

            st.info(result["summary"])

            # SKILLS
            st.divider()

            left, right = st.columns(2)

            with left:

                st.subheader("✅ Matched Skills")

                if result["matched_skills"]:
                    for skill in result["matched_skills"]:
                        st.success(skill)
                else:
                    st.write("No matched skills identified.")

            with right:

                st.subheader("⚠️ Skill Gaps")

                if result["skill_gaps"]:
                    for skill in result["skill_gaps"]:
                        st.warning(skill)
                else:
                    st.write("No major skill gaps identified.")

            # STRENGTHS
            st.divider()

            st.subheader("💪 Your Strengths")

            for item in result["strengths"]:
                st.write("•", item)

            # IMPROVEMENTS
            st.divider()

            st.subheader("🎯 Actionable Improvements")

            for i, tip in enumerate(
                result["actionable_improvements"],
                1
            ):
                st.markdown(f"**{i}.** {tip}")

            # BULLET REWRITES
            st.divider()

            st.subheader("✨ AI Resume Improvements")

            for item in result["bullet_rewrites"]:

                with st.expander("View Suggested Rewrite"):

                    st.write("**Before:**")
                    st.write(item["original"])

                    st.write("**After:**")
                    st.write(item["improved"])

            # DOWNLOAD REPORT
            st.divider()

            st.subheader("📥 Download Analysis Report")

            report = json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )

            st.download_button(
                label="⬇️ Download JSON Report",
                data=report,
                file_name="resume_analysis.json",
                mime="application/json"
            )

        except Exception as error:

            st.error(f"Analysis failed: {error}")

            st.info(
                "Check your internet connection, Gemini API key, "
                "API quota and uploaded file."
            )

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "AI Resume Analyzer | Python + Streamlit + Google Gemini AI"
)

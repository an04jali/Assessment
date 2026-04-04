import pandas as pd
import re
from sentence_transformers import SentenceTransformer, util

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load dataset
data = pd.read_csv("candidates.csv")


# ─────────────────────────────────────────────
# GITHUB SCORING
# ─────────────────────────────────────────────
def score_github(github_url):
    """
    Score GitHub URL quality.
    Profile link = weak signal, direct repo = strong signal.
    """
    github_url = str(github_url).strip()

    if not github_url or github_url.lower() == "none" or "github.com" not in github_url:
        return -10

    match = re.search(r'github\.com/([a-zA-Z0-9_-]+)', github_url)
    if not match:
        return -5

    # Count slashes to detect profile vs repo link
    # github.com/username        → 3 slashes = just a profile
    # github.com/username/repo   → 4 slashes = specific repo
    slash_count = github_url.count('/')
    if slash_count >= 4:
        return 15   # Direct repo link — strongest signal
    elif slash_count == 3:
        return 5    # Profile exists but no repo shown
    else:
        return -5


# ─────────────────────────────────────────────
# AI DETECTION
# ─────────────────────────────────────────────
def detect_ai(answer):
    """
    Multi-signal AI detection. Returns (score 0–1, flag string).
    Higher score = more likely AI-generated.
    """
    text = answer.lower().strip()
    signals = 0
    total_checks = 5

    # --- Signal 1: AI buzzword / stock phrases ---
    ai_phrases = [
        "in today's rapidly evolving",
        "i'd be happy to help",
        "comprehensive solution",
        "leveraging modern technologies",
        "robust and scalable",
        "in conclusion",
        "it is worth noting",
        "dive into",
        "unleash the power",
        "game-changing",
        "end-to-end solution",
        "seamlessly integrates",
        "best practices",
        "cutting-edge",
        "state-of-the-art",
        "streamline the process",
        "optimize the workflow",
        "ensure seamless",
        "furthermore",
        "in summary",
        "to summarize",
    ]
    phrase_hits = sum(1 for p in ai_phrases if p in text)
    if phrase_hits >= 2:
        signals += 1

    # --- Signal 2: Sentence length uniformity (burstiness check) ---
    # Human writing varies a lot; AI writing is uniform
    sentences = [s.strip() for s in re.split(r'[.!?]', answer) if len(s.strip()) > 5]
    if len(sentences) >= 3:
        lengths = [len(s.split()) for s in sentences]
        variance = pd.Series(lengths).std()
        if variance < 4.0:   # Very uniform sentence lengths → AI suspect
            signals += 1

    # --- Signal 3: Lack of personal, first-hand language ---
    personal_markers = [
        "i tried", "i built", "i found", "i noticed",
        "i tested", "my approach", "i ran", "i got",
        "i broke", "it failed", "error", "i realized",
        "i discovered", "i used", "i wrote"
    ]
    personal_count = sum(1 for p in personal_markers if p in text)
    if personal_count == 0:
        signals += 1

    # --- Signal 4: No concrete specifics (numbers, tools, errors) ---
    has_specifics = bool(re.search(
        r'\d+|error|failed|broke|traceback|status\s*code|import|def |github\.com|selenium|requests|scrapy|captcha',
        text
    ))
    if not has_specifics:
        signals += 1

    # --- Signal 5: Semantic similarity to a known AI-style response ---
    ai_template = (
        "This problem can be solved using a scalable architecture. "
        "I would leverage modern technologies to build a comprehensive, "
        "robust solution that seamlessly integrates all components."
    )
    emb_answer = model.encode(answer, convert_to_tensor=True)
    emb_template = model.encode(ai_template, convert_to_tensor=True)
    similarity = util.cos_sim(emb_answer, emb_template).item()
    if similarity > 0.55:
        signals += 1

    ai_score = round(signals / total_checks, 2)
    flag = "AI Suspected" if ai_score >= 0.4 else "Human"

    return ai_score, flag, similarity


# ─────────────────────────────────────────────
# CANDIDATE SCORING
# ─────────────────────────────────────────────
def score_candidate(row):
    """
    Score a candidate on skills, GitHub quality, and answer quality.
    Returns integer score.
    """
    score = 0

    skills = str(row['skills']).lower()
    answer = str(row['answer']).lower()
    github_url = str(row['github'])

    # --- Skills ---
    high_value_skills = ["python", "ml", "machine learning", "nlp", "docker", "fastapi", "langchain"]
    mid_value_skills = ["sql", "javascript", "node", "react", "aws", "gcp"]
    low_value_skills = ["html", "css", "excel", "powerpoint"]

    for skill in high_value_skills:
        if skill in skills:
            score += 10

    for skill in mid_value_skills:
        if skill in skills:
            score += 5

    for skill in low_value_skills:
        if skill in skills:
            score += 2

    # --- GitHub ---
    score += score_github(github_url)

    # --- Answer quality ---
    word_count = len(answer.split())
    if word_count > 100:
        score += 15
    elif word_count > 50:
        score += 10
    elif word_count > 20:
        score += 3
    else:
        score -= 5

    # --- Specificity bonus: mentions real tools or errors ---
    specifics = ["selenium", "scrapy", "requests", "captcha", "403", "playwright",
                 "beautifulsoup", "api", "token", "cookie", "header", "json"]
    specific_hits = sum(1 for s in specifics if s in answer)
    score += specific_hits * 3   # Reward each specific mention

    # --- AI phrase penalty ---
    ai_phrases = [
        "in today's rapidly evolving", "comprehensive solution",
        "leveraging modern technologies", "robust and scalable",
        "best practices", "cutting-edge", "seamlessly integrates"
    ]
    for phrase in ai_phrases:
        if phrase in answer:
            score -= 5

    return score


# ─────────────────────────────────────────────
# TIER CLASSIFICATION
# ─────────────────────────────────────────────
def classify_tier(score, flag):
    """
    Tier based on score AND AI detection.
    AI-suspected candidates are capped at Review regardless of score.
    """
    if flag == "AI Suspected":
        return "Review (AI Flag)"

    if score >= 30:
        return "Fast-Track"
    elif score >= 15:
        return "Review"
    else:
        return "Reject"


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────
results = []

for _, row in data.iterrows():
    score = score_candidate(row)
    ai_score, flag, similarity = detect_ai(str(row['answer']))
    tier = classify_tier(score, flag)

    results.append({
        "name": row['name'],
        "score": score,
        "ai_score": ai_score,
        "cosine_similarity": round(similarity, 3),
        "flag": flag,
        "tier": tier
    })

df = pd.DataFrame(results)
df = df.sort_values(by="score", ascending=False)

df.to_csv("output.csv", index=False)

print("=" * 50)
print("CANDIDATE SCORING COMPLETE")
print("=" * 50)
print(df.to_string(index=False))
print(f"\nResults saved to output.csv")
print(f"\nSummary:")
print(f"  Fast-Track : {len(df[df['tier'] == 'Fast-Track'])}")
print(f"  Review     : {len(df[df['tier'].str.startswith('Review')])}")
print(f"  Reject     : {len(df[df['tier'] == 'Reject'])}")
print(f"  AI Flagged : {len(df[df['flag'] == 'AI Suspected'])}")
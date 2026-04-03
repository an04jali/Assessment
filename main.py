import pandas as pd
from sentence_transformers import SentenceTransformer, util

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load dataset
data = pd.read_csv("candidates.csv")

def score_candidate(row):
    score = 0

    skills = str(row['skills']).lower()
    github = str(row['github'])
    answer = str(row['answer']).lower()

    # Skill check
    if "python" in skills:
        score += 10
    if "ml" in skills:
        score += 10

    # ✅ Improved GitHub quality check
    if "github.com" in github:
        if len(github) > 20:
            score += 10
        else:
            score -= 5
    else:
        score -= 10

    # Answer quality
    if len(answer.split()) > 50:
        score += 10
    else:
        score -= 5

    # ✅ AI-style phrase penalty
    ai_phrases = [
        "in today's rapidly evolving",
        "i'd be happy to help",
        "comprehensive solution",
        "leveraging modern technologies"
    ]

    for phrase in ai_phrases:
        if phrase in answer:
            score -= 5

    return score


def detect_ai(answer, question):
    # Simulated AI response
    ai_response = "This problem can be solved using a scalable architecture with automation..."

    emb1 = model.encode(answer, convert_to_tensor=True)
    emb2 = model.encode(ai_response, convert_to_tensor=True)

    similarity = util.cos_sim(emb1, emb2).item()

    return similarity


results = []

for _, row in data.iterrows():
    score = score_candidate(row)
    similarity = detect_ai(row['answer'], row['question'])

    # AI flag
    flag = "AI Suspected" if similarity > 0.7 else "Human"

    # ✅ Tier classification (NEW)
    tier = "Reject"
    if score >= 20:
        tier = "Fast-Track"
    elif score >= 10:
        tier = "Review"

    results.append({
        "name": row['name'],
        "score": score,
        "similarity": similarity,
        "flag": flag,
        "tier": tier
    })


df = pd.DataFrame(results)
df = df.sort_values(by="score", ascending=False)

df.to_csv("output.csv", index=False)

print("Processing complete. Check output.csv")
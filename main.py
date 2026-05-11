import math

SKILL_ALIASES = {      "python": "python",     "pyhton": "python",     "java": "java",      "javascript": "javascript",     "javascrpit": "javascript",     "js": "javascript",      "typescript": "typescript",     "typescrpit": "typescript",      "c++": "cpp",     "cpp": "cpp",     "r": "r",     "kotlin": "kotlin",    "machinelearning": "machine_learning",     "machine learning": "machine_learning",     "ml": "machine_learning",     "sklearn": "machine_learning",      "deeplearning": "deep_learning",     "deep learning": "deep_learning",     "deep-learning": "deep_learning",      "tensorflow": "tensorflow",     "pytorch": "pytorch",     "keras": "keras",      "nlp": "nlp",     "bert": "bert",     "xgboost": "xgboost",      "feature engineering": "feature_engineering",      "statistics": "statistics",     "stats": "statistics",      "regression": "regression",     "clustering": "clustering",      "data-viz": "data_visualization",     "data visualization": "data_visualization",     "data viz": "data_visualization",     "matplotlib": "data_visualization",     "tableau": "data_visualization",     "power-bi": "data_visualization",   "power bi": "data_visualization",     "powerbi": "data_visualization",      "pandas": "pandas",     "numpy": "numpy",        "react": "react",     "reacts": "react",     "reactjs": "react",      "vue": "vue",     "vue.js": "vue",     "vuejs": "vue",      "redux": "redux",     "tailwind": "tailwind",      "html/css": "html_css",     "html css": "html_css",     "html": "html_css",     "css": "html_css",      "jest": "jest",     "graphql": "graphql",         "node.js": "nodejs",     "nodejs": "nodejs",     "node js": "nodejs",      "flask": "flask",      "spring boot": "spring_boot",     "springboot": "spring_boot",      "rest api": "rest_api",     "rest": "rest_api",     "restapi": "rest_api",      "microservices": "microservices",        "sql": "sql",     "mysql": "mysql",     "mysq": "mysql",      "postgresql": "postgresql",     "postgres": "postgresql",      "mongodb": "mongodb",     "redis": "redis",         "docker": "docker",      "kubernetes": "kubernetes",     "kubernates": "kubernetes",     "k8s": "kubernetes",      "ci/cd": "ci_cd",     "cicd": "ci_cd",     "ci cd": "ci_cd",      "aws": "aws",     "android": "android",     "firebase": "firebase",       "algorithms": "algorithms",     "algoritms": "algorithms",      "data structure": "data_structures",     "data structures": "data_structures",      "competitive programming": "competitive_programming",    "ui/ux": "ui_ux",     "ui ux": "ui_ux",     "figma": "figma", } 
RESUMES = [
    {"id": "01", "name": "Arjun Sharma",    "raw": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair",      "raw": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta",     "raw": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel",     "raw": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh",    "raw": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "raw": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta",     "raw": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao",     "raw": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar",    "raw": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer",      "raw": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

JDS = [
    {
        "id": "JD1", "company": "Kakao (Seoul)", "role": "ML Engineer",
        "required": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
        "preferred": "NLP, BERT, Feature Engineering, Statistics"
    },
    {
        "id": "JD2", "company": "Naver (Seongnam)", "role": "Backend Engineer",
        "required": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
        "preferred": "REST API, CI/CD, Redis"
    },
    {
        "id": "JD3", "company": "Line (Seoul)", "role": "Frontend Engineer",
        "required": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
        "preferred": "Node.js, GraphQL, Redux, Jest, AWS"
    },
]

def normalize_skills(raw_string):
    tokens = [t.strip().lower() for t in raw_string.split(",")]
    sorted_keys = sorted(SKILL_ALIASES.keys(), key=lambda k: -len(k))
    canonical_skills = []
    seen = set()
    for token in tokens:
        matched = None
        for alias_key in sorted_keys:
            if token == alias_key:
                matched = SKILL_ALIASES[alias_key]
                break
            if " " in alias_key and alias_key in token:
                matched = SKILL_ALIASES[alias_key]
                break
        if matched is None:
            continue
        if matched not in seen:
            seen.add(matched)
            canonical_skills.append(matched)
    return canonical_skills

def normalize_jd(jd):
    combined = jd["required"] + ", " + jd["preferred"]
    return set(normalize_skills(combined))

normalized_resumes = [
    {"id": r["id"], "name": r["name"], "skills": normalize_skills(r["raw"])}
    for r in RESUMES
]

vocab_set = set()
for r in normalized_resumes:
    for skill in r["skills"]:
        vocab_set.add(skill)
VOCAB = sorted(vocab_set)

N_DOCS = 10

df = {skill: 0 for skill in VOCAB}
for r in normalized_resumes:
    for skill in r["skills"]:
        df[skill] += 1

def build_tfidf_vector(skills):
    N = len(skills)
    tf = 1 / N
    vector = []
    for skill in VOCAB:
        if skill in skills:
            idf = math.log(N_DOCS / df[skill])
            vector.append(tf * idf)
        else:
            vector.append(0.0)
    return vector

tfidf_vectors = [build_tfidf_vector(r["skills"]) for r in normalized_resumes]

def build_jd_vector(jd):
    jd_skills = normalize_jd(jd)
    return [1 if skill in jd_skills else 0 for skill in VOCAB]

jd_vectors = [build_jd_vector(jd) for jd in JDS]

def cosine_similarity(A, B):
    dot = sum(a * b for a, b in zip(A, B))
    norm_a = math.sqrt(sum(a * a for a in A))
    norm_b = math.sqrt(sum(b * b for b in B))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

print("  RESUME MATCHING ENGINE — FINAL RESULTS")

for i, jd in enumerate(JDS):
    jd_vec = jd_vectors[i]
    scores = []
    for j, resume in enumerate(normalized_resumes):
        sim = cosine_similarity(tfidf_vectors[j], jd_vec)
        scores.append((resume["name"], sim))


    scores.sort(key=lambda x: (-round(x[1], 2), x[0]))
    top3 = scores[:3]

    print(f"\n{jd['id']} — {jd['company']} ({jd['role']})")
    result = ", ".join(f"{name}({score:.2f})" for name, score in top3)
    print(result)


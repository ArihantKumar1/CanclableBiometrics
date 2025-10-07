# -*- coding: utf-8 -*-
"""
Cancelable Biometrics + Blockchain Demo
Streamlit Interactive Version
Enhanced UI and Descriptions
"""

# -------------------- IMPORTS --------------------
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import umap
import cv2
import os, json, time, hashlib, hmac
from dataclasses import dataclass
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

# -------------------- PAGE CONFIG & STYLING --------------------
st.set_page_config(page_title="Cancelable Biometrics Demo", layout="wide", initial_sidebar_state="expanded")

# Inject CSS for background and aesthetics
st.markdown(
    """
    <style>
    /* Background gradient */
    .stApp {
        background: linear-gradient(to right, #f0f2f6, #d9e4f5);
    }
    /* Sidebar style */
    .css-1d391kg {
        background-color: #f7f9fc;
    }
    /* Headings */
    h1, h2, h3 {
        color: #1b2b52;
    }
    /* Description text */
    .stText {
        font-size: 16px;
        color: #1b2b52;
    }
    </style>
    """, unsafe_allow_html=True
)

# -------------------- DATASET & EMBEDDINGS --------------------
st.sidebar.title("Cancelable Biometrics Demo")
section = st.sidebar.selectbox("Choose Section:", [
    "Home", 
    "Dataset & Embeddings", 
    "Cancelable Templates", 
    "Classifier & Metrics", 
    "Blockchain Demo", 
    "Visualizations"
])

@st.cache_data
def load_dataset():
    from kaggle.api.kaggle_api_extended import KaggleApi

    # Initialize Kaggle API
    api = KaggleApi()
    api.authenticate()  # Make sure ~/.kaggle/kaggle.json exists

    # Dataset folder
    dataset_path = os.path.join("dataset", "att-database-of-faces")
    if not os.path.exists(dataset_path):
        os.makedirs("dataset", exist_ok=True)
        api.dataset_download_files('kasikrit/att-database-of-faces', path='dataset', unzip=True)

    subjects = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    subjects = sorted(subjects)

    IMG_SIZE = (64, 64)
    def extract_embedding(img_path):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        return (img.astype(np.float32)/255.0).flatten()

    embeddings = []
    labels = []
    paths = []

    for i, subj in enumerate(subjects):
        subj_dir = os.path.join(dataset_path, subj)
        files = sorted([f for f in os.listdir(subj_dir) if f.lower().endswith(('.pgm','.png','.jpg','.jpeg'))])
        for f in files:
            p = os.path.join(subj_dir, f)
            emb = extract_embedding(p)
            embeddings.append(emb)
            labels.append(i)
            paths.append(p)

    embeddings = np.array(embeddings)
    labels = np.array(labels)
    paths = np.array(paths)
    return dataset_path, subjects, embeddings, labels, paths, IMG_SIZE

path, subjects, embeddings, labels, paths, IMG_SIZE = load_dataset()

# -------------------- HOME SECTION --------------------
if section == "Home":
    st.title("✨ Cancelable Biometrics using Blockchain ✨")
    st.markdown("""
    This interactive demo allows you to explore:
    1. **Generation of Cancelable Biometric Templates** – Secure transformation of raw biometric embeddings to protect privacy.
    2. **Face Embeddings Extraction** – Convert face images to numerical feature vectors for analysis.
    3. **Machine Learning Classification** – Train and evaluate models for subject identification.
    4. **Blockchain-based Registration & Verification** – Immutable and verifiable record of registered users.
    5. **Visualizations** – PCA, UMAP, and histogram analysis of embeddings, along with blockchain timelines.
    """)
    st.markdown("Use the sidebar to navigate through different sections of the demo.")

# -------------------- DATASET & EMBEDDINGS SECTION --------------------
if section == "Dataset & Embeddings":
    st.header("Dataset & Embeddings")
    st.markdown("This section displays the dataset overview, sample images, and the shape of extracted embeddings.")
    st.write(f"Number of subjects: **{len(subjects)}**")
    
    st.subheader("Random Sample Images")
    sample_idx = np.random.choice(len(paths), size=8, replace=False)
    cols = st.columns(8)
    for i, idx in enumerate(sample_idx):
        img = cv2.imread(paths[idx], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64,64))
        cols[i].image(img, use_container_width=True, caption=f"Subject {labels[idx]}")
    
    st.markdown(f"**Embeddings shape:** `{embeddings.shape}` — each image is flattened into a vector of length {embeddings.shape[1]}.")

# -------------------- CANCELABLE TEMPLATES --------------------
key_versions = {1: os.urandom(32)}
current_key_version = 1

def rotate_master_key():
    global current_key_version
    current_key_version += 1
    key_versions[current_key_version] = os.urandom(32)
    return current_key_version

def expand_bytes(seed_bytes: bytes, length: int) -> bytes:
    out = b""
    counter = 0
    while len(out) < length:
        counter_bytes = counter.to_bytes(4, 'big')
        out += hashlib.sha256(seed_bytes + counter_bytes).digest()
        counter += 1
    return out[:length]

def cancelable_template_bytes(embedding: np.ndarray, user_id: int, key_version: int = current_key_version) -> bytes:
    emb_uint8 = (np.round(embedding*255).astype(np.uint8))
    key = key_versions[key_version]
    seed = hmac.new(key, str(user_id).encode(), hashlib.sha256).digest()
    rnd_bytes = expand_bytes(seed, len(emb_uint8))
    rnd_arr = np.frombuffer(rnd_bytes, dtype=np.uint8)
    xored = np.bitwise_xor(emb_uint8, rnd_arr)
    return xored.tobytes()

def cancelable_template_vector(embedding: np.ndarray, user_id: int, key_version: int = current_key_version) -> np.ndarray:
    b = cancelable_template_bytes(embedding, user_id, key_version)
    arr = np.frombuffer(b, dtype=np.uint8).astype(np.float32)/255.0
    return arr

@st.cache_data
def generate_cancelable_templates(embeddings, labels):
    template_vectors = []
    template_hashes = []
    template_key_versions = []
    for i, emb in enumerate(embeddings):
        uid = int(labels[i])
        vec = cancelable_template_vector(emb, uid, key_version=current_key_version)
        template_vectors.append(vec)
        th = hashlib.sha256(cancelable_template_bytes(emb, uid, key_version=current_key_version)).hexdigest()
        template_hashes.append(th)
        template_key_versions.append(current_key_version)
    return np.array(template_vectors), np.array(template_hashes)

if section == "Cancelable Templates":
    st.header("Cancelable Templates")
    st.markdown("Cancelable templates are privacy-preserving transformations of biometric embeddings. Even if leaked, they cannot be reversed to the original biometric data.")
    if st.button("Generate Cancelable Templates"):
        template_vectors, template_hashes = generate_cancelable_templates(embeddings, labels)
        st.success("✅ Cancelable templates generated!")
        st.subheader("Original vs Cancelable Samples")
        cols = st.columns(8)
        for i, idx in enumerate(np.random.choice(len(embeddings), 8, replace=False)):
            orig_img = embeddings[idx].reshape(IMG_SIZE)
            can_img = template_vectors[idx].reshape(IMG_SIZE)
            cols[i].image(orig_img, caption=f"Orig {labels[idx]}")
            cols[i].image(can_img, caption=f"Cancelable {labels[idx]}")

# -------------------- CLASSIFIER & METRICS --------------------
if section == "Classifier & Metrics":
    st.header("Classifier & Metrics")
    st.markdown("Train a linear SVM classifier on the cancelable templates and evaluate its performance.")
    
    if 'template_vectors' not in st.session_state or 'template_hashes' not in st.session_state:
        st.session_state['template_vectors'], st.session_state['template_hashes'] = generate_cancelable_templates(embeddings, labels)
    
    template_vectors = st.session_state['template_vectors']
    template_hashes = st.session_state['template_hashes']
    
    if st.button("Train & Evaluate Classifier"):
        pca = PCA(n_components=128, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(template_vectors, labels, test_size=0.25, stratify=labels, random_state=42)
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca  = pca.transform(X_test)
        scaler = StandardScaler().fit(X_train_pca)
        X_train_scaled = scaler.transform(X_train_pca)
        X_test_scaled  = scaler.transform(X_test_pca)
        clf = SVC(kernel='linear', probability=True, random_state=42)
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        st.write(f"**Accuracy:** {acc:.3f}")
        df_metrics = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
        st.dataframe(df_metrics)

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='viridis', ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

# -------------------- BLOCKCHAIN DEMO --------------------
@dataclass
class Block:
    index: int
    timestamp: float
    data: dict
    previous_hash: str
    hash: str
    def to_dict(self):
        return {"index": self.index, "timestamp": self.timestamp, "data": self.data, "previous_hash": self.previous_hash, "hash": self.hash}

class DemoBlockchain:
    def __init__(self):
        self.chain = []
        self.create_genesis()
    def create_genesis(self):
        gdata = {"action": "genesis", "note": "Demo chain"}
        ghash = hashlib.sha256(json.dumps(gdata).encode()).hexdigest()
        self.chain = [Block(0, time.time(), gdata, "0", ghash)]
    def add(self, data):
        prev = self.chain[-1]
        idx = len(self.chain)
        raw = f"{idx}{time.time()}{data}{prev.hash}".encode()
        h = hashlib.sha256(raw).hexdigest()
        b = Block(idx, time.time(), data, prev.hash, h)
        self.chain.append(b)
        return b
    def to_list(self):
        return [b.to_dict() for b in self.chain]

if 'bc' not in st.session_state:
    st.session_state.bc = DemoBlockchain()
if 'user_registry' not in st.session_state:
    st.session_state.user_registry = {}
if 'template_vectors' not in st.session_state:
    st.session_state.template_vectors, st.session_state.template_hashes = generate_cancelable_templates(embeddings, labels)

bc = st.session_state.bc
user_registry = st.session_state.user_registry
template_vectors = st.session_state.template_vectors
template_hashes = st.session_state.template_hashes

def verify_sample(sample_embedding: np.ndarray, claimed_uid: int):
    rec = user_registry.get(claimed_uid)
    if rec is None:
        return False, 0.0, None, None
    kv = rec["key_version"]
    computed_bytes = cancelable_template_bytes(sample_embedding, claimed_uid, key_version=kv)
    computed_hash = hashlib.sha256(computed_bytes).hexdigest()
    stored_hash = rec["template_hash"]
    match = hmac.compare_digest(computed_hash, stored_hash)
    idx_reg = np.where(labels == claimed_uid)[0][0]
    vec_registered = template_vectors[idx_reg]
    vec_probe = cancelable_template_vector(sample_embedding, claimed_uid, key_version=kv)
    sim = float(np.dot(vec_registered, vec_probe) / ((np.linalg.norm(vec_registered)+1e-8)*(np.linalg.norm(vec_probe)+1e-8)))
    return match, sim, stored_hash, computed_hash

if section == "Blockchain Demo":
    st.header("Blockchain Demo")
    st.markdown("Register users and verify biometric samples. Blockchain ensures tamper-proof records of registrations and key versions.")
    
    new_uid = st.number_input("Enter user ID to register:", min_value=0, max_value=len(subjects)-1, step=1)
    if st.button("Register User"):
        if new_uid in user_registry:
            st.warning(f"User {new_uid} is already registered!")
        else:
            blk = bc.add({"action":"register","user_id":int(new_uid),"template_hash":template_hashes[new_uid],"key_version":current_key_version})
            user_registry[new_uid] = {"template_hash": template_hashes[new_uid], "key_version": current_key_version, "block_index": blk.index}
            st.success(f"User {new_uid} registered on blockchain (Block {blk.index})")
    
    verify_uid = st.number_input("Enter user ID to verify:", min_value=0, max_value=len(subjects)-1, step=1, key="verify_uid")
    if st.button("Verify Sample"):
        match, sim, stored_hash, computed_hash = verify_sample(embeddings[verify_uid], verify_uid)
        if stored_hash is None:
            st.error(f"User {verify_uid} is not registered!")
        else:
            st.success(f"Verification result for User {verify_uid}:")
            st.write(f"**Match:** {match}")
            st.write(f"**Similarity:** {sim:.4f}")
            st.write(f"**Stored Hash:** {stored_hash}")
            st.write(f"**Computed Hash:** {computed_hash}")
    
    st.subheader("Blockchain Summary")
    df_chain_display = pd.DataFrame(bc.to_list())
    df_chain_display['timestamp_dt'] = pd.to_datetime(df_chain_display['timestamp'], unit='s')
    st.dataframe(df_chain_display)

# -------------------- VISUALIZATIONS --------------------
if section == "Visualizations":
    st.header("Visualizations")
    st.markdown("Visual exploration of cancelable templates using PCA, UMAP, and intra/inter-class distances. Interactive blockchain timeline included.")

    template_vectors, template_hashes = generate_cancelable_templates(embeddings, labels)

    st.subheader("PCA 2D of Cancelable Templates")
    pca2 = PCA(n_components=2, random_state=42)
    tv_2d = pca2.fit_transform(template_vectors)
    fig, ax = plt.subplots()
    scatter = ax.scatter(tv_2d[:,0], tv_2d[:,1], c=labels, cmap='tab20', s=10)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("PCA 2D Projection")
    st.pyplot(fig)

    st.subheader("UMAP of Cancelable Templates")
    um = umap.UMAP(n_neighbors=12, min_dist=0.1, random_state=42)
    um_emb = um.fit_transform(template_vectors)
    fig, ax = plt.subplots()
    ax.scatter(um_emb[:,0], um_emb[:,1], c=labels, cmap='tab20', s=10)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2"); ax.set_title("UMAP Projection")
    st.pyplot(fig)

    st.subheader("Histogram of Embedding Distances")
    distances = cdist(template_vectors, template_vectors, metric='euclidean')
    intra = distances[labels[:,None] == labels[None,:]]
    inter = distances[labels[:,None] != labels[None,:]]
    fig, ax = plt.subplots()
    sns.histplot(intra, color='green', label='Intra-class', bins=50, kde=True, ax=ax)
    sns.histplot(inter, color='red', label='Inter-class', bins=50, kde=True, ax=ax)
    ax.set_xlabel("Euclidean Distance"); ax.set_ylabel("Frequency")
    ax.legend()
    st.pyplot(fig)

# ---------------- Interactive Blockchain Timeline ----------------
st.subheader("Interactive Blockchain Timeline")
df_chain = pd.DataFrame(bc.to_list())
df_chain['timestamp_dt'] = pd.to_datetime(df_chain['timestamp'], unit='s')

# Extract 'action' from the nested 'data' dictionary
df_chain['action'] = df_chain['data'].apply(lambda x: x.get('action', 'unknown'))

# Plot using Plotly Express
fig = px.scatter(
    df_chain,
    x='timestamp_dt',
    y='index',
    color='action',          # now it's a proper column
    hover_data=['hash'],
    title="Blockchain Event Timeline",
    labels={'timestamp_dt':'Timestamp', 'index':'Block Index'}
)
st.plotly_chart(fig)


from __future__ import annotations

import io
import pandas as pd
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# GTSRB class names (43 classes)
GTSRB_CLASS_NAMES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
}

# Class categories for filtering
CLASS_CATEGORIES = {
    "Speed Limits": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    "Prohibitory": [9, 10, 15, 16, 17],
    "Warning": [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    "Mandatory": [33, 34, 35, 36, 37, 38, 39, 40],
    "Priority": [12, 13, 14],
    "End of Restriction": [6, 32, 41, 42],
}

# Project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).parent.parent

DEFAULT_MODELS_DIR = PROJECT_ROOT / "outputs/models"
DEFAULT_META_DIR = PROJECT_ROOT / "data/Meta"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs/figures"
DEFAULT_TEST_DIR = PROJECT_ROOT / "data/Test"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_IMAGE_SIZE = 64


def load_image_safe(img_path: Path):
    """Load image safely using PIL."""
    if img_path.exists():
        return Image.open(img_path)
    return None


@st.cache_resource
def load_model(model_path: Path):
    """Load a Keras model from path."""
    if not model_path.exists():
        raise FileNotFoundError(f"Khong tim thay model: {model_path}")
    return tf.keras.models.load_model(model_path)


def get_available_models(models_dir: Path) -> dict[str, Path]:
    """Get available .keras model files."""
    if not models_dir.exists():
        return {}
    models = {}
    for f in models_dir.glob("*.keras"):
        name = f.stem.replace("_model", "").upper()
        models[name] = f
    return models


def preprocess_uploaded_image(image: Image.Image, image_size: int) -> np.ndarray:
    """Preprocess image for model prediction."""
    image = image.convert("RGB")
    image = image.resize((image_size, image_size))
    image_array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def plot_top_predictions(probabilities: np.ndarray, class_names: dict[int, str], top_k: int = 5):
    """Plot top predictions as bar chart."""
    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    top_scores = probabilities[top_indices]
    top_labels = [f"{idx}: {class_names.get(idx, str(idx))[:25]}" for idx in top_indices]

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#28a745" if i == 0 else "#2E86AB" for i in range(top_k)]
    bars = ax.barh(top_labels[::-1], top_scores[::-1], color=colors[::-1])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Probability")
    ax.set_title(f"Top {top_k} Predictions")
    for bar, score in zip(bars, top_scores[::-1]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{score:.2%}", va="center", fontsize=10)
    plt.tight_layout()
    return fig


def plot_probability_distribution(probabilities: np.ndarray):
    """Plot full probability distribution."""
    fig, ax = plt.subplots(figsize=(14, 4))
    colors = ["#28a745" if p == max(probabilities) else "#dee2e6" for p in probabilities]
    ax.bar(range(len(probabilities)), probabilities, color=colors)
    ax.set_xlabel("Class ID")
    ax.set_ylabel("Probability")
    ax.set_title("Probability Distribution Across All Classes")
    ax.set_xticks(range(0, 43, 2))
    plt.tight_layout()
    return fig


def plot_radar_chart(probabilities: np.ndarray):
    """Plot radar chart for category probabilities."""
    categories = list(CLASS_CATEGORIES.keys())
    cat_probs = []
    for cat, class_ids in CLASS_CATEGORIES.items():
        cat_probs.append(sum(probabilities[i] for i in class_ids if i < len(probabilities)))

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    cat_probs_plot = cat_probs + [cat_probs[0]]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, cat_probs_plot, 'o-', linewidth=2, color='#2E86AB')
    ax.fill(angles, cat_probs_plot, alpha=0.25, color='#2E86AB')
    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    ax.set_title("Category Probability Distribution")
    return fig


def show_class_gallery(meta_dir: Path, num_cols: int = 7, category_filter: str = "All"):
    """Display gallery of all traffic sign classes."""
    if category_filter == "All":
        class_ids = list(range(43))
    else:
        class_ids = CLASS_CATEGORIES.get(category_filter, list(range(43)))

    for row_start in range(0, len(class_ids), num_cols):
        cols = st.columns(num_cols)
        for i, col in enumerate(cols):
            idx = row_start + i
            if idx >= len(class_ids):
                break
            class_id = class_ids[idx]
            img_path = meta_dir / f"{class_id}.png"
            with col:
                img = load_image_safe(img_path)
                if img:
                    st.image(img, width=80)
                st.caption(f"**{class_id}**: {GTSRB_CLASS_NAMES.get(class_id, '')[:15]}...")


def show_model_comparison():
    """Show model comparison charts."""
    st.subheader("📊 Model Performance Comparison")

    figures_dir = DEFAULT_FIGURES_DIR

    # Try to load results CSV
    results_path = DEFAULT_RESULTS_DIR / "results" / "all_results.csv"
    if results_path.exists():
        df = pd.read_csv(results_path)

        # Sort by accuracy
        df_sorted = df.sort_values("Accuracy", ascending=True)

        col1, col2 = st.columns(2)

        with col1:
            # Accuracy comparison
            fig1, ax1 = plt.subplots(figsize=(8, 5))
            colors = ["#28a745" if acc == df_sorted["Accuracy"].max() else "#2E86AB" for acc in df_sorted["Accuracy"]]
            bars = ax1.barh(df_sorted["Model"], df_sorted["Accuracy"], color=colors)
            ax1.set_xlim(0, 1.0)
            ax1.set_xlabel("Accuracy")
            ax1.set_title("Model Accuracy Comparison")
            for bar, acc in zip(bars, df_sorted["Accuracy"]):
                ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                        f"{acc:.2%}", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig1)

        with col2:
            # F1-Score comparison
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            df_sorted_f1 = df.sort_values("F1-Score", ascending=True)
            colors = ["#28a745" if f1 == df_sorted_f1["F1-Score"].max() else "#ff6b6b" for f1 in df_sorted_f1["F1-Score"]]
            bars = ax2.barh(df_sorted_f1["Model"], df_sorted_f1["F1-Score"], color=colors)
            ax2.set_xlim(0, 1.0)
            ax2.set_xlabel("F1-Score")
            ax2.set_title("Model F1-Score Comparison")
            for bar, f1 in zip(bars, df_sorted_f1["F1-Score"]):
                ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                        f"{f1:.2%}", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig2)

        # Training time comparison
        col3, col4 = st.columns(2)

        with col3:
            fig3, ax3 = plt.subplots(figsize=(8, 5))
            df_sorted_time = df.sort_values("Train Time (s)", ascending=False)
            ax3.barh(df_sorted_time["Model"], df_sorted_time["Train Time (s)"], color="#ffc107")
            ax3.set_xlabel("Training Time (seconds)")
            ax3.set_title("Model Training Time")
            for i, (model, time) in enumerate(zip(df_sorted_time["Model"], df_sorted_time["Train Time (s)"])):
                ax3.text(time + 2, i, f"{time:.1f}s", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig3)

        with col4:
            # Precision vs Recall scatter
            fig4, ax4 = plt.subplots(figsize=(8, 5))
            scatter = ax4.scatter(df["Precision"], df["Recall"], s=200, c=df["Accuracy"],
                                 cmap="RdYlGn", edgecolors="black", linewidth=2)
            for i, model in enumerate(df["Model"]):
                ax4.annotate(model, (df["Precision"].iloc[i], df["Recall"].iloc[i]),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)
            ax4.set_xlabel("Precision")
            ax4.set_ylabel("Recall")
            ax4.set_title("Precision vs Recall (color = Accuracy)")
            ax4.set_xlim(0, 1.05)
            ax4.set_ylim(0, 1.05)
            plt.colorbar(scatter, label="Accuracy")
            plt.tight_layout()
            st.pyplot(fig4)

        # Show metrics table
        st.subheader("📋 Detailed Metrics")
        styled_df = df.copy()
        styled_df["Accuracy"] = styled_df["Accuracy"].apply(lambda x: f"{x:.2%}")
        styled_df["Precision"] = styled_df["Precision"].apply(lambda x: f"{x:.2%}")
        styled_df["Recall"] = styled_df["Recall"].apply(lambda x: f"{x:.2%}")
        styled_df["F1-Score"] = styled_df["F1-Score"].apply(lambda x: f"{x:.2%}")
        styled_df["Train Time (s)"] = styled_df["Train Time (s)"].apply(lambda x: f"{x:.2f}s")
        st.dataframe(styled_df, use_container_width=False)

        # Best model recommendation
        best_acc_model = df.loc[df["Accuracy"].idxmax(), "Model"]
        best_f1_model = df.loc[df["F1-Score"].idxmax(), "Model"]
        fastest_model = df.loc[df["Train Time (s)"].idxmin(), "Model"]

        st.subheader("🏆 Recommendations")
        rec_cols = st.columns(3)
        with rec_cols[0]:
            st.info(f"**Best Accuracy:** {best_acc_model}")
        with rec_cols[1]:
            st.info(f"**Best F1-Score:** {best_f1_model}")
        with rec_cols[2]:
            st.info(f"**Fastest Training:** {fastest_model}")

    # Show saved figures if available
    comparison_imgs = [
        ("Deep Learning Comparison", figures_dir / "deep_learning_comparison.png"),
        ("All Models Comparison", figures_dir / "all_models_comparison.png"),
        ("HOG + ML Comparison", figures_dir / "hog_ml_comparison.png"),
        ("Confusion Matrix", figures_dir / "confusion_matrix_hog.png"),
    ]

    available_imgs = [(name, path) for name, path in comparison_imgs if path.exists()]
    if available_imgs:
        st.subheader("📈 Training Visualizations")
        for name, path in available_imgs:
            with st.expander(f"View: {name}"):
                img = load_image_safe(path)
                if img:
                    st.image(img, caption=name, use_column_width=True)


def batch_prediction_page(model, meta_dir: Path, image_size: int):
    """Batch prediction for multiple images."""
    st.header("📦 Batch Prediction")
    st.write("Upload multiple images to predict at once.")

    uploaded_files = st.file_uploader(
        "Choose images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if not uploaded_files:
        st.info("Upload multiple traffic sign images for batch prediction.")
        return

    st.write(f"**{len(uploaded_files)} images uploaded**")

    results = []
    progress_bar = st.progress(0)

    cols_per_row = 4
    for idx, uploaded_file in enumerate(uploaded_files):
        image = Image.open(uploaded_file)
        input_tensor = preprocess_uploaded_image(image, image_size=image_size)
        probabilities = model.predict(input_tensor, verbose=0)[0]
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        results.append({
            "filename": uploaded_file.name,
            "image": image,
            "predicted_class": predicted_class,
            "class_name": GTSRB_CLASS_NAMES.get(predicted_class, f"Class {predicted_class}"),
            "confidence": confidence,
        })

        progress_bar.progress((idx + 1) / len(uploaded_files))

    # Display results in grid
    st.subheader("Results")

    for row_start in range(0, len(results), cols_per_row):
        cols = st.columns(cols_per_row)
        for i, col in enumerate(cols):
            idx = row_start + i
            if idx >= len(results):
                break
            res = results[idx]
            with col:
                st.image(res["image"], width=120)
                st.write(f"**{res['predicted_class']}**: {res['class_name'][:20]}")
                if res["confidence"] >= 0.8:
                    st.success(f"{res['confidence']:.1%}")
                elif res["confidence"] >= 0.5:
                    st.warning(f"{res['confidence']:.1%}")
                else:
                    st.error(f"{res['confidence']:.1%}")

    # Export results
    st.subheader("📥 Export Results")
    export_df = pd.DataFrame([
        {
            "Filename": r["filename"],
            "Predicted Class": r["predicted_class"],
            "Class Name": r["class_name"],
            "Confidence": f"{r['confidence']:.4f}"
        }
        for r in results
    ])
    st.dataframe(export_df, use_container_width=False)

    csv = export_df.to_csv(index=False)
    st.download_button(
        label="Download CSV",
        data=csv,
        file_name=f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )


def prediction_page(model, meta_dir: Path, image_size: int):
    """Main prediction page."""
    st.header("🔍 Upload & Predict")

    # File uploader
    uploaded_file = st.file_uploader("Choose a traffic sign image", type=["png", "jpg", "jpeg"])

    if uploaded_file is None:
        st.info("👆 Upload an image of a traffic sign to start prediction.")

        # Show sample from test set
        test_dir = DEFAULT_TEST_DIR
        if test_dir.exists():
            st.subheader("🎯 Quick Test with Sample Images")
            sample_files = list(test_dir.glob("*.png"))[:12]
            if sample_files:
                cols = st.columns(6)
                for i, sample in enumerate(sample_files[:6]):
                    with cols[i]:
                        img = load_image_safe(sample)
                        if img:
                            st.image(img, width=70)
                        if st.button(f"Test", key=f"sample_{i}"):
                            st.session_state["selected_sample"] = sample

        # Check if sample was selected
        if "selected_sample" in st.session_state:
            uploaded_file = st.session_state["selected_sample"]
            image = Image.open(uploaded_file)
            del st.session_state["selected_sample"]
        else:
            return
    else:
        image = Image.open(uploaded_file)

    # Display results
    col1, col2, col3 = st.columns([1, 1, 2])

    with col1:
        st.subheader("📷 Uploaded")
        st.image(image, width=180)

    # Predict
    input_tensor = preprocess_uploaded_image(image, image_size=image_size)
    probabilities = model.predict(input_tensor, verbose=0)[0]
    predicted_class = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class])
    predicted_name = GTSRB_CLASS_NAMES.get(predicted_class, f"Class {predicted_class}")

    with col2:
        st.subheader("🎯 Reference")
        ref_img_path = meta_dir / f"{predicted_class}.png"
        ref_img = load_image_safe(ref_img_path)
        if ref_img:
            st.image(ref_img, width=150)
        st.caption(f"Class {predicted_class}")

    with col3:
        st.subheader("✅ Prediction Result")

        # Big result display
        st.markdown(f"### Class {predicted_class}")
        st.markdown(f"**{predicted_name}**")

        # Confidence meter
        st.write("**Confidence:**")
        st.progress(confidence)

        if confidence >= 0.9:
            st.success(f"🎉 {confidence:.2%} - Very High Confidence!")
        elif confidence >= 0.7:
            st.info(f"👍 {confidence:.2%} - Good Confidence")
        elif confidence >= 0.5:
            st.warning(f"⚠️ {confidence:.2%} - Medium Confidence")
        else:
            st.error(f"❌ {confidence:.2%} - Low Confidence")

    # Visualizations
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Top Predictions",
        "📈 Full Distribution",
        "🎯 Category Analysis",
        "🔢 All Probabilities"
    ])

    with tab1:
        top_k = st.slider("Number of top predictions", 3, 10, 5)
        fig1 = plot_top_predictions(probabilities, GTSRB_CLASS_NAMES, top_k)
        st.pyplot(fig1)

        # Show top reference images
        st.subheader("🖼️ Top Candidate Signs")
        top_indices = np.argsort(probabilities)[-top_k:][::-1]
        cols = st.columns(min(top_k, 5))
        for i, class_id in enumerate(top_indices[:5]):
            with cols[i]:
                ref_path = meta_dir / f"{class_id}.png"
                ref_img = load_image_safe(ref_path)
                if ref_img:
                    st.image(ref_img, width=70)
                prob = probabilities[class_id]
                st.caption(f"**{class_id}**: {prob:.1%}")

    with tab2:
        fig2 = plot_probability_distribution(probabilities)
        st.pyplot(fig2)

    with tab3:
        col_radar, col_cat = st.columns([1, 1])

        with col_radar:
            fig3 = plot_radar_chart(probabilities)
            st.pyplot(fig3)

        with col_cat:
            st.subheader("Category Breakdown")
            for cat, class_ids in CLASS_CATEGORIES.items():
                cat_prob = sum(probabilities[i] for i in class_ids if i < len(probabilities))
                st.write(f"**{cat}**")
                st.progress(min(cat_prob, 1.0))
                st.caption(f"{cat_prob:.2%}")

    with tab4:
        # Show all probabilities in a searchable table
        prob_df = pd.DataFrame([
            {
                "Class ID": i,
                "Class Name": GTSRB_CLASS_NAMES.get(i, f"Class {i}"),
                "Probability": probabilities[i],
                "Percentage": f"{probabilities[i]:.4%}"
            }
            for i in range(len(probabilities))
        ])
        prob_df = prob_df.sort_values("Probability", ascending=False)
        st.dataframe(prob_df, use_container_width=False, height=400)

    # Add to history
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    st.session_state["prediction_history"].append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "class": predicted_class,
        "name": predicted_name[:30],
        "confidence": f"{confidence:.2%}"
    })

    # Keep only last 10
    st.session_state["prediction_history"] = st.session_state["prediction_history"][-10:]


def history_page():
    """Show prediction history."""
    st.header("📜 Prediction History")

    if "prediction_history" not in st.session_state or not st.session_state["prediction_history"]:
        st.info("No predictions yet. Go to Prediction page to make some predictions.")
        return

    history_df = pd.DataFrame(st.session_state["prediction_history"])
    st.dataframe(history_df, use_container_width=False)

    if st.button("Clear History"):
        st.session_state["prediction_history"] = []
        st.rerun()


def about_page():
    """About page with dataset info."""
    st.header("ℹ️ About GTSRB Dataset")

    st.markdown("""
    ### German Traffic Sign Recognition Benchmark (GTSRB)

    The GTSRB dataset is a multi-class, single-image classification challenge held at the
    International Joint Conference on Neural Networks (IJCNN) 2011.

    #### Dataset Statistics:
    - **Total Classes:** 43 different traffic sign types
    - **Training Images:** ~39,000 images
    - **Test Images:** ~12,630 images
    - **Image Size:** Varies (15x15 to 250x250 pixels)

    #### Class Categories:
    """)

    for category, class_ids in CLASS_CATEGORIES.items():
        with st.expander(f"📁 {category} ({len(class_ids)} classes)"):
            cols = st.columns(4)
            for i, class_id in enumerate(class_ids):
                with cols[i % 4]:
                    meta_path = DEFAULT_META_DIR / f"{class_id}.png"
                    meta_img = load_image_safe(meta_path)
                    if meta_img:
                        st.image(meta_img, width=60)
                    st.caption(f"{class_id}: {GTSRB_CLASS_NAMES.get(class_id, '')[:20]}")

    st.markdown("""
    #### References:
    - [GTSRB Official Website](https://benchmark.ini.rub.de/gtsrb_news.html)
    - [Kaggle Dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
    """)


def main():
    st.set_page_config(
        page_title="GTSRB Traffic Sign Recognition",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS
    st.markdown("""
    <style>
    .stProgress > div > div > div > div {
        background-color: #28a745;
    }
    </style>
    """, unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("🚦 GTSRB Predictor")
    st.sidebar.markdown("---")

    # Navigation
    page = st.sidebar.radio(
        "📍 Navigation",
        ["🔍 Prediction", "📦 Batch Prediction", "🖼️ Class Gallery",
         "📊 Model Comparison", "📜 History", "ℹ️ About"]
    )

    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ Settings")

    models_dir = Path(st.sidebar.text_input("Models directory", str(DEFAULT_MODELS_DIR)))
    image_size = st.sidebar.number_input("Image size", min_value=32, max_value=224, value=DEFAULT_IMAGE_SIZE)

    # Get available models
    available_models = get_available_models(models_dir)

    model = None
    if available_models:
        selected_model_name = st.sidebar.selectbox(
            "🤖 Select model",
            list(available_models.keys()),
            index=0
        )
        selected_model_path = available_models[selected_model_name]

        try:
            model = load_model(selected_model_path)
            st.sidebar.success(f"✅ {selected_model_name}")
        except Exception as exc:
            st.sidebar.error(f"❌ Error: {exc}")
    else:
        st.sidebar.warning("No models found")

    st.sidebar.markdown("---")
    st.sidebar.info(f"📐 **Size:** {image_size}x{image_size}\n\n🏷️ **Classes:** 43")

    # Stats in sidebar
    if "prediction_history" in st.session_state:
        st.sidebar.markdown("---")
        st.sidebar.metric("Predictions Made", len(st.session_state["prediction_history"]))

    # Main content
    if page == "🔍 Prediction":
        st.title("🚦 Traffic Sign Recognition")
        if model:
            prediction_page(model, DEFAULT_META_DIR, image_size)
        else:
            st.error("Please load a model first.")

    elif page == "📦 Batch Prediction":
        st.title("📦 Batch Prediction")
        if model:
            batch_prediction_page(model, DEFAULT_META_DIR, image_size)
        else:
            st.error("Please load a model first.")

    elif page == "🖼️ Class Gallery":
        st.title("🖼️ Traffic Sign Gallery")
        st.write("All 43 classes of German traffic signs in the GTSRB dataset.")

        category_filter = st.selectbox(
            "Filter by category",
            ["All"] + list(CLASS_CATEGORIES.keys())
        )
        show_class_gallery(DEFAULT_META_DIR, category_filter=category_filter)

    elif page == "📊 Model Comparison":
        st.title("📊 Model Performance")
        show_model_comparison()

    elif page == "📜 History":
        history_page()

    elif page == "ℹ️ About":
        about_page()


if __name__ == "__main__":
    main()

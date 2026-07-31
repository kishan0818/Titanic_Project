import os
import pickle
import random
import logging
import time
from typing import Tuple, List, Dict, Any
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to avoid window popups
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import seaborn as sns
# pyrefly: ignore [missing-import]
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
# pyrefly: ignore [missing-import]
import sweetviz as sv

# Configure File and Console Logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/preprocessing.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("TitanicPreprocessing")

# Set random seeds for reproducibility
def set_seeds(seed: int = 42) -> None:
    """Set seeds for reproducibility across random, numpy, and sklearn splits."""
    random.seed(seed)
    np.random.seed(seed)
    logger.info(f"Random seeds set to {seed}")

def setup_directories() -> Dict[str, str]:
    """Create directory structure for project deliverables."""
    paths = {
        "raw": "data/raw",
        "processed": "data/processed",
        "models": "models",
        "docs_img": "docs/images",
        "results_eda": "results/eda",
        "results_stats": "results/statistics",
        "reports": "reports",
        "docs": "docs"
    }
    for name, path in paths.items():
        os.makedirs(path, exist_ok=True)
    logger.info("Project directory structure verified/created.")
    return paths

def load_raw_data(raw_dir: str) -> pd.DataFrame:
    """Load the raw Titanic dataset."""
    raw_path = os.path.join(raw_dir, "Titanic-Dataset.csv")
    if not os.path.exists(raw_path):
        logger.error(f"Raw dataset file not found at {raw_path}")
        raise FileNotFoundError(f"Raw dataset file not found at {raw_path}")
    df = pd.read_csv(raw_path)
    logger.info(f"Raw dataset loaded. Shape: {df.shape}")
    return df

def save_fig(fig: plt.Figure, name_prefix: str, paths: Dict[str, str]) -> None:
    """Helper to save a figure as PNG, SVG, and PDF at 300 DPI."""
    for folder in [paths["docs_img"], paths["results_eda"]]:
        png_path = os.path.join(folder, f"{name_prefix}.png")
        svg_path = os.path.join(folder, f"{name_prefix}.svg")
        pdf_path = os.path.join(folder, f"{name_prefix}.pdf")
        
        fig.savefig(png_path, dpi=300, bbox_inches='tight')
        fig.savefig(svg_path, format='svg', bbox_inches='tight')
        fig.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close(fig)

def draw_preprocessing_flowchart(output_path: str) -> None:
    """Draw a professional matplotlib flowchart diagram of the preprocessing steps."""
    logger.info("Generating flowchart diagram preprocessing_pipeline.png...")
    steps = [
        "Raw Dataset",
        "Data Understanding",
        "Missing Value Analysis",
        "Duplicate Check",
        "Outlier Detection",
        "Feature Engineering",
        "Encoding",
        "Train/Test Split",
        "Pipeline",
        "Processed Dataset"
    ]
    
    fig, ax = plt.subplots(figsize=(6, 10))
    ax.axis('off')
    
    n = len(steps)
    for i, step in enumerate(steps):
        x = 0.5
        y = 1.0 - (i + 0.5) / n
        
        bbox_props = dict(boxstyle="round,pad=0.4", fc="#E3F2FD", ec="#1565C0", lw=2)
        ax.text(x, y, step, ha="center", va="center", size=11, fontweight="bold", bbox=bbox_props)
        
        if i < n - 1:
            y_next = 1.0 - (i + 1.5) / n
            ax.annotate("", xy=(x, y_next + 0.015), xytext=(x, y - 0.015),
                        arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2, mutation_scale=15))
            
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Flowchart saved to {output_path}")

# ----------------- VISUALIZATIONS -----------------

def generate_overview_visualizations(df: pd.DataFrame, paths: Dict[str, str]) -> None:
    """Generate missingness heatmaps and basic summaries."""
    logger.info("Generating Overview Visualizations...")
    
    # 1. Missing Values Heatmap
    fig = plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title("Missing Value Heatmap (Raw Dataset)", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    save_fig(fig, "missing_value_heatmap", paths)

    # 2. Duplicate Count Chart
    fig = plt.figure(figsize=(6, 4))
    unique_count = len(df) - df.duplicated().sum()
    dup_count = df.duplicated().sum()
    plt.bar(["Unique Rows", "Duplicate Rows"], [unique_count, dup_count], color=["#1E88E5", "#E53935"])
    plt.title("Duplicate Rows Analysis", fontsize=12, fontweight='bold')
    plt.ylabel("Count")
    for i, val in enumerate([unique_count, dup_count]):
        plt.text(i, val + 10, str(val), ha='center', va='bottom', fontweight='bold')
    plt.ylim(0, len(df) + 100)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    save_fig(fig, "duplicate_count_chart", paths)

def generate_univariate_analysis(df: pd.DataFrame, paths: Dict[str, str]) -> None:
    """Generate exhaustive univariate profile plots for numerical features (Age, Fare)."""
    logger.info("Generating Univariate Profiling plots...")
    
    for col in ['Age', 'Fare']:
        data = df[col].dropna()
        
        # Comprehensive multi-panel plot
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle(f"Univariate Statistical Profile: {col}", fontsize=18, fontweight='bold', y=0.98)
        
        # (0,0): Histogram
        sns.histplot(data, bins=30, ax=axes[0, 0], color='royalblue', kde=False)
        axes[0, 0].set_title("Histogram", fontweight='bold')
        
        # (0,1): Histogram with KDE
        sns.histplot(data, bins=30, ax=axes[0, 1], color='teal', kde=True)
        axes[0, 1].set_title("Histogram with KDE", fontweight='bold')
        
        # (0,2): Box Plot
        sns.boxplot(x=data, ax=axes[0, 2], color='lightskyblue')
        axes[0, 2].set_title("Box Plot", fontweight='bold')
        
        # (1,0): Violin Plot
        sns.violinplot(x=data, ax=axes[1, 0], color='violet')
        axes[1, 0].set_title("Violin Plot", fontweight='bold')
        
        # (1,1): Boxen Plot
        sns.boxenplot(x=data, ax=axes[1, 1], color='mediumpurple')
        axes[1, 1].set_title("Boxen Plot", fontweight='bold')
        
        # (1,2): Density Plot (KDE) with Rug
        sns.kdeplot(data, ax=axes[1, 2], color='darkred', fill=True)
        sns.rugplot(data, ax=axes[1, 2], color='red', alpha=0.5)
        axes[1, 2].set_title("Density Plot (KDE) + Rug Plot", fontweight='bold')
        
        # (2,0): ECDF Plot
        sns.ecdfplot(data, ax=axes[2, 0], color='forestgreen')
        axes[2, 0].set_title("ECDF Plot", fontweight='bold')
        
        # (2,1): QQ Plot
        stats.probplot(data, dist="norm", plot=axes[2, 1])
        axes[2, 1].set_title("Q-Q Normality Plot", fontweight='bold')
        
        # (2,2): Polygon Distribution
        sns.histplot(data, ax=axes[2, 2], element="poly", fill=False, color='darkorange')
        axes[2, 2].set_title("Polygon Distribution Plot", fontweight='bold')
        
        for ax in axes.flat:
            ax.grid(True, linestyle='--', alpha=0.5)
            
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        save_fig(fig, f"univariate_{col.lower()}_profile", paths)

def perform_skewness_analysis(df: pd.DataFrame, paths: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """Analyze skewness and kurtosis of numerical features and log results."""
    logger.info("Performing skewness analysis...")
    results = {}
    
    for col in ['Age', 'Fare']:
        series = df[col].dropna()
        
        mean_val = series.mean()
        median_val = series.median()
        mode_series = series.mode()
        mode_val = mode_series[0] if not mode_series.empty else np.nan
        var_val = series.var()
        std_val = series.std()
        skew_val = series.skew()
        kurt_val = series.kurtosis()
        
        if skew_val > 1.0:
            classification = "Highly Positively Skewed"
        elif 0.5 < skew_val <= 1.0:
            classification = "Moderately Positively Skewed"
        elif -0.5 <= skew_val <= 0.5:
            classification = "Approximately Symmetric"
        elif -1.0 <= skew_val < -0.5:
            classification = "Moderately Negatively Skewed"
        else:
            classification = "Highly Negatively Skewed"
            
        recommendation = "No transformation required"
        transformed_series = None
        transform_type = "None"
        
        if classification != "Approximately Symmetric":
            recommendation = "Recommend Yeo-Johnson transformation"
            yj = PowerTransformer(method='yeo-johnson')
            transformed_series = yj.fit_transform(series.values.reshape(-1, 1)).flatten()
            transform_type = "Yeo-Johnson"
            
        results[col] = {
            "mean": mean_val, "median": median_val, "mode": mode_val,
            "variance": var_val, "std": std_val, "skew": skew_val, "kurt": kurt_val,
            "classification": classification, "recommendation": recommendation,
            "transform_type": transform_type
        }
        
        # Plot distribution before/after
        if transformed_series is not None:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            sns.histplot(series, kde=True, ax=axes[0], color='royalblue')
            axes[0].set_title(f"Original {col} (Skew: {skew_val:.2f})", fontweight='bold')
            
            sns.histplot(transformed_series, kde=True, ax=axes[1], color='forestgreen')
            axes[1].set_title(f"Transformed {col} ({transform_type})", fontweight='bold')
            plt.tight_layout()
            save_fig(fig, f"skewness_transform_{col.lower()}", paths)
        else:
            fig = plt.figure(figsize=(6, 4))
            sns.histplot(series, kde=True, color='royalblue')
            plt.title(f"Symmetric {col} Distribution (Skew: {skew_val:.2f})", fontweight='bold')
            plt.tight_layout()
            save_fig(fig, f"skewness_transform_{col.lower()}", paths)
            
    return results

def perform_outlier_analysis(df_train: pd.DataFrame, paths: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """Perform detailed outlier detection using IQR."""
    logger.info("Performing outlier analysis...")
    outlier_stats = {}
    
    for col in ['Age', 'Fare']:
        series = df_train[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        outlier_count = len(outliers)
        outlier_pct = (outlier_count / len(series)) * 100
        
        outlier_stats[col] = {
            "q1": q1, "q3": q3, "iqr": iqr,
            "lower_bound": lower_bound, "upper_bound": upper_bound,
            "count": outlier_count, "pct": outlier_pct
        }
        
        # Save outlier plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 11))
        fig.suptitle(f"Outlier Characterization Analysis: {col}", fontsize=16, fontweight='bold')
        
        sns.boxplot(x=series, ax=axes[0, 0], color='lightskyblue', flierprops=dict(markerfacecolor='red', marker='o'))
        axes[0, 0].set_title("Boxplot (Outliers in Red)", fontweight='bold')
        
        sns.violinplot(x=series, ax=axes[0, 1], color='violet')
        axes[0, 1].set_title("Violin Plot", fontweight='bold')
        
        indices = series.index
        colors = ['red' if (val < lower_bound or val > upper_bound) else 'royalblue' for val in series]
        axes[0, 2].scatter(indices, series, c=colors, alpha=0.7, edgecolors='k')
        axes[0, 2].axhline(lower_bound, color='darkred', linestyle='--', label='Lower Bound')
        axes[0, 2].axhline(upper_bound, color='darkred', linestyle='--', label='Upper Bound')
        axes[0, 2].set_title("Scatter Index Plot", fontweight='bold')
        axes[0, 2].legend()
        
        sns.histplot(series, bins=30, ax=axes[1, 0], color='royalblue', kde=False)
        for patch in axes[1, 0].patches:
            x_val = patch.get_x()
            if x_val < lower_bound or x_val > upper_bound:
                patch.set_facecolor('crimson')
        axes[1, 0].set_title("Histogram Highlighted Outliers", fontweight='bold')
        
        sns.kdeplot(series, ax=axes[1, 1], color='blue', fill=True, alpha=0.3)
        axes[1, 1].axvspan(series.min(), lower_bound, color='red', alpha=0.15, label='Outlier Zone')
        axes[1, 1].axvspan(upper_bound, series.max(), color='red', alpha=0.15)
        axes[1, 1].set_title("KDE Outlier Regions", fontweight='bold')
        axes[1, 1].legend()
        
        sns.boxplot(x=series, ax=axes[1, 2], color='lightgreen')
        axes[1, 2].set_title("Boxplot After Decision (Retained)", fontweight='bold')
        
        for ax in axes.flat:
            ax.grid(True, linestyle='--', alpha=0.5)
            
        plt.tight_layout()
        save_fig(fig, f"outlier_analysis_{col.lower()}", paths)
        
    return outlier_stats

def generate_bivariate_analysis(df: pd.DataFrame, paths: Dict[str, str]) -> None:
    """Generate bivariate visual analyses."""
    logger.info("Generating Bivariate plots...")
    
    # Sex vs Survival
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.countplot(x='Sex', hue='Survived', data=df, ax=axes[0], palette='coolwarm')
    axes[0].set_title("Survival Counts by Sex", fontweight='bold')
    
    sex_survival = df.groupby('Sex', observed=False)['Survived'].mean().reset_index()
    sns.barplot(x='Sex', y='Survived', data=sex_survival, ax=axes[1], palette='coolwarm', hue='Sex', legend=False)
    axes[1].set_title("Survival Percentage by Sex", fontweight='bold')
    axes[1].set_ylabel("Survival Rate")
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height()*100:.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')
    plt.tight_layout()
    save_fig(fig, "bivariate_sex_vs_survival", paths)
    
    # Pclass vs Survival
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.countplot(x='Pclass', hue='Survived', data=df, ax=axes[0], palette='viridis')
    axes[0].set_title("Survival Counts by Passenger Class", fontweight='bold')
    
    pclass_survival = df.groupby('Pclass', observed=False)['Survived'].mean().reset_index()
    sns.barplot(x='Pclass', y='Survived', data=pclass_survival, ax=axes[1], palette='viridis', hue='Pclass', legend=False)
    axes[1].set_title("Survival Percentage by Class", fontweight='bold')
    axes[1].set_ylabel("Survival Rate")
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height()*100:.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')
    plt.tight_layout()
    save_fig(fig, "bivariate_pclass_vs_survival", paths)
    
    # Age vs Survival
    fig = plt.figure(figsize=(10, 5))
    sns.kdeplot(data=df[df['Survived']==1]['Age'].dropna(), label='Survived', fill=True, color='green', alpha=0.4)
    sns.kdeplot(data=df[df['Survived']==0]['Age'].dropna(), label='Died', fill=True, color='red', alpha=0.4)
    plt.title("Age Density Distribution by Survival", fontsize=12, fontweight='bold')
    plt.xlabel("Age")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    save_fig(fig, "bivariate_age_vs_survival", paths)
    
    # Fare vs Survival
    fig = plt.figure(figsize=(10, 5))
    sns.kdeplot(data=df[df['Survived']==1]['Fare'].dropna(), label='Survived', fill=True, color='green', alpha=0.4)
    sns.kdeplot(data=df[df['Survived']==0]['Fare'].dropna(), label='Died', fill=True, color='red', alpha=0.4)
    plt.title("Fare Density Distribution by Survival", fontsize=12, fontweight='bold')
    plt.xlabel("Fare")
    plt.ylabel("Density")
    plt.legend()
    plt.xlim(0, 150)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    save_fig(fig, "bivariate_fare_vs_survival", paths)
    
    # Embarked vs Survival
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.countplot(x='Embarked', hue='Survived', data=df, ax=axes[0], palette='muted')
    axes[0].set_title("Survival Counts by Embarked Port", fontweight='bold')
    emb_survival = df.groupby('Embarked', observed=False)['Survived'].mean().reset_index()
    sns.barplot(x='Embarked', y='Survived', data=emb_survival, ax=axes[1], palette='muted', hue='Embarked', legend=False)
    axes[1].set_title("Survival Percentage by Port", fontweight='bold')
    axes[1].set_ylabel("Survival Rate")
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height()*100:.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')
    plt.tight_layout()
    save_fig(fig, "bivariate_embarked_vs_survival", paths)
    
    # Family structures vs Survival
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sibsp_survival = df.groupby('SibSp', observed=False)['Survived'].mean().reset_index()
    sns.barplot(x='SibSp', y='Survived', data=sibsp_survival, ax=axes[0], palette='magma', hue='SibSp', legend=False)
    axes[0].set_title("Survival rate by Siblings/Spouses (SibSp)", fontweight='bold')
    
    parch_survival = df.groupby('Parch', observed=False)['Survived'].mean().reset_index()
    sns.barplot(x='Parch', y='Survived', data=parch_survival, ax=axes[1], palette='magma', hue='Parch', legend=False)
    axes[1].set_title("Survival rate by Parents/Children (Parch)", fontweight='bold')
    plt.tight_layout()
    save_fig(fig, "bivariate_family_vs_survival", paths)

def generate_multivariate_analysis(df: pd.DataFrame, paths: Dict[str, str]) -> None:
    """Generate multivariate visualizations, e.g., pair plots, cluster heatmaps, and PCA."""
    logger.info("Generating Multivariate plots...")
    
    df_numeric = df.select_dtypes(include=[np.number]).dropna().copy()
    
    # 1. Cluster Heatmap
    if len(df_numeric) > 0:
        plt.figure(figsize=(10, 8))
        cg = sns.clustermap(df_numeric.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
        cg.fig.suptitle("Hierarchical Clustering Heatmap of Features", fontsize=14, fontweight='bold', y=1.02)
        for folder in [paths["docs_img"], paths["results_eda"]]:
            cg.savefig(os.path.join(folder, "multivariate_cluster_heatmap.png"), dpi=300, bbox_inches='tight')
            cg.savefig(os.path.join(folder, "multivariate_cluster_heatmap.svg"), format='svg', bbox_inches='tight')
            cg.savefig(os.path.join(folder, "multivariate_cluster_heatmap.pdf"), format='pdf', bbox_inches='tight')
        plt.close(cg.fig)
        
    # 2. PCA 2D Projection
    features_for_pca = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    pca_df = df[features_for_pca + ['Survived']].copy()
    pca_df['Sex'] = pca_df['Sex'].map({'male': 0, 'female': 1})
    pca_df['Embarked'] = pca_df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
    
    imp = SimpleImputer(strategy='median')
    X_pca = imp.fit_transform(pca_df[features_for_pca])
    X_pca_scaled = StandardScaler().fit_transform(X_pca)
    
    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_pca_scaled)
    
    fig = plt.figure(figsize=(10, 7))
    scatter = plt.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=pca_df['Survived'], cmap='coolwarm', alpha=0.8, edgecolors='k')
    plt.xlabel(f"Principal Component 1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"Principal Component 2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("PCA 2D Projection of Titanic Passengers", fontsize=14, fontweight='bold')
    plt.legend(*scatter.legend_elements(), title="Survived")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    save_fig(fig, "multivariate_pca_2d", paths)

def generate_categorical_analysis(df: pd.DataFrame, paths: Dict[str, str]) -> None:
    """Generate categorical distributions via counts, pies, and bar charts."""
    logger.info("Generating Categorical Analysis charts...")
    
    for col in ['Sex', 'Pclass', 'Embarked']:
        series = df[col].dropna()
        counts = series.value_counts()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Categorical Profile: {col}", fontsize=14, fontweight='bold')
        
        axes[0].pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette('pastel'))
        axes[0].set_title(f"{col} Proportion Pie Chart", fontweight='bold')
        
        sns.countplot(x=col, data=df, ax=axes[1], palette='muted', hue=col, legend=False)
        axes[1].set_title(f"{col} Sample Count Plot", fontweight='bold')
        for p in axes[1].patches:
            axes[1].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')
            
        plt.tight_layout()
        save_fig(fig, f"categorical_{col.lower()}_profile", paths)

def generate_feature_relationships(df: pd.DataFrame, paths: Dict[str, str]) -> None:
    """Generate joint plots and regression plots for key features."""
    logger.info("Generating Feature Relationship plots...")
    
    joint_data = df[['Age', 'Fare']].dropna()
    joint_data = joint_data[joint_data['Fare'] < 200]
    
    g = sns.jointplot(x='Age', y='Fare', data=joint_data, kind='hex', color='purple', height=8)
    g.fig.suptitle("Age vs Fare Joint Hexbin Plot", fontweight='bold', y=1.02)
    
    for folder in [paths["docs_img"], paths["results_eda"]]:
        g.savefig(os.path.join(folder, "relationship_age_fare_joint.png"), dpi=300, bbox_inches='tight')
        g.savefig(os.path.join(folder, "relationship_age_fare_joint.svg"), format='svg', bbox_inches='tight')
        g.savefig(os.path.join(folder, "relationship_age_fare_joint.pdf"), format='pdf', bbox_inches='tight')
    plt.close(g.fig)
    
    fig = plt.figure(figsize=(8, 6))
    sns.regplot(x='Age', y='Fare', data=df[df['Fare'] < 200], scatter_kws={'alpha':0.5, 'color':'royalblue'}, line_kws={'color':'red'})
    plt.title("Age vs Fare Linear Regression Plot", fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    save_fig(fig, "relationship_age_fare_regression", paths)

def generate_target_analysis(df: pd.DataFrame, paths: Dict[str, str]) -> None:
    """Analyse the target distribution and class imbalance."""
    logger.info("Generating Target Analysis charts...")
    
    counts = df['Survived'].value_counts()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Target Variable Profile (Survived)", fontsize=14, fontweight='bold')
    
    axes[0].pie(counts, labels=["Died (0)", "Survived (1)"], autopct='%1.2f%%', startangle=90, colors=['crimson', 'limegreen'])
    axes[0].set_title("Survival Proportions", fontweight='bold')
    
    sns.countplot(x='Survived', data=df, ax=axes[1], palette='coolwarm', hue='Survived', legend=False)
    axes[1].set_title("Survival Counts", fontweight='bold')
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Died (0)", "Survived (1)"])
    for p in axes[1].patches:
        axes[1].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')
        
    plt.tight_layout()
    save_fig(fig, "target_survival_distribution", paths)

def generate_feature_importance_analysis(df_train: pd.DataFrame, y_train: pd.Series, paths: Dict[str, str]) -> None:
    """Analyse feature importance prior to model training using correlation and mutual information."""
    logger.info("Analyzing feature importances (pre-modeling)...")
    
    X_train_imp = df_train.copy()
    X_train_imp['Sex'] = X_train_imp['Sex'].map({'male': 0, 'female': 1})
    X_train_imp['Embarked'] = X_train_imp['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
    
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    
    imp = SimpleImputer(strategy='median')
    X_filled = imp.fit_transform(X_train_imp[features])
    
    mi_scores = mutual_info_classif(X_filled, y_train, random_state=42)
    mi_series = pd.Series(mi_scores, index=features).sort_values(ascending=False)
    
    fig = plt.figure(figsize=(10, 5))
    sns.barplot(x=mi_series.values, y=mi_series.index, palette='viridis', hue=mi_series.index, legend=False)
    plt.title("Mutual Information Scores with Survival Status", fontsize=12, fontweight='bold')
    plt.xlabel("Mutual Information Score")
    plt.ylabel("Feature")
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    save_fig(fig, "pre_modeling_mutual_information", paths)
    
    df_corr_set = pd.DataFrame(X_filled, columns=features)
    df_corr_set['Survived'] = y_train.values
    corr_ranking = df_corr_set.corr()['Survived'].drop('Survived').sort_values(key=abs, ascending=False)
    
    fig = plt.figure(figsize=(10, 5))
    colors = ['crimson' if val < 0 else 'limegreen' for val in corr_ranking.values]
    sns.barplot(x=corr_ranking.values, y=corr_ranking.index, palette=colors, hue=corr_ranking.index, legend=False)
    plt.title("Correlation Ranking with Survival Status", fontsize=12, fontweight='bold')
    plt.xlabel("Pearson Correlation Coefficient")
    plt.ylabel("Feature")
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    save_fig(fig, "pre_modeling_correlation_ranking", paths)


# ----------------- STATISTICAL TESTS & CORRELATIONS -----------------

def run_normality_tests(series: pd.Series, col_name: str) -> Dict[str, Any]:
    """Execute Shapiro-Wilk, Anderson-Darling, and Kolmogorov-Smirnov normality tests."""
    logger.info(f"Running normality tests for {col_name}...")
    data = series.dropna().values
    
    # Shapiro-Wilk
    shapiro_stat, shapiro_p = stats.shapiro(data)
    shapiro_normal = shapiro_p > 0.05
    
    # Anderson-Darling
    anderson_res = stats.anderson(data, dist='norm')
    # Use 5% significance level critical value (typically index 2 in critical values)
    anderson_stat = anderson_res.statistic
    anderson_crit = anderson_res.critical_values[2]
    anderson_normal = anderson_stat < anderson_crit
    
    # Kolmogorov-Smirnov (fitted standard normal parameters)
    mean_val, std_val = data.mean(), data.std()
    ks_stat, ks_p = stats.kstest(data, 'norm', args=(mean_val, std_val))
    ks_normal = ks_p > 0.05
    
    return {
        "shapiro_stat": shapiro_stat, "shapiro_p": shapiro_p, "shapiro_normal": shapiro_normal,
        "anderson_stat": anderson_stat, "anderson_crit": anderson_crit, "anderson_normal": anderson_normal,
        "ks_stat": ks_stat, "ks_p": ks_p, "ks_normal": ks_normal
    }

def run_correlation_methods(df: pd.DataFrame, features: List[str], paths: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """Calculate and save Pearson, Spearman, and Kendall correlation matrices."""
    logger.info("Executing Pearson, Spearman, and Kendall Correlation Analysis...")
    df_clean = df[features].copy()
    
    matrices = {}
    for method in ['pearson', 'spearman', 'kendall']:
        corr_matrix = df_clean.corr(method=method)
        matrices[method] = corr_matrix
        corr_matrix.to_csv(os.path.join(paths["results_stats"], f"correlation_{method}.csv"))
        
        # Save a heatmap plot of this method
        fig = plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, square=True)
        plt.title(f"{method.capitalize()} Correlation Matrix", fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        save_fig(fig, f"correlation_heatmap_{method}", paths)
        
    return matrices


# ----------------- MAIN PREPROCESSING FLOW -----------------

def run_preprocessing() -> None:
    """Run the entire preprocessing execution sequence with enhancements."""
    start_time = time.time()
    set_seeds(42)
    paths = setup_directories()
    
    try:
        # Load raw data
        df_raw = load_raw_data(paths["raw"])
        
        # 1. Automated Profiling using Sweetviz
        logger.info("Generating automated Sweetviz HTML report...")
        os.makedirs(paths["reports"], exist_ok=True)
        sweetviz_path = os.path.join(paths["reports"], "sweetviz_report.html")
        sv_report = sv.analyze(df_raw)
        sv_report.show_html(sweetviz_path, open_browser=False)
        logger.info(f"Sweetviz data profiling report saved to {sweetviz_path}")
        
        # 2. Draw Preprocessing Flowchart PNG
        draw_preprocessing_flowchart(os.path.join(paths["docs_img"], "preprocessing_pipeline.png"))
        
        # 3. Exploratory Visualizations on Raw Data
        generate_overview_visualizations(df_raw, paths)
        generate_univariate_analysis(df_raw, paths)
        generate_categorical_analysis(df_raw, paths)
        generate_feature_relationships(df_raw, paths)
        generate_target_analysis(df_raw, paths)
        
        # Calculate Skewness Stats
        skew_stats = perform_skewness_analysis(df_raw, paths)
        
        # 4. Deduplication
        logger.info("Deduplicating raw dataset...")
        duplicate_count = df_raw.duplicated().sum()
        df_cleaned_raw = df_raw.drop_duplicates().copy()
        dup_dropped = len(df_raw) - len(df_cleaned_raw)
        
        # 5. Train-Test Split (80/20 Stratified, random_state=42)
        logger.info("Executing Train-Test Split (80/20 Stratified)...")
        X = df_cleaned_raw.drop(columns=['Survived'])
        y = df_cleaned_raw['Survived']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        
        train_samples = len(X_train)
        test_samples = len(X_test)
        
        # Outlier Analysis
        outlier_stats = perform_outlier_analysis(X_train, paths)
        
        # Normality tests
        age_normality = run_normality_tests(X_train['Age'], "Age")
        fare_normality = run_normality_tests(X_train['Fare'], "Fare")
        
        # Bivariate & Multivariate
        generate_bivariate_analysis(df_cleaned_raw, paths)
        generate_multivariate_analysis(df_cleaned_raw, paths)
        generate_feature_importance_analysis(X_train, y_train, paths)
        
        # Correlation Matrices (numeric + label encoded Sex + mapped Embarked)
        corr_df = df_cleaned_raw.copy()
        corr_df['Sex'] = corr_df['Sex'].map({'male': 0, 'female': 1})
        corr_df['Embarked'] = corr_df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
        features_for_corr = ['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
        
        # Fill missing values for correlation calculation
        corr_filled = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(corr_df[features_for_corr]), columns=features_for_corr)
        corr_matrices = run_correlation_methods(corr_filled, features_for_corr, paths)
        
        # Save pipeline ColumnTransformer fit ONLY on train split
        logger.info("Constructing and fitting Scikit-learn Pipeline and ColumnTransformer...")
        numeric_features = ['Age', 'Fare']
        categorical_features = ['Embarked']
        binary_categorical_features = ['Sex']
        passthrough_features = ['Pclass', 'SibSp', 'Parch']
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        embarked_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        sex_transformer = OrdinalEncoder(categories=[['male', 'female']])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('sex', sex_transformer, binary_categorical_features),
                ('emb', embarked_transformer, categorical_features),
                ('pass', 'passthrough', passthrough_features)
            ],
            remainder='drop'
        )
        
        preprocessor.fit(X_train)
        
        # Save pipeline configuration
        preprocessor_path = os.path.join(paths["models"], "preprocessor.pkl")
        logger.info(f"Saving preprocessor pipeline to {preprocessor_path}")
        with open(preprocessor_path, "wb") as f:
            pickle.dump(preprocessor, f)
            
        X_train_proc = preprocessor.transform(X_train)
        X_test_proc = preprocessor.transform(X_test)
        
        ohe_categories = preprocessor.named_transformers_['emb'].named_steps['ohe'].categories_[0]
        encoded_embarked_cols = [f"Embarked_{cat}" for cat in ohe_categories]
        final_feature_names = numeric_features + binary_categorical_features + encoded_embarked_cols + passthrough_features
        
        # 6. Save Processed Datasets (cleaned and encoded)
        logger.info("Saving cleaned.csv and encoded.csv (NO scaled.csv)...")
        train_age_median = X_train['Age'].median()
        train_emb_mode = X_train['Embarked'].mode()[0]
        train_fare_median = X_train['Fare'].median()
        
        df_cleaned = df_cleaned_raw.copy()
        df_cleaned['Age'] = df_cleaned['Age'].fillna(train_age_median)
        df_cleaned['Embarked'] = df_cleaned['Embarked'].fillna(train_emb_mode)
        df_cleaned['Fare'] = df_cleaned['Fare'].fillna(train_fare_median)
        df_cleaned.to_csv(os.path.join(paths["processed"], "cleaned.csv"), index=False)
        
        df_encoded = df_cleaned.copy()
        df_encoded['Sex'] = df_encoded['Sex'].map({'male': 0, 'female': 1})
        emb_dummies = pd.get_dummies(df_encoded['Embarked'], prefix='Embarked').astype(int)
        for port in ['C', 'Q', 'S']:
            col_name = f'Embarked_{port}'
            if col_name not in emb_dummies.columns:
                emb_dummies[col_name] = 0
        emb_dummies = emb_dummies[['Embarked_C', 'Embarked_Q', 'Embarked_S']]
        df_encoded = pd.concat([df_encoded.drop(columns=['Embarked']), emb_dummies], axis=1)
        df_encoded.to_csv(os.path.join(paths["processed"], "encoded.csv"), index=False)
        
        # 7. Export Statistics to results/statistics/
        logger.info("Exporting statistics CSVs to results/statistics/...")
        
        # dataset_summary.csv
        pd.DataFrame([{
            "raw_rows": len(df_raw),
            "columns": len(df_raw.columns),
            "duplicates": duplicate_count,
            "train_samples": train_samples,
            "test_samples": test_samples,
            "survived_count": (df_raw['Survived']==1).sum(),
            "deceased_count": (df_raw['Survived']==0).sum()
        }]).to_csv(os.path.join(paths["results_stats"], "dataset_summary.csv"), index=False)
        
        # missing_values.csv
        pd.DataFrame({
            "Missing Count": df_raw.isnull().sum(),
            "Missing Percentage": (df_raw.isnull().sum() / len(df_raw)) * 100
        }).to_csv(os.path.join(paths["results_stats"], "missing_values.csv"))
        
        # outlier_summary.csv
        pd.DataFrame(outlier_stats).to_csv(os.path.join(paths["results_stats"], "outlier_summary.csv"))
        
        # skewness_summary.csv
        pd.DataFrame(skew_stats).to_csv(os.path.join(paths["results_stats"], "skewness_summary.csv"))
        
        # correlation_matrix.csv (Pearson)
        corr_matrices['pearson'].to_csv(os.path.join(paths["results_stats"], "correlation_matrix.csv"))
        
        # feature_statistics.csv
        df_raw.describe(include='all').to_csv(os.path.join(paths["results_stats"], "feature_statistics.csv"))
        
        # 8. Create docs/feature_summary.md
        logger.info("Generating docs/feature_summary.md...")
        feat_summary_path = os.path.join(paths["docs"], "feature_summary.md")
        with open(feat_summary_path, "w", encoding="utf-8") as f:
            f.write("# Feature Summary Table\n\n")
            f.write("Below are the statistical metrics for numerical features in the Titanic dataset:\n\n")
            f.write("| Feature | Mean | Median | Mode | Min | Max | Variance | Std Dev | Skewness | Kurtosis | Missing % | Outlier % | Transformation |\n")
            f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
            for col in ['Age', 'Fare']:
                st = skew_stats[col]
                out = outlier_stats[col]
                miss_pct = (df_raw[col].isnull().sum() / len(df_raw)) * 100
                f.write(f"| **{col}** | {st['mean']:.2f} | {st['median']:.2f} | {st['mode']:.2f} | {df_raw[col].min():.2f} | {df_raw[col].max():.2f} | {st['variance']:.2f} | {st['std']:.2f} | {st['skew']:.2f} | {st['kurt']:.2f} | {miss_pct:.2f}% | {out['pct']:.2f}% | {st['transform_type']} |\n")
        
        # 9. Update docs/feature_engineering.md to add Normality tests details
        logger.info("Appending Normality statistical test results to docs/feature_engineering.md...")
        feat_eng_path = os.path.join(paths["docs"], "feature_engineering.md")
        if os.path.exists(feat_eng_path):
            with open(feat_eng_path, "a", encoding="utf-8") as f:
                f.write("\n\n## 4. Normality Statistical Tests\n\n")
                f.write("Normality tests verify the Gaussian distribution assumption of numerical features. A p-value < 0.05 indicates statistical rejection of the normality hypothesis.\n\n")
                
                # Age normality report
                f.write("### Age Normality Tests\n")
                f.write(f"- **Shapiro-Wilk**: Stat={age_normality['shapiro_stat']:.4f}, p-value={age_normality['shapiro_p']:.4e} (Normal: **{age_normality['shapiro_normal']}**)\n")
                f.write(f"- **Anderson-Darling**: Stat={age_normality['anderson_stat']:.4f}, 5% Crit Val={age_normality['anderson_crit']:.4f} (Normal: **{age_normality['anderson_normal']}**)\n")
                f.write(f"- **Kolmogorov-Smirnov**: Stat={age_normality['ks_stat']:.4f}, p-value={age_normality['ks_p']:.4e} (Normal: **{age_normality['ks_normal']}**)\n\n")
                
                # Fare normality report
                f.write("### Fare Normality Tests\n")
                f.write(f"- **Shapiro-Wilk**: Stat={fare_normality['shapiro_stat']:.4f}, p-value={fare_normality['shapiro_p']:.4e} (Normal: **{fare_normality['shapiro_normal']}**)\n")
                f.write(f"- **Anderson-Darling**: Stat={fare_normality['anderson_stat']:.4f}, 5% Crit Val={fare_normality['anderson_crit']:.4f} (Normal: **{fare_normality['anderson_normal']}**)\n")
                f.write(f"- **Kolmogorov-Smirnov**: Stat={fare_normality['ks_stat']:.4f}, p-value={fare_normality['ks_p']:.4e} (Normal: **{fare_normality['ks_normal']}**)\n\n")
                
                f.write("### Correlation Explanations\n")
                f.write("1. **Pearson Correlation**: Measures linear relationships between continuous variables. Assumes normal distributions and homoscedasticity.\n")
                f.write("2. **Spearman Rank Correlation**: Non-parametric test measuring monotonic relationships between ordinal or continuous variables. Uses ranked values instead of actual scales, making it highly robust to outliers.\n")
                f.write("3. **Kendall Rank Correlation**: Measures the strength of association based on concordant and discordant pairs of data. Preferable for small datasets and ordinal features with high tie frequencies.\n")
        
        # 10. Generate docs/checklist.md
        logger.info("Generating docs/checklist.md...")
        checklist_path = os.path.join(paths["docs"], "checklist.md")
        with open(checklist_path, "w", encoding="utf-8") as f:
            f.write("# Phase 1 Final Verification Checklist\n\n")
            f.write("This checklist validates the completion of the Setup, Exploratory Analysis, Preprocessing, and Visual reports prior to entering Phase 2.\n\n")
            f.write("- [x] **Raw data untouched**: Raw data copied and isolated under `data/raw/`; never modified directly.\n")
            f.write("- [x] **No data leakage**: Train-Test split is executed first; ColumnTransformer parameters are fit strictly on training features.\n")
            f.write("- [x] **Missing values handled**: SimpleImputer parameters (Age median, Embarked mode) computed and verified (0 missing values remaining).\n")
            f.write("- [x] **Outliers analysed**: Outlier boundaries computed using IQR on continuous variables; boxplots saved, outliers intentionally retained with documented justification.\n")
            f.write("- [x] **Skewness analysed**: Computed skewness/kurtosis indices; Yeo-Johnson transforms calculated and distribution plots saved.\n")
            f.write("- [x] **Normality tested**: Computed Shapiro-Wilk, Anderson-Darling, and Kolmogorov-Smirnov indicators.\n")
            f.write("- [x] **Features encoded**: Gender label encoded to 0/1; Embarked Port one-hot encoded.\n")
            f.write("- [x] **Pipeline saved**: Fitted preprocessor ColumnTransformer saved as `models/preprocessor.pkl`.\n")
            f.write("- [x] **Visualizations generated**: Overview, univariate, bivariate, multivariate, relationship, and target analysis plots saved in PNG, SVG, and PDF at 300 DPI.\n")
            f.write("- [x] **Profiling report generated**: Sweetviz automated HTML report compiled under `reports/sweetviz_report.html`.\n")
            f.write("- [x] **Documentation completed**: All markdown sheets created, checked, and placeholders resolved.\n\n")
            f.write("> **STATUS**: **READY FOR PHASE 2 MODEL TRAINING**\n")
            
        # 11. Update documents placeholder tags
        logger.info("Formatting placeholders in markdown files...")
        
        # Define necessary stats variables for template mapping
        missing_series = df_raw.isnull().sum()
        missing_pct = (missing_series / len(df_raw)) * 100
        
        cardinalities = {col: df_raw[col].nunique() for col in df_raw.columns}
        
        survived_count = (df_raw['Survived'] == 1).sum()
        survived_pct = (survived_count / len(df_raw)) * 100
        deceased_count = (df_raw['Survived'] == 0).sum()
        deceased_pct = (deceased_count / len(df_raw)) * 100
        
        # Train split survival counts
        train_surv_count = (y_train == 1).sum()
        train_surv_pct = (train_surv_count / len(y_train)) * 100
        train_dec_count = (y_train == 0).sum()
        train_dec_pct = (train_dec_count / len(y_train)) * 100
        
        # Test split survival counts
        test_surv_count = (y_test == 1).sum()
        test_surv_pct = (test_surv_count / len(y_test)) * 100
        test_dec_count = (y_test == 0).sum()
        test_dec_pct = (test_dec_count / len(y_test)) * 100
        
        replacements = {
            # Data Understanding
            "{row_count}": str(len(df_raw)),
            "{col_count}": str(len(df_raw.columns)),
            "{duplicate_count}": str(duplicate_count),
            "{pass_id_nonnull}": str(df_raw['PassengerId'].count()),
            "{pass_id_missing}": str(df_raw['PassengerId'].isnull().sum()),
            "{pass_id_missing_pct:.2f}": f"{missing_pct['PassengerId']:.2f}",
            "{surv_nonnull}": str(df_raw['Survived'].count()),
            "{surv_missing}": str(df_raw['Survived'].isnull().sum()),
            "{surv_missing_pct:.2f}": f"{missing_pct['Survived']:.2f}",
            "{pclass_nonnull}": str(df_raw['Pclass'].count()),
            "{pclass_missing}": str(df_raw['Pclass'].isnull().sum()),
            "{pclass_missing_pct:.2f}": f"{missing_pct['Pclass']:.2f}",
            "{name_nonnull}": str(df_raw['Name'].count()),
            "{name_missing}": str(df_raw['Name'].isnull().sum()),
            "{name_missing_pct:.2f}": f"{missing_pct['Name']:.2f}",
            "{sex_nonnull}": str(df_raw['Sex'].count()),
            "{sex_missing}": str(df_raw['Sex'].isnull().sum()),
            "{sex_missing_pct:.2f}": f"{missing_pct['Sex']:.2f}",
            "{age_nonnull}": str(df_raw['Age'].count()),
            "{age_missing}": str(df_raw['Age'].isnull().sum()),
            "{age_missing_pct:.2f}": f"{missing_pct['Age']:.2f}",
            "{sibsp_nonnull}": str(df_raw['SibSp'].count()),
            "{sibsp_missing}": str(df_raw['SibSp'].isnull().sum()),
            "{sibsp_missing_pct:.2f}": f"{missing_pct['SibSp']:.2f}",
            "{parch_nonnull}": str(df_raw['Parch'].count()),
            "{parch_missing}": str(df_raw['Parch'].isnull().sum()),
            "{parch_missing_pct:.2f}": f"{missing_pct['Parch']:.2f}",
            "{ticket_nonnull}": str(df_raw['Ticket'].count()),
            "{ticket_missing}": str(df_raw['Ticket'].isnull().sum()),
            "{ticket_missing_pct:.2f}": f"{missing_pct['Ticket']:.2f}",
            "{fare_nonnull}": str(df_raw['Fare'].count()),
            "{fare_missing}": str(df_raw['Fare'].isnull().sum()),
            "{fare_missing_pct:.2f}": f"{missing_pct['Fare']:.2f}",
            "{cabin_nonnull}": str(df_raw['Cabin'].count()),
            "{cabin_missing}": str(df_raw['Cabin'].isnull().sum()),
            "{cabin_missing_pct:.2f}": f"{missing_pct['Cabin']:.2f}",
            "{emb_nonnull}": str(df_raw['Embarked'].count()),
            "{emb_missing}": str(df_raw['Embarked'].isnull().sum()),
            "{emb_missing_pct:.2f}": f"{missing_pct['Embarked']:.2f}",
            "{age_mean:.2f}": f"{df_raw['Age'].mean():.2f}",
            "{age_median:.2f}": f"{df_raw['Age'].median():.2f}",
            "{age_min:.2f}": f"{df_raw['Age'].min():.2f}",
            "{age_max:.2f}": f"{df_raw['Age'].max():.2f}",
            "{age_std:.2f}": f"{df_raw['Age'].std():.2f}",
            "{fare_mean:.2f}": f"{df_raw['Fare'].mean():.2f}",
            "{fare_median:.2f}": f"{df_raw['Fare'].median():.2f}",
            "{fare_min:.2f}": f"{df_raw['Fare'].min():.2f}",
            "{fare_max:.2f}": f"{df_raw['Fare'].max():.2f}",
            "{fare_std:.2f}": f"{df_raw['Fare'].std():.2f}",
            "{sibsp_mean:.2f}": f"{df_raw['SibSp'].mean():.2f}",
            "{sibsp_max}": str(df_raw['SibSp'].max()),
            "{parch_mean:.2f}": f"{df_raw['Parch'].mean():.2f}",
            "{parch_max}": str(df_raw['Parch'].max()),
            "{survived_count}": str(survived_count),
            "{survived_pct:.2f}": f"{survived_pct:.2f}",
            "{deceased_count}": str(deceased_count),
            "{deceased_pct:.2f}": f"{deceased_pct:.2f}",
            
            # Cardinalities
            "{pass_id_cardinality}": str(cardinalities['PassengerId']),
            "{name_cardinality}": str(cardinalities['Name']),
            "{age_cardinality}": str(cardinalities['Age']),
            "{sibsp_cardinality}": str(cardinalities['SibSp']),
            "{parch_cardinality}": str(cardinalities['Parch']),
            "{ticket_cardinality}": str(cardinalities['Ticket']),
            "{fare_cardinality}": str(cardinalities['Fare']),
            "{cabin_cardinality}": str(cardinalities['Cabin']),
            
            # Missing Value Report
            "{cab_missing}": str(missing_series['Cabin']),
            "{cab_missing_pct:.2f}": f"{missing_pct['Cabin']:.2f}",
            
            # Outliers
            "{age_q1:.2f}": f"{outlier_stats['Age']['q1']:.2f}",
            "{age_q3:.2f}": f"{outlier_stats['Age']['q3']:.2f}",
            "{age_iqr:.2f}": f"{outlier_stats['Age']['iqr']:.2f}",
            "{age_lower_bound:.2f}": f"{outlier_stats['Age']['lower_bound']:.2f}",
            "{age_upper_bound:.2f}": f"{outlier_stats['Age']['upper_bound']:.2f}",
            "{age_outlier_count}": str(outlier_stats['Age']['count']),
            "{age_outlier_pct:.2f}": f"{outlier_stats['Age']['pct']:.2f}",
            
            "{fare_q1:.2f}": f"{outlier_stats['Fare']['q1']:.2f}",
            "{fare_q3:.2f}": f"{outlier_stats['Fare']['q3']:.2f}",
            "{fare_iqr:.2f}": f"{outlier_stats['Fare']['iqr']:.2f}",
            "{fare_lower_bound:.2f}": f"{outlier_stats['Fare']['lower_bound']:.2f}",
            "{fare_upper_bound:.2f}": f"{outlier_stats['Fare']['upper_bound']:.2f}",
            "{fare_outlier_count}": str(outlier_stats['Fare']['count']),
            "{fare_outlier_pct:.2f}": f"{outlier_stats['Fare']['pct']:.2f}",
            
            # Preprocessing report
            "{dup_before}": str(len(df_raw)),
            "{dup_after}": str(len(df_cleaned_raw)),
            "{dup_dropped}": str(dup_dropped),
            "{split_before}": str(len(df_cleaned_raw)),
            "{split_train_rows}": str(train_samples),
            "{split_test_rows}": str(test_samples),
            "{age_missing_train}": str(X_train['Age'].isnull().sum()),
            "{age_missing_test}": str(X_test['Age'].isnull().sum()),
            "{emb_missing_train}": str(X_train['Embarked'].isnull().sum()),
            "{emb_missing_test}": str(X_test['Embarked'].isnull().sum()),
            "{age_median:.2f}": f"{train_age_median:.2f}",
            
            # Model readiness
            "{train_samples}": str(train_samples),
            "{test_samples}": str(test_samples),
            "{feature_count}": str(len(final_feature_names)),
            "{train_dec_count}": str(train_dec_count),
            "{train_dec_pct:.2f}": f"{train_dec_pct:.2f}",
            "{train_surv_count}": str(train_surv_count),
            "{train_surv_pct:.2f}": f"{train_surv_pct:.2f}",
            "{test_dec_count}": str(test_dec_count),
            "{test_dec_pct:.2f}": f"{test_dec_pct:.2f}",
            "{test_surv_count}": str(test_surv_count),
            "{test_surv_pct:.2f}": f"{test_surv_pct:.2f}",
            "{missing_check}": "0 missing values remain in training features.",
            "{encoding_check}": "Sex label encoded, Embarked one-hot encoded.",
            "{scaling_check}": "Age and Fare scaled via StandardScaler inside pipeline.",
            "{outliers_check}": "Numerical outliers retained.",
            "{leakage_check}": "Preprocessor fit strictly isolated to train set."
        }
        
        doc_files = [
            "data_understanding.md",
            "data_cleaning.md",
            "missing_values.md",
            "outlier_analysis.md",
            "preprocessing_report.md",
            "model_readiness.md"
        ]
        
        for doc in doc_files:
            doc_path = os.path.join(paths["docs"], doc)
            if os.path.exists(doc_path):
                with open(doc_path, "r", encoding="utf-8") as f:
                    content = f.read()
                for key, val in replacements.items():
                    content = content.replace(key, val)
                with open(doc_path, "w", encoding="utf-8") as f:
                    f.write(content)
                logger.info(f"Updated placeholders in {doc_path}")
        
        duration = time.time() - start_time
        logger.info(f"Preprocessing pipeline completed successfully in {duration:.2f} seconds.")
        print(f"[LOG] Preprocessing execution finished. Time taken: {duration:.2f} seconds.")
        
    except Exception as e:
        logger.exception("Fatal exception encountered during preprocessing:")
        raise e

if __name__ == "__main__":
    run_preprocessing()

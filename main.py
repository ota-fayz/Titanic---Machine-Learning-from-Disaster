import re
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score


TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
OUT_PATH = "submission.csv"


# -----------------------
# Feature engineering
# -----------------------

def extract_title(name: str) -> str:
    if pd.isna(name):
        return "Rare"
    m = re.search(r",\s*([^\.]+)\.", name)
    if not m:
        return "Rare"
    title = m.group(1).strip()
    if title in {"Mr", "Mrs", "Miss", "Master"}:
        return title
    return "Rare"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # FamilySize / IsAlone
    df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Title (из Name), но сам Name как фичу НЕ используем
    df["Title"] = df["Name"].apply(extract_title)

    # Cabin -> HasCabin
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    # Interaction / смысловые фичи
    # 1) FarePerPerson
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"].replace(0, 1)

    # 2) IsChild (будет корректно после импута Age, но и так ок: NaN -> False)
    df["IsChild"] = (df["Age"] < 16).fillna(False).astype(int)

    # 3) IsMother (классика Titanic)
    df["IsMother"] = (
        (df["Sex"] == "female") &
        (df["Parch"].fillna(0) > 0) &
        (df["Age"].fillna(0) >= 18) &
        (df["Title"] == "Mrs")
    ).astype(int)

    return df


# -----------------------
# Model / Pipeline
# -----------------------

def build_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X.select_dtypes(include=["object"]).columns

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    # Регуляризация RF: меньше свободы -> меньше переобучения
    model = RandomForestClassifier(
        n_estimators=600,
        random_state=1,
        n_jobs=-1,
        max_depth=6,
        min_samples_leaf=20,
        min_samples_split=20,
        class_weight=None,
    )

    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    return clf


def prepare_xy(train_df: pd.DataFrame, test_df: pd.DataFrame):
    y = train_df["Survived"]

    drop_cols = ["Survived", "PassengerId", "Ticket", "Cabin", "Name"]  # Name/Ticket/Cabin не даём модели
    X = train_df.drop(columns=drop_cols)

    test_X = test_df.drop(columns=["PassengerId", "Ticket", "Cabin", "Name"])

    return X, y, test_X


# -----------------------
# CV
# -----------------------

def run_cv(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        clf = build_pipeline(X_tr)
        clf.fit(X_tr, y_tr)

        preds = clf.predict(X_val)
        acc = accuracy_score(y_val, preds)
        scores.append(acc)
        print(f"Fold {fold}: accuracy = {acc:.5f}")

    mean_acc = float(np.mean(scores))
    std_acc = float(np.std(scores))
    print("\nCV RESULTS")
    print("Mean accuracy:", mean_acc)
    print("Std:", std_acc)
    print("Min / Max:", float(np.min(scores)), float(np.max(scores)))

    return mean_acc, std_acc


# -----------------------
# Train full + submit
# -----------------------

def train_full_and_submit(train_df: pd.DataFrame, test_df: pd.DataFrame, out_path: str = OUT_PATH):
    X, y, test_X = prepare_xy(train_df, test_df)

    clf = build_pipeline(X)
    clf.fit(X, y)

    preds = clf.predict(test_X).astype(int)

    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": preds,
    })
    submission.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    # одинаковые фичи для train/test
    train = add_features(train)
    test = add_features(test)

    X, y, _ = prepare_xy(train, test)

    # 1) честная оценка качества
    run_cv(X, y, n_splits=5)

    # 2) финальная модель на всех train данных + submission.csv
    train_full_and_submit(train, test, OUT_PATH)


if __name__ == "__main__":
    main()
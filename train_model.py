
FEATURES = ['ph','Hardness','Solids','Chloramines','Sulfate','Conductivity','Organic_carbon','Trihalomethanes','Turbidity']
TARGET = 'Potability'

def load_data(path='water_potability.csv'):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Place 'water_potability.csv' in this folder.")
    df = pd.read_csv(path)
    # Basic sanity check
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")
    return df

def train_and_save(df, model_path='model.pkl'):
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Pipeline: mean-impute then RF
    pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('rf', RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=42, class_weight=None
        ))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred))

    joblib.dump({'model': pipe, 'features': FEATURES}, model_path)
    print(f"Saved trained pipeline to {model_path}")

if __name__ == '__main__':
    df = load_data()
    train_and_save(df)

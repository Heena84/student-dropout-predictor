import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification",
           "Nacionality", "Mother's qualification", "Father's qualification",
           "Mother's occupation", "Father's occupation"]

BINARY = ["Daytime/evening attendance", "Displaced", "Educational special needs",
          "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
          "International"]

ENGINEERED_FULL_ONLY = ["sem2_pass_rate", "grade_change"]


def add_features(df):
    out = df.copy()
    enr1 = out["Curricular units 1st sem (enrolled)"]
    out["sem1_pass_rate"] = np.where(
        enr1 > 0, out["Curricular units 1st sem (approved)"] / enr1, 0)

    enr2 = out["Curricular units 2nd sem (enrolled)"]
    out["sem2_pass_rate"] = np.where(
        enr2 > 0, out["Curricular units 2nd sem (approved)"] / enr2, 0)

    out["grade_change"] = (out["Curricular units 2nd sem (grade)"]
                           - out["Curricular units 1st sem (grade)"])
    return out


def split_types(features):
    nominal = [c for c in NOMINAL if c in features]
    binary = [c for c in BINARY if c in features]
    numeric = [c for c in features if c not in nominal + binary]
    return numeric, nominal, binary


def build_preprocessor(features):
    numeric, nominal, binary = split_types(features)
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("nom", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=0.02, sparse_output=False), nominal),
            ("bin", "passthrough", binary),
        ],
        verbose_feature_names_out=False,
    )
    prep.set_output(transform="pandas")
    return prep

def add_early_features(df):
    out = df.copy()
    enr1 = out["Curricular units 1st sem (enrolled)"]
    out["sem1_pass_rate"] = np.where(
        enr1 > 0, out["Curricular units 1st sem (approved)"] / enr1, 0)
    return out
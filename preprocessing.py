import pandas as pd


COLUMNS_TO_DROP = [
    "encounter_id",
    "patient_nbr",
    "weight",
    "max_glu_serum",
    "A1Cresult",
    "medical_specialty",
    "payer_code",
    "examide",
    "citoglipton",
    "metformin-pioglitazone"
]


AGE_MAPPING = {
    "[0-10)": 0,
    "[10-20)": 1,
    "[20-30)": 2,
    "[30-40)": 3,
    "[40-50)": 4,
    "[50-60)": 5,
    "[60-70)": 6,
    "[70-80)": 7,
    "[80-90)": 8,
    "[90-100)": 9
}


def categorize_diagnosis(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return "Other"

    if 390 <= value <= 459 or value == 785:
        return "Circulatory"

    if 460 <= value <= 519 or value == 786:
        return "Respiratory"

    if 520 <= value <= 579 or value == 787:
        return "Digestive"

    if 250 <= value < 251:
        return "Diabetes"

    if 800 <= value <= 999:
        return "Injury"

    if 710 <= value <= 739:
        return "Musculoskeletal"

    if 580 <= value <= 629 or value == 788:
        return "Genitourinary"

    if 140 <= value <= 239:
        return "Neoplasms"

    if 630 <= value <= 679:
        return "Pregnancy"

    if 240 <= value <= 279:
        return "Endocrine"

    if 680 <= value <= 709 or value == 782:
        return "Skin"

    if 1 <= value <= 139:
        return "Infectious"

    if 290 <= value <= 319:
        return "Mental"

    if 280 <= value <= 289:
        return "Blood"

    if 320 <= value <= 359:
        return "Nervous"

    if 360 <= value <= 389:
        return "Sense Organs"

    if 740 <= value <= 759:
        return "Congenital"

    return "Other"


def preprocess_data(df, feature_columns):
    df = df.copy()

    # Remove target if included
    if "readmitted" in df.columns:
        df = df.drop(columns=["readmitted"])

    # Remove unnecessary columns
    df = df.drop(
        columns=[col for col in COLUMNS_TO_DROP if col in df.columns],
        errors="ignore"
    )

    # Fill missing categorical values
    for col in ["race", "diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            mode_values = df[col].mode()

            if len(mode_values) > 0:
                df[col] = df[col].fillna(mode_values.iloc[0])
            else:
                df[col] = df[col].fillna("Unknown")

    # Remove invalid gender rows
    if "gender" in df.columns:
        df = df[df["gender"] != "Unknown/Invalid"].copy()

        df["gender"] = df["gender"].map({
            "Female": 0,
            "Male": 1
        })

    # Encode age
    if "age" in df.columns:
        df["age"] = df["age"].map(AGE_MAPPING)

    # Group diagnosis codes
    for col in ["diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            df[col] = df[col].apply(categorize_diagnosis)

    # One-hot encoding
    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    df = pd.get_dummies(
        df,
        columns=categorical_columns
    )

    # Match training columns
    df = df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return df
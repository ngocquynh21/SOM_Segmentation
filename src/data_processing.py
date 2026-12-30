import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler


class DataPreprocessor:
    """Tiền xử lý dữ liệu khách hàng ngân hàng cho bài toán phân cụm SOM."""

    DEFAULT_DROP_COLS = [
        # Định danh & thông tin cá nhân nhạy cảm (PII)
        "customer_id",
        "account_number",
        "first_name",
        "last_name",
        "full_name",
        "ssn",
        "email",
        "phone",
        "address_line1",
        "zip_code",
        "city",
        "state",
        "branch_id",
        # Cột chỉ có 1 giá trị duy nhất
        "country",
        "currency",
        # Nhãn / biến đánh giá rủi ro dùng để đối chiếu sau phân cụm
        "is_fraud",
        "risk_rating",
    ]

    DEFAULT_DATE_COLS = [
        "date_of_birth",
        "account_open_date",
        "last_login_date",
        "last_transaction_date",
        "created_at",
    ]

    DEFAULT_NOMINAL_COLS = [
        "account_type",
        "account_status",
        "employment_status",
        "occupation",
        "marital_status",
        "customer_segment",
        "preferred_channel",
        "kyc_status",
    ]

    DEFAULT_EDUCATION_MAP = {
        "high_school": 1,
        "associate": 2,
        "bachelors": 3,
        "masters": 4,
        "phd": 5,
        "doctorate": 5,
    }

    def __init__(self, dataset: pd.DataFrame, reference_date: str | None = None):
        self.raw_df = dataset.copy()
        self.som_df = dataset.copy()
        self.reference_date = (
            pd.to_datetime(reference_date) if reference_date else pd.Timestamp.now().normalize()
        )
        self.scaler = None
        self.feature_cols: list[str] = []

    def fill_missing_occupation(self, fill_value: str = "Unknown") -> "DataPreprocessor":
        if "occupation" in self.som_df.columns:
            self.som_df["occupation"] = (
                self.som_df["occupation"].fillna(fill_value).astype(str).str.strip()
            )
        return self

    def process_dates(
        self,
        date_cols: list[str] | None = None,
        extract_features: bool = True,
        drop_raw_dates: bool = True,
    ) -> "DataPreprocessor":
        cols = date_cols if date_cols is not None else self.DEFAULT_DATE_COLS
        existing_cols = [c for c in cols if c in self.som_df.columns]

        for col in existing_cols:
            dt = pd.to_datetime(self.som_df[col], errors="coerce")
            self.som_df[col] = dt

            if extract_features:
                days_diff = (self.reference_date - dt).dt.days
                if col == "date_of_birth":
                    self.som_df["age_years"] = days_diff / 365.25
                elif col == "account_open_date":
                    self.som_df["account_tenure_days"] = days_diff
                elif col == "last_login_date":
                    self.som_df["days_since_last_login"] = days_diff
                elif col == "last_transaction_date":
                    self.som_df["days_since_last_tx"] = days_diff

        if drop_raw_dates and existing_cols:
            self.som_df = self.som_df.drop(columns=existing_cols)

        return self

    def encode_categoricals(
        self,
        nominal_cols: list[str] | None = None,
        education_map: dict[str, int] | None = None,
        drop_first: bool = False,
    ) -> "DataPreprocessor":
        # 1. Mã hóa cột phân bậc học vấn nếu có
        if "education_level" in self.som_df.columns:
            mapping = education_map if education_map is not None else self.DEFAULT_EDUCATION_MAP
            normalized_edu = (
                self.som_df["education_level"]
                .astype(str)
                .str.strip()
                .str.lower()
                .str.replace(" ", "_", regex=False)
            )
            encoded_edu = normalized_edu.map(mapping)
            # Nếu có giá trị chưa nằm trong map thì fallback về One-Hot thay vì làm mất dòng
            if encoded_edu.isna().any():
                self.som_df = pd.get_dummies(
                    self.som_df,
                    columns=["education_level"],
                    prefix="edu",
                    drop_first=drop_first,
                    dtype=int,
                )
            else:
                self.som_df["education_level_ord"] = encoded_edu.astype(int)
                self.som_df = self.som_df.drop(columns=["education_level"])

        # 2. One-Hot Encoding cho các biến phân loại ngang hàng
        nom_cols = nominal_cols if nominal_cols is not None else self.DEFAULT_NOMINAL_COLS
        existing_nom = [c for c in nom_cols if c in self.som_df.columns]
        if existing_nom:
            self.som_df = pd.get_dummies(
                self.som_df,
                columns=existing_nom,
                drop_first=drop_first,
                dtype=int,
            )

        return self

    def drop_unwanted_columns(self, extra_drop_cols: list[str] | None = None) -> "DataPreprocessor":
        cols_to_drop = set(self.DEFAULT_DROP_COLS)
        if extra_drop_cols:
            cols_to_drop.update(extra_drop_cols)

        existing_drop = [c for c in cols_to_drop if c in self.som_df.columns]
        self.som_df = self.som_df.drop(columns=existing_drop)

        # Loại bỏ các cột object/datetime còn sót lại để đảm bảo toàn bộ ma trận là số
        non_numeric_cols = self.som_df.select_dtypes(exclude=[np.number, bool]).columns.tolist()
        if non_numeric_cols:
            self.som_df = self.som_df.drop(columns=non_numeric_cols)

        # Đổi bool sang int (0/1) nếu còn
        bool_cols = self.som_df.select_dtypes(include=["bool"]).columns.tolist()
        for col in bool_cols:
            self.som_df[col] = self.som_df[col].astype(int)

        return self

    def transform_skew_and_scale(
        self,
        signed_log_cols: list[str] | None = None,
        log1p_cols: list[str] | None = None,
        scaler_type: str = "robust",
    ) -> "DataPreprocessor":
        # Biến đổi nén độ lệch cho các biến có thể âm (như account_balance)
        for col in signed_log_cols or []:
            if col in self.som_df.columns:
                vals = self.som_df[col].astype(float)
                self.som_df[col] = np.sign(vals) * np.log1p(np.abs(vals))

        # Biến đổi log1p cho các biến không âm lệch phải
        for col in log1p_cols or []:
            if col in self.som_df.columns:
                vals = self.som_df[col].clip(lower=0).astype(float)
                self.som_df[col] = np.log1p(vals)

        # Xử lý NaN phát sinh (nếu có) trước khi scale
        num_cols = self.som_df.select_dtypes(include=[np.number]).columns.tolist()
        for col in num_cols:
            if self.som_df[col].isna().any():
                self.som_df[col] = self.som_df[col].fillna(self.som_df[col].median())

        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError("scaler_type chỉ hỗ trợ 'robust' hoặc 'standard'")

        if num_cols:
            self.som_df[num_cols] = self.scaler.fit_transform(self.som_df[num_cols])

        self.feature_cols = self.som_df.columns.tolist()
        return self

    def run_pipeline(
        self,
        signed_log_cols: list[str] | None = None,
        log1p_cols: list[str] | None = None,
        scaler_type: str = "robust",
        drop_first: bool = False,
    ) -> pd.DataFrame:
        (
            self.fill_missing_occupation(fill_value="Unknown")
            .process_dates(extract_features=True, drop_raw_dates=True)
            .encode_categoricals(drop_first=drop_first)
            .drop_unwanted_columns()
            .transform_skew_and_scale(
                signed_log_cols=signed_log_cols,
                log1p_cols=log1p_cols,
                scaler_type=scaler_type,
            )
        )
        return self.som_df

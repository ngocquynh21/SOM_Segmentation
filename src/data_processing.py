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
    # reference_date sẽ là 1 ngày mà người dùng sẽ truyền vào như 1 tham số mốc thời gian để tính đc khoảng  thời gian từ mốc này đến những thông tin khác như ngày mở tài khoản, ngày thực hiện giao dịch 
    # tham số truyền vào đc kì vọng là str hoặc cùng có thể là | None (giá trị None) còn nếu không truyền gì thì mặc định là None
        self.raw_df = dataset.copy() # đoạn này cứ copy 1 bản mới giống hệt bản raw
        self.som_df = dataset.copy() # đoạn này là tạo 1 bản để dành cho SOM nhưng ban đầu cứ copy đã còn sau này sẽ cắt các cột không cần thiết sau
        self.reference_date = (
            pd.to_datetime(reference_date) if reference_date else pd.Timestamp.now().normalize()
        ) # hiểu là nếu người dùng truyền reference_date vào ví dụ eda = EDA(dataset, reference_date="2026-12-30") thì python sẽ thực hiện self.reference_date = pd.to_datetime("2026-12-30") thành Timestamp('2026-12-30 00:00:00') còn else trường hợp 2 nếu người dùng không truyền gì vào tức là None eda = EDA(dataset) thì sẽ auto để ngày hiện tại pd.Timestamp.now() còn .normalize(): đưa giờ, phút, giây về 00:00:00, giữ nguyên ngày kết quả sẽ là Timestamp('2026-12-30 00:00:00')
        self.scaler = None #self.scaler = None	Tạo attribute nhưng chưa gán object scaler chuẩn bị cho Scaler phía sau
        self.feature_cols: list[str] = []

    def fill_missing_occupation(self, fill_value: str = "Unknown") -> "DataPreprocessor":
        if "occupation" in self.som_df.columns:
            self.som_df["occupation"] = (
                self.som_df["occupation"].fillna(fill_value).astype(str).str.strip()
            )
        return self
    # hàm này có 1 điều đặc biệt đã từng gặp là phần "unknown" được đưa thành tham số mặc dù là giá trị mặc định thì hoàn toàn có thể không cần đưa vào tham số mà truyền luôn vào thành cố định là 
    	# if "occupation" in self.som_df.columns:
        	# self.som_df["occupation"] = ( self.som_df["occupation"].fillna("Unknown")
    # tuy nhiên khi truyền thành tham số thì người dung có thể thay đổi giá trị (mặc dù giá trị mặc định là Unknow nhưng người dùng hoàn toàn có thể thay đổi) còn nếu không đưa thành tham số mà truyền giá trị cứng vào code thì người dùng không bao giờ thay đổi được nữa, nên khuyến khích cách này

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
        # bản chất của hàm này là để lấy thông tin thời gian ở trong bảng trừ đi mốc thời gian tham số để tính ra đc khoảng thời gian duration thay vì để thời gian raw (k có í nghĩa) tuy nhiên ở đây ta có 1 list ghi đè cols là bởi vì đôi khi ta chỉ muốn tính duration 1 vài cột thôi chứ k phải tất cả các cột ở bảng raw thì tạo 1 list riêng để truyền vào, nếu list này mà khác NOne thì dùng nó để tính còn nếu mà là NONE thì ta auto dùng định nghĩa list DEFAULT_DATE_COLS chính là các cột liệt kê từ đầu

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
# tại sao lại phải check có cột hay ko rồi mới làm tưởng phải biết có cột gì rồi chứ. thì câu trả lời là do không phải check do kb có cột nào mà là do ví dụ dataset thay đổi tên cột chẳng hạn thì code để tránh chương trình dừng lại vì lỗi k có tên cột đó 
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

# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 2. EDA class
class EDA:

    def __init__(self, dataset):
        # Store the original dataset
        self.dataset = dataset.copy()

        # Identify numerical and categorical columns
        self.numerical_cols = self.dataset.select_dtypes(
            include=np.number
        ).columns.tolist()

        self.categorical_cols = self.dataset.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

    # 1. General information
    def info(self):
        print("========== DATASET INFORMATION ==========")

        print(f"Number of rows: {self.dataset.shape[0]}")
        print(f"Number of columns: {self.dataset.shape[1]}")
        print(f"Number of numerical columns: {len(self.numerical_cols)}")
        print(f"Number of categorical columns: {len(self.categorical_cols)}")
        print(self.dataset.head())
        print("\nData types:")
        print(self.dataset.dtypes)

        print("\nMemory usage:")
        print(f"{self.dataset.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    # 2. Check duplicates
    def check_duplicates(self):
        duplicate_count = self.dataset.duplicated().sum()
        total_rows = len(self.dataset)

        duplicate_rate = (
            duplicate_count / total_rows * 100
            if total_rows > 0 else 0
        )

        print("========== DUPLICATE CHECK ==========")
        print(f"Total rows: {total_rows}")
        print(f"Duplicate rows: {duplicate_count}")
        print(f"Duplicate rate: {duplicate_rate:.2f}%")

        return duplicate_count, duplicate_rate

    # 3. Check missing values
    def check_missing(self):
        missing_count = self.dataset.isnull().sum()
        missing_rate = self.dataset.isnull().mean() * 100

        result = pd.DataFrame({
            "Missing Count": missing_count,
            "Missing Rate (%)": missing_rate
        })

        result = result.sort_values(
            by="Missing Rate (%)",
            ascending=False
        )

        print("========== MISSING VALUE CHECK ==========")
        print(result)

        return result

    # 4. Descriptive statistics
    def statistics(self):
        print("========== NUMERICAL STATISTICS ==========")

        if self.numerical_cols:
            print(self.dataset[self.numerical_cols].describe().T)

        print("\n========== CATEGORICAL STATISTICS ==========")

        if self.categorical_cols:
            print(self.dataset[self.categorical_cols].describe().T)

    # 5. Check unique values
    def check_unique(self):
        result = pd.DataFrame({
            "Unique Count": self.dataset.nunique(),
            "Total Count": len(self.dataset)
        })

        result["Unique Rate (%)"] = (
            result["Unique Count"] / len(self.dataset) * 100
            if len(self.dataset) > 0 else 0
        )

        print("========== UNIQUE VALUE CHECK ==========")
        print(result)

        return result

    # 6. Check outliers using IQR
    def check_outliers(self):
        results = []

        for col in self.numerical_cols:
            series = self.dataset[col].dropna()

            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_count = (
                (series < lower_bound) |
                (series > upper_bound)
            ).sum()

            results.append({
                "Column": col,
                "Lower Bound": lower_bound,
                "Upper Bound": upper_bound,
                "Outlier Count": outlier_count,
                "Outlier Rate (%)": outlier_count / len(series) * 100
            })

        result = pd.DataFrame(results)

        print("========== OUTLIER CHECK ==========")
        print(result)

        return result

    # 7. Check correlations
    def correlation(self, method="pearson"):
        if len(self.numerical_cols) < 2:
            print("Not enough numerical columns for correlation analysis.")
            return None

        corr_matrix = self.dataset[self.numerical_cols].corr(
            method=method
        )

        plt.figure(figsize=(12, 8))

        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            center=0
        )

        plt.title(f"Correlation Matrix ({method.capitalize()})")
        plt.tight_layout()
        plt.show()

        return corr_matrix

    # 8. Visualise numerical distributions
    def plot_distributions(self):
        for col in self.numerical_cols:
            plt.figure(figsize=(8, 4))

            sns.histplot(
                data=self.dataset,
                x=col,
                kde=True
            )

            plt.title(f"Distribution of {col}")
            plt.tight_layout()
            plt.show()

    # 9. Remove duplicates
    def remove_duplicates(self):
        before = len(self.dataset)

        self.dataset = self.dataset.drop_duplicates().copy()

        after = len(self.dataset)

        # Refresh column information
        self.numerical_cols = self.dataset.select_dtypes(
            include=np.number
        ).columns.tolist()

        self.categorical_cols = self.dataset.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        print(f"Rows before cleaning: {before}")
        print(f"Rows after cleaning: {after}")
        print(f"Rows removed: {before - after}")

        return self.dataset
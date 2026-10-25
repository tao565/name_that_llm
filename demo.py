"""读取提交样例，并导出为方便查看的 CSV；不进行模型训练。"""

from pathlib import Path
import sys

import pandas as pd


def main():
    folder = Path(__file__).resolve().parent
    source = folder / "sample_submission.parquet"
    print("Python:", sys.executable)
    print("Virtual environment:", sys.prefix != sys.base_prefix)

    data = pd.read_parquet(source)
    print("\nShape:", data.shape)
    print("\nData:")
    print(data.to_string(index=False))
    print("\nColumn types:")
    print(data.dtypes)

    output = folder / "sample_submission_preview.csv"
    data.to_csv(output, index=False, encoding="utf-8-sig")
    print("\nCSV saved to:", output)
    print("\nThis is a submission template, not training data.")


if __name__ == "__main__":
    main()

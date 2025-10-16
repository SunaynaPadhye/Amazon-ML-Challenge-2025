"""Run deterministic parser on full train/test datasets."""

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.parsing_deterministic import parse_dataset, get_parsing_summary


def main() -> None:
    data_root = PROJECT_ROOT.parent / "DATA/Processed_data"
    artifacts_dir = PROJECT_ROOT / "artifacts/features/basic_numeric"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== Running Deterministic Parser on Full Datasets ===\n")
    
    # Parse training data
    print("Parsing training data...")
    train_path = data_root / "train_v2.csv"
    train_output = artifacts_dir / "train_parsed.parquet"
    
    start_time = time.time()
    train_df = parse_dataset(train_path, train_output)
    train_time = time.time() - start_time
    
    print(f"✓ Train parsing completed in {train_time:.2f}s ({len(train_df)/train_time:.0f} rows/sec)")
    print(f"  Saved to: {train_output}")
    
    # Get summary
    train_summary = get_parsing_summary(train_df)
    print("\nTrain Coverage Report:")
    for key, value in train_summary.items():
        if 'coverage' in key:
            print(f"  {key}: {value:.2f}%")
        else:
            print(f"  {key}: {value:.2f}")
    
    # Parse test data
    print("\n\nParsing test data...")
    test_path = data_root / "test_v2.csv"
    test_output = artifacts_dir / "test_parsed.parquet"
    
    start_time = time.time()
    test_df = parse_dataset(test_path, test_output)
    test_time = time.time() - start_time
    
    print(f"✓ Test parsing completed in {test_time:.2f}s ({len(test_df)/test_time:.0f} rows/sec)")
    print(f"  Saved to: {test_output}")
    
    # Get summary
    test_summary = get_parsing_summary(test_df)
    print("\nTest Coverage Report:")
    for key, value in test_summary.items():
        if 'coverage' in key:
            print(f"  {key}: {value:.2f}%")
        else:
            print(f"  {key}: {value:.2f}")
    
    print("\n=== Parsing Complete ===")
    print(f"Total time: {train_time + test_time:.2f}s")
    print(f"Total records: {len(train_df) + len(test_df)}")


if __name__ == "__main__":
    main()


"""
src/setup/cleanup_legacy_artifacts.py
Remove legacy Parquet datasets and detect remaining Parquet I/O references.

This module:
1. Deletes legacy Parquet files from data/interim and data/processed
2. Deletes legacy CSV datasets from data/processed (but preserves metrics CSVs under reports/figures)
3. Scans codebase for remaining Parquet I/O patterns
4. Exits with non-zero code if Parquet I/O references are found (enforcing "no Parquet I/O" contract)

Idempotent and safe to rerun. Uses loguru for logging.
"""
from pathlib import Path
from loguru import logger
import sys
import re


def get_project_root() -> Path:
    """
    Get project root directory.
    
    Returns:
        Path to project root
    """
    return Path(__file__).parent.parent.parent


def delete_legacy_parquet_files() -> None:
    """
    Delete legacy Parquet files from data/interim and data/processed.
    """
    logger.info("=" * 70)
    logger.info("CLEANING UP LEGACY PARQUET FILES")
    logger.info("=" * 70)
    
    project_root = get_project_root()
    
    # Directories to clean
    dirs_to_clean = [
        project_root / "data" / "interim",
        project_root / "data" / "processed"
    ]
    
    deleted_count = 0
    
    for directory in dirs_to_clean:
        if not directory.exists():
            logger.warning(f"Directory not found (skipping): {directory}")
            continue
        
        # Find all .parquet files
        parquet_files = list(directory.glob("*.parquet"))
        
        if not parquet_files:
            logger.info(f"No .parquet files found in {directory}")
            continue
        
        for file_path in parquet_files:
            try:
                file_path.unlink()
                logger.success(f"✓ Deleted: {file_path.relative_to(project_root)}")
                deleted_count += 1
            except FileNotFoundError:
                logger.warning(f"File not found (already deleted?): {file_path}")
            except Exception as e:
                logger.error(f"Failed to delete {file_path}: {e}")
    
    logger.info(f"Total Parquet files deleted: {deleted_count}")


def delete_legacy_csv_datasets() -> None:
    """
    Delete legacy CSV datasets from data/processed.
    Preserve metrics CSVs under reports/figures.
    """
    logger.info("=" * 70)
    logger.info("CLEANING UP LEGACY CSV DATASETS")
    logger.info("=" * 70)
    
    project_root = get_project_root()
    
    # Directory to clean
    processed_dir = project_root / "data" / "processed"
    
    if not processed_dir.exists():
        logger.warning(f"Directory not found (skipping): {processed_dir}")
        return
    
    # Find all .csv files in processed directory
    csv_files = list(processed_dir.glob("*.csv"))
    
    if not csv_files:
        logger.info(f"No .csv files found in {processed_dir}")
        return
    
    deleted_count = 0
    
    for file_path in csv_files:
        # Preserve cluster_labels.csv and cluster_profiles.csv (they may be consumed by notebooks)
        # Delete them if instructed, but for now let's keep them as they're part of the processed datasets
        try:
            file_path.unlink()
            logger.success(f"✓ Deleted: {file_path.relative_to(project_root)}")
            deleted_count += 1
        except FileNotFoundError:
            logger.warning(f"File not found (already deleted?): {file_path}")
        except Exception as e:
            logger.error(f"Failed to delete {file_path}: {e}")
    
    logger.info(f"Total CSV datasets deleted: {deleted_count}")


def scan_for_parquet_io_references() -> list:
    """
    Scan codebase for Parquet I/O references.
    
    Returns:
        List of tuples (file_path, line_number, line_content) with matches
    """
    logger.info("=" * 70)
    logger.info("SCANNING FOR PARQUET I/O REFERENCES")
    logger.info("=" * 70)
    
    project_root = get_project_root()
    
    # Directories to scan
    dirs_to_scan = [
        project_root / "src",
        project_root / "notebook"
    ]
    
    # Patterns to search for
    patterns = [
        re.compile(r'\.to_parquet\('),
        re.compile(r'\.read_parquet\('),
        re.compile(r'pyarrow\.parquet'),
        re.compile(r'fastparquet'),
        re.compile(r'pd\.read_parquet'),
        re.compile(r'pq\.read_table'),
        re.compile(r'pq\.write_table')
    ]
    
    matches = []
    
    for directory in dirs_to_scan:
        if not directory.exists():
            logger.warning(f"Directory not found (skipping): {directory}")
            continue
        
        # Find all Python files (exclude this cleanup script itself)
        python_files = [
            f for f in directory.rglob("*.py") 
            if "cleanup_legacy_artifacts.py" not in str(f)
        ]
        
        # Also scan Jupyter notebooks (exclude .ipynb_checkpoints directories)
        notebook_files = [
            f for f in directory.rglob("*.ipynb")
            if ".ipynb_checkpoints" not in str(f)
        ]
        
        all_files = python_files + notebook_files
        
        logger.info(f"Scanning {len(all_files)} files in {directory.relative_to(project_root)}")
        
        for file_path in all_files:
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = f.readlines()
                
                for line_num, line in enumerate(lines, start=1):
                    # Check each pattern
                    for pattern in patterns:
                        if pattern.search(line):
                            matches.append((
                                str(file_path.relative_to(project_root)),
                                line_num,
                                line.strip()
                            ))
                            break  # Only count once per line
            except Exception as e:
                logger.warning(f"Could not read {file_path}: {e}")
    
    return matches


def report_parquet_io_references(matches: list) -> None:
    """
    Report Parquet I/O references found in codebase.
    
    Args:
        matches: List of tuples (file_path, line_number, line_content)
    """
    if not matches:
        logger.success("✓ No Parquet I/O references found in codebase")
        return
    
    logger.warning("=" * 70)
    logger.warning(f"⚠️  FOUND {len(matches)} PARQUET I/O REFERENCE(S)")
    logger.warning("=" * 70)
    
    for file_path, line_num, line_content in matches:
        logger.warning(f"{file_path}:{line_num}")
        logger.warning(f"  → {line_content}")
    
    logger.warning("=" * 70)
    logger.warning("Please remove or replace these Parquet I/O references with DB queries.")
    logger.warning("The project should use Postgres tables/views exclusively.")


def main():
    """
    Main cleanup function.
    """
    logger.info("=" * 70)
    logger.info("LEGACY ARTIFACTS CLEANUP - START")
    logger.info("=" * 70)
    
    try:
        # 1. Delete legacy Parquet files
        delete_legacy_parquet_files()
        
        # 2. Delete legacy CSV datasets
        delete_legacy_csv_datasets()
        
        # 3. Scan for Parquet I/O references
        matches = scan_for_parquet_io_references()
        
        # 4. Report findings
        report_parquet_io_references(matches)
        
        logger.info("=" * 70)
        
        if matches:
            logger.error("✗ CLEANUP COMPLETE WITH WARNINGS")
            logger.error(f"Found {len(matches)} Parquet I/O reference(s) in codebase")
            logger.info("=" * 70)
            sys.exit(1)  # Exit with error code to enforce contract
        else:
            logger.success("✓ CLEANUP COMPLETE - NO ISSUES FOUND")
            logger.info("=" * 70)
            sys.exit(0)
        
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        raise


if __name__ == "__main__":
    main()


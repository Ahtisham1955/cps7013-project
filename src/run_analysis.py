"""Command line entry point: python -m src.run_analysis"""
from .analysis import run_all


if __name__ == "__main__":
    summary = run_all()
    print(f"Analysis complete: {summary['rows']:,} rows, {summary['columns']} columns")
    print(f"Clean data: {summary['clean_data']}")
    print(f"Tables and findings: {summary['outputs']}")

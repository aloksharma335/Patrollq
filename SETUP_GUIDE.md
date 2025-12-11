# PatrolIQ - Cross-Platform Setup Guide

This guide ensures PatrolIQ runs correctly on Windows, Linux, and macOS.

## Quick Start

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd PatrollQ
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Place the CSV file**
   - **Option A (Recommended)**: Place `Crimes_-_2001_to_Present_*.csv` in the project root directory
   - **Option B**: Set environment variable with full path:
     ```bash
     # Windows (PowerShell)
     $env:PATROLIQ_CSV_PATH="C:\path\to\your\file.csv"
     
     # Windows (CMD)
     set PATROLIQ_CSV_PATH=C:\path\to\your\file.csv
     
     # Linux/macOS
     export PATROLIQ_CSV_PATH=/path/to/your/file.csv
     ```

4. **Run the pipeline**
   ```bash
   python -m src.data_prep
   python -m src.clustering_models
   python -m src.dim_reduction
   ```

## CSV File Location

The project automatically searches for the CSV file in this order:

1. Environment variable `PATROLIQ_CSV_PATH` (if set)
2. Files matching `Crimes_-_2001_to_Present_*.csv` in project root
3. Files matching `Crimes_*.csv` in project root
4. Any `*.csv` file in project root (as fallback)
5. Default: `Crimes_-_2001_to_Present_20251126.csv` (raises error if not found)

**Recommended**: Place your CSV file directly in the project root with a name starting with `Crimes_`.

## Directory Structure

All paths are automatically resolved relative to the project root, so the structure works on any operating system:

```
PatrollQ/
├── Crimes_-_2001_to_Present_*.csv    # Place your CSV here
├── src/                               # Source code (path-independent)
├── artifacts/                         # Auto-created outputs
│   ├── data/
│   ├── models/
│   ├── embeddings/
│   └── progress/
├── mlruns/                           # MLflow tracking (auto-created)
└── streamlit_app.py
```

## Platform-Specific Notes

### Windows
- All path operations use `pathlib.Path` which handles Windows backslashes automatically
- MLflow tracking URI uses proper Windows file:/// format
- No manual path adjustments needed

### Linux/macOS
- Forward slashes used automatically
- File permissions: Ensure read access for CSV file
- MLflow tracking URI uses standard file:// format

## Troubleshooting

### "CSV file not found" Error

1. **Check file location**: CSV must be in project root or path set via environment variable
2. **Check filename**: File should match pattern `Crimes_*.csv`
3. **Verify path**: Use absolute path in environment variable if using custom location
4. **Check permissions**: Ensure read access to the CSV file

### Path-related Errors

All paths in the project are relative to `PROJECT_ROOT` which is automatically calculated. If you encounter path errors:

1. Ensure you're running commands from the project root directory
2. Verify the `src/` directory structure is intact
3. Check that Python can import `src.config` module

### MLflow Tracking Issues

If MLflow experiments don't save:
- Check write permissions in project directory
- Verify `mlruns/` directory is created (auto-created on first run)
- On some systems, you may need to explicitly create directories

## Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `PATROLIQ_CSV_PATH` | Custom path to CSV file | `/home/user/data/crimes.csv` |

## Verification

To verify your setup:

```bash
# Check if CSV is found
python -c "from src import config; print('CSV path:', config.DATA_RAW_PATH); print('Exists:', config.DATA_RAW_PATH.exists())"

# Test data loading
python -c "from src.data_prep import load_and_sample_raw_data; df = load_and_sample_raw_data(n_samples=100); print('Loaded', len(df), 'records')"
```

## Need Help?

If you encounter platform-specific issues:
1. Check this guide first
2. Verify your Python version (3.10+ required)
3. Ensure all dependencies are installed
4. Check file permissions and paths


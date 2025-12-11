# Copy-Paste Instructions

## ✅ Yes, you can copy-paste the entire folder!

The project is **fully portable** - all paths are automatically resolved relative to the folder location, so it works on **any system** (Windows, Linux, macOS).

## What to Copy

### ✅ Copy Everything (Recommended)
Copy the entire `PatrollQ` folder to the new location. The project will work immediately if you include:

- ✅ All source code (`src/`)
- ✅ `requirements.txt`
- ✅ `streamlit_app.py`
- ✅ `README.md`, `SETUP_GUIDE.md`
- ✅ `scripts/` folder (for reports)
- ✅ `.gitignore`

### Optional (but recommended to save time):

If you want to skip re-running the long pipeline:
- ✅ `artifacts/` folder (contains pre-trained models and processed data)
- ✅ `mlruns/` folder (MLflow experiment tracking history)
- ✅ `reports/` folder (EDA and feature importance reports)
- ✅ `Crimes_-_2001_to_Present_*.csv` (the raw data file)

**Note**: These folders can be large (several GB), so if you want a smaller copy, you can skip them and re-run the pipeline on the new system.

## What NOT to Copy

❌ **Don't copy these** (they'll be recreated automatically):
- `__pycache__/` folders (Python cache - will be regenerated)
- `.venv/` or `venv/` folders (virtual environments - create fresh on new system)
- `.vscode/` or `.idea/` folders (IDE settings - optional, system-specific)

## Steps After Copying

1. **Navigate to the copied folder**
   ```bash
   cd /path/to/copied/PatrollQ
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # Linux/macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify CSV file** (if you didn't copy it)
   - Place `Crimes_-_2001_to_Present_*.csv` in the project root, OR
   - Set `PATROLIQ_CSV_PATH` environment variable

5. **Test it works**
   ```bash
   # Verify paths
   python -c "from src import config; print('Project root:', config.PROJECT_ROOT); print('CSV found:', config.DATA_RAW_PATH.exists())"
   
   # If CSV exists, you can immediately run Streamlit
   streamlit run streamlit_app.py
   ```

## If You Didn't Copy Artifacts

If you skipped the `artifacts/` folder, you'll need to regenerate everything:

```bash
# This will take several hours
python -m src.data_prep
python -m src.clustering_models  # Has resume capability - safe to interrupt
python -m src.dim_reduction
```

## Quick Start (With Copied Artifacts)

If you copied everything including `artifacts/`, you can immediately:

```bash
# Run Streamlit app
streamlit run streamlit_app.py

# Or view MLflow UI
mlflow ui --backend-store-uri mlruns
```

## System Requirements

- **Python**: 3.10 or higher
- **OS**: Windows, Linux, or macOS (all supported!)
- **Disk Space**: 
  - Minimal (code only): ~50 MB
  - With artifacts: Several GB (depends on what you copy)
  - Full pipeline output: ~5-10 GB

## Troubleshooting

**Problem**: "CSV file not found"
- **Solution**: Place CSV in project root or set `PATROLIQ_CSV_PATH` environment variable

**Problem**: Import errors
- **Solution**: Make sure you're in the project root and dependencies are installed (`pip install -r requirements.txt`)

**Problem**: Permission errors
- **Solution**: Ensure you have read/write permissions in the folder

---

**That's it!** The project is designed to work anywhere once copied. All paths are relative and automatically resolved. 🚀


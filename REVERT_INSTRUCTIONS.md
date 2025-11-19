# REVERT INSTRUCTIONS - Model Integration

## If You Need to Revert to Previous Version

### Option 1: Quick Revert (Restore from Backup)
```bash
# From: c:\Users\sujit\Downloads\floodml\floodml\

# Copy backup to main file
copy satellite_upload_module_BACKUP.py satellite_upload_module.py
```

### Option 2: Manual Revert Steps
If the above doesn't work, manually revert these changes:

1. **Remove imports** (lines 9-13):
   - `import joblib`
   - `try: import rasterio ... except: rasterio = None`

2. **Remove added functions** (lines 15-91):
   - `load_trained_model()`
   - `extract_features_from_file()`
   - `predict_flood_probability()`
   - `MODEL_PATH` constant

3. **Restore mock data generation** (lines 331-364):
   - Replace the model integration section with:
   ```python
   progress_bar = st.progress(0)
   
   progress_bar.progress(25)
   st.write("Loading satellite data...")
   
   resolution = np.random.randint(64, 256)
   flood_probability = np.random.uniform(0, 1, (resolution, resolution))
   
   y, x = np.ogrid[:resolution, :resolution]
   flood_probability *= (1 + 0.3 * np.sin(y/50) * np.cos(x/50))
   flood_probability = np.clip(flood_probability, 0, 1)
   
   progress_bar.progress(50)
   st.write("Running model inference...")
   
   if "urban" in uploaded_file.name.lower():
       proximity_score = 0.8
   elif "coastal" in uploaded_file.name.lower():
       proximity_score = 0.6
   else:
       proximity_score = np.random.uniform(0.2, 0.8)
   ```

## Backup Files Created
- `satellite_upload_module_BACKUP.py` - Original version before model integration

## Files Modified
- `satellite_upload_module.py` - Added model loading and prediction logic

## Model Details
- **Path**: `c:\Users\sujit\Downloads\floodml\floodml\models\flood_model.pkl`
- **Type**: RandomForestClassifier (sklearn)
- **Expected Features**: Check via `model.n_features_in_` after loading

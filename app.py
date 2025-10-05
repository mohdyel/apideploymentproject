# app.py
import os, math, io
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import rasterio
from rasterio.transform import from_origin
from flask import Flask, request, jsonify, send_from_directory, url_for, abort

# -------------------------
# Simple Saudi gazetteer (add more as needed)
# -------------------------
CITIES_KSA = [
    ("Riyadh", 24.7136, 46.6753),
    ("Haradh", 24.0790, 49.1170),
    ("Al Kharj", 24.1550, 47.3120),
    ("Al Aflaj (Layla)", 22.2890, 46.7330),
    ("Al Quwayiyah", 24.0600, 45.2790),
    ("Wadi ad-Dawasir", 20.5000, 45.1990),
    ("Al Majmaah", 25.9120, 45.3430),
    ("Al Zulfi", 26.2990, 44.8150),
    ("Shaqra", 25.2590, 45.2440),
    ("Buraydah", 26.3590, 43.9810),
    ("Unaizah", 26.0840, 43.9960),
    ("Hafar Al-Batin", 28.4320, 45.9690),
    ("Dammam", 26.3920, 49.9770),
    ("Khobar", 26.2790, 50.2080),
    ("Dhahran", 26.3030, 50.1350),
    ("Qatif", 26.5650, 50.0080),
    ("Jubail", 27.0040, 49.6460),
    ("Ras Tanura", 26.7080, 50.0610),
    ("Abqaiq", 25.9350, 49.6680),
    ("Al Mubarraz", 25.4110, 49.5920),
    ("Al Hofuf (Al Ahsa)", 25.3830, 49.5850),
    ("Al Nairyah", 27.4840, 48.4900),
    ("Ras Al Khair", 27.5470, 49.6150),
]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat/2)**2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2)
    return 2 * R * math.asin(math.sqrt(a))

def nearest_city(lat, lon, cities):
    best_name, best_d = None, float("inf")
    for name, clat, clon in cities:
        d = haversine_km(lat, lon, clat, clon)
        if d < best_d:
            best_name, best_d = name, d
    return best_name, best_d

# -------------------------
# Core processing (your original logic, wrapped)
# -------------------------
def run_viirs_pipeline(center_lat: float,
                       center_lon: float,
                       buffer_deg: float = 1.0,
                       file_path: str = "LightPollution.h5"):
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        abort(400, description=f"HDF5 file not found: {file_path}")

    base_dir = file_path.parent
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compute bounding box
    lat_min, lat_max = center_lat - buffer_deg, center_lat + buffer_deg
    lon_min, lon_max = center_lon - buffer_deg, center_lon + buffer_deg

    # Nearest city tag for filenames
    city_name, city_km = nearest_city(center_lat, center_lon, CITIES_KSA)
    region_tag = city_name.replace(" ", "_").replace("(", "").replace(")", "")

    # LOAD FROM HDF5
    with h5py.File(str(file_path), 'r') as f:
        data = f["HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/NearNadir_Composite_Snow_Free"][:]
        lat  = f["HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/lat"][:]
        lon  = f["HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/lon"][:]

    # CLEAN
    data = data.astype("float32")
    data[data < 0] = np.nan  # drop fill/negatives

    # SUBSET
    lat_mask = (lat >= lat_min) & (lat <= lat_max)
    lon_mask = (lon >= lon_min) & (lon <= lon_max)
    if not lat_mask.any() or not lon_mask.any():
        abort(422, description="Chosen box is outside this tile. Pick a different tile or widen buffer_deg.")

    lat_idx = np.where(lat_mask)[0]
    lon_idx = np.where(lon_mask)[0]
    data_sub = data[np.ix_(lat_idx, lon_idx)]
    lat_sub  = lat[lat_idx]
    lon_sub  = lon[lon_idx]

    if np.all(np.isnan(data_sub)):
        abort(422, description="Subset contains only fill/invalid values.")

    # STATS
    mean_val = float(np.nanmean(data_sub))
    max_val  = float(np.nanmax(data_sub))
    min_val  = float(np.nanmin(data_sub))
    std_val  = float(np.nanstd(data_sub))

    # VISUALIZATION (PNG)
    vmin, vmax = np.nanpercentile(data_sub, [2, 98])
    normed = np.clip(data_sub, vmin, vmax)

    plt.figure(figsize=(7.5, 7))
    plt.imshow(
        normed, cmap='inferno',
        extent=[float(lon_sub.min()), float(lon_sub.max()),
                float(lat_sub.min()), float(lat_sub.max())],
        origin='upper', aspect='equal'
    )
    plt.colorbar(label="Nighttime Radiance (nW·cm$^{-2}$·sr$^{-1}$)")
    plt.title(f"VIIRS Black Marble — Nighttime Lights ({city_name} Region)")
    plt.xlabel("Longitude"); plt.ylabel("Latitude")
    plt.tight_layout()

    png_name = f"{region_tag}_LightPollution_Map.png"
    png_path = output_dir / png_name
    plt.savefig(png_path, dpi=150)
    plt.close()

    # SAVE STATS CSV
    df = pd.DataFrame({
        "Region": [f"{region_tag}_box"],
        "Lat_min": [float(lat_sub.min())], "Lat_max": [float(lat_sub.max())],
        "Lon_min": [float(lon_sub.min())], "Lon_max": [float(lon_sub.max())],
        "Mean": [mean_val], "Max": [max_val],
        "Min": [min_val], "Std": [std_val],
        "Center_Lat": [float(center_lat)], "Center_Lon": [float(center_lon)],
        "Nearest_City": [city_name], "Nearest_City_Distance_km": [float(round(city_km, 3))]
    })
    csv_name = f"{region_tag}_LightPollution_Stats.csv"
    csv_path = output_dir / csv_name
    df.to_csv(csv_path, index=False, encoding="utf-8")

    # EXPORT GeoTIFF (EPSG:4326)
    xres = (float(lon_sub.max()) - float(lon_sub.min())) / data_sub.shape[1]
    yres = (float(lat_sub.max()) - float(lat_sub.min())) / data_sub.shape[0]
    transform = from_origin(float(lon_sub.min()), float(lat_sub.max()), xres, yres)

    tif_name = f"{region_tag}_LightPollution_Subset.tif"
    tif_path = output_dir / tif_name
    with rasterio.open(
        tif_path, 'w',
        driver='GTiff',
        height=data_sub.shape[0],
        width=data_sub.shape[1],
        count=1,
        dtype='float32',
        crs='EPSG:4326',
        transform=transform,
    ) as dst:
        dst.write(data_sub.astype('float32'), 1)

    # Return structured result + filenames
    result = {
        "region_tag": region_tag,
        "nearest_city": city_name,
        "nearest_city_distance_km": float(round(city_km, 3)),
        "bbox": {
            "lat_min": float(lat_sub.min()), "lat_max": float(lat_sub.max()),
            "lon_min": float(lon_sub.min()), "lon_max": float(lon_sub.max())
        },
        "stats": {"mean": mean_val, "max": max_val, "min": min_val, "std": std_val},
        "files": {
            "png": png_name,
            "csv": csv_name,
            "tif": tif_name
        },
        "output_dir": str(output_dir)
    }
    return result

# -------------------------
# Flask app
# -------------------------
app = Flask(__name__)

@app.route("/")
def index():
    return jsonify({
        "message": "VIIRS Black Marble subset API",
        "usage": {
            "GET": "/process?lat=<float>&lon=<float>&buffer_deg=1.0&tile=LightPollution.h5",
            "POST": "/process  JSON: {'center_lat': 24.1491, 'center_lon': 48.9473, 'buffer_deg': 1.0, 'file_path': 'LightPollution.h5'}"
        },
        "downloads": "/outputs/<filename>"
    })

@app.route("/health")
def health():
    return jsonify({"ok": True})

@app.route("/outputs/<path:filename>")
def serve_output(filename):
    # we serve from the most recent 'outputs' directory that exists next to the tile used.
    # For simplicity, default to current working directory 'outputs' if present,
    # else 404.
    candidates = []
    # 1) ./outputs
    candidates.append(Path.cwd() / "outputs")
    # 2) any outputs under cwd subdirs (best-effort)
    for p in Path.cwd().glob("**/outputs"):
        candidates.append(p)

    for outdir in candidates:
        if outdir.exists() and (outdir / filename).exists():
            return send_from_directory(str(outdir), filename, as_attachment=False)
    abort(404, description="File not found.")

@app.route("/process", methods=["GET", "POST"])
def process():
    if request.method == "GET":
        try:
            center_lat = float(request.args.get("lat", "").strip())
            center_lon = float(request.args.get("lon", "").strip())
        except Exception:
            abort(400, description="Provide numeric lat & lon query params.")
        buffer_deg = float(request.args.get("buffer_deg", 1.0))
        file_path = request.args.get("tile", "LightPollution.h5")
    else:
        data = request.get_json(silent=True) or {}
        if "center_lat" not in data or "center_lon" not in data:
            abort(400, description="JSON must include 'center_lat' and 'center_lon'.")
        center_lat = float(data["center_lat"])
        center_lon = float(data["center_lon"])
        buffer_deg = float(data.get("buffer_deg", 1.0))
        file_path = data.get("file_path", "LightPollution.h5")

    result = run_viirs_pipeline(center_lat, center_lon, buffer_deg, file_path)

    # Build URLs for downloads
    def file_url(fname):
        try:
            return url_for("serve_output", filename=fname, _external=True)
        except Exception:
            return None

    out_dir = Path(result["output_dir"])
    files = result["files"]
    response = {
        "region_tag": result["region_tag"],
        "nearest_city": result["nearest_city"],
        "nearest_city_distance_km": result["nearest_city_distance_km"],
        "bbox": result["bbox"],
        "stats": result["stats"],
        "outputs": {
            "png_path": str(out_dir / files["png"]),
            "csv_path": str(out_dir / files["csv"]),
            "tif_path": str(out_dir / files["tif"]),
            "png_url": file_url(files["png"]),
            "csv_url": file_url(files["csv"]),
            "tif_url": file_url(files["tif"]),
        }
    }
    return jsonify(response)

if __name__ == "__main__":
    # Run: python app.py  (then visit http://127.0.0.1:8000/)
    app.run(host="0.0.0.0", port=8000, debug=True)

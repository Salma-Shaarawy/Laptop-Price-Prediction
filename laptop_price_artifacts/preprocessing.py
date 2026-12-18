import re
import numpy as np
import pandas as pd

RAW_COLUMNS = ['Company', 'TypeName', 'Inches', 'ScreenResolution', 'Cpu', 'Ram', 'Memory', 'Gpu', 'OpSys', 'Weight']
INPUT_COLUMNS = ['Company', 'TypeName', 'Inches', 'Ram', 'OpSys', 'Weight', 'Screen_Width', 'Screen_Height', 'IPS', 'Touchscreen', 'PPI', 'Cpu_Brand', 'Cpu_Series', 'Cpu_GHz', 'Cpu_Model', 'Gpu_Brand', 'Gpu_Model', 'OS_Family', 'SSD_GB', 'HDD_GB', 'Flash_GB', 'Hybrid_GB']
STORAGE_TYPES = {'SSD': 'SSD_GB', 'HDD': 'HDD_GB', 'FLASH STORAGE': 'Flash_GB', 'HYBRID': 'Hybrid_GB'}

def parse_numeric(series, unit=""):
    """Convert a numeric field, optionally removing a trailing unit."""
    text = series.astype("string").str.strip()
    if unit:
        text = text.str.replace(rf"\s*{re.escape(unit)}$", "", case=False, regex=True)
    return pd.to_numeric(text, errors="coerce").astype(float)


def add_screen_features(frame):
    """Extract screen dimensions, panel flags and pixel density."""
    result = frame.copy()
    resolution = result["ScreenResolution"].str.extract(
        r"(?P<Screen_Width>\d+)\s*[xX]\s*(?P<Screen_Height>\d+)"
    ).astype(float)
    if resolution.isna().any().any() or (resolution <= 0).any().any():
        raise ValueError("Review unrecognized or invalid screen resolutions.")
    result[resolution.columns] = resolution.astype(int)
    for flag, keyword in [("IPS", "IPS"), ("Touchscreen", "Touchscreen")]:
        result[flag] = result["ScreenResolution"].str.contains(
            keyword, case=False, regex=False
        ).astype(int)
    result["PPI"] = np.hypot(result["Screen_Width"], result["Screen_Height"]) / result["Inches"]
    return result


def cpu_series(value):
    """Identify the processor family using names present in this dataset."""
    patterns = [r"Intel Core (?:i[3579]|M)", r"Intel (?:Celeron|Pentium|Atom|Xeon)",
                r"AMD (?:A\d+-Series|E-Series|Ryzen|FX)", r"Samsung Cortex"]
    for pattern in patterns:
        match = re.match(pattern, value, flags=re.I)
        if match:
            return match.group(0)
    return "Other " + value.split()[0]


def os_family(value):
    """Group OS variants without imposing a ranking."""
    if value.startswith("Windows"):
        return "Windows"
    if value in ("macOS", "Mac OS X"):
        return "macOS"
    return value


def add_processor_os_features(frame):
    """Extract CPU/GPU specification details and OS family."""
    result = frame.copy()
    result["Cpu_Brand"] = result["Cpu"].str.split().str[0]
    result["Cpu_Series"] = result["Cpu"].map(cpu_series)
    result["Cpu_GHz"] = pd.to_numeric(result["Cpu"].str.extract(
        r"(\d+(?:\.\d+)?)\s*GHz$", flags=re.I, expand=False), errors="coerce")
    result["Cpu_Model"] = result["Cpu"].str.replace(
        r"\s+\d+(?:\.\d+)?\s*GHz$", "", case=False, regex=True).str.casefold()
    result["Gpu_Brand"] = result["Gpu"].str.split().str[0]
    result["Gpu_Model"] = result["Gpu"]
    result["OS_Family"] = result["OpSys"].map(os_family)
    return result


def extract_storage(value):
    """Parse one or more drives and return capacities by type in GB."""
    result = dict.fromkeys(STORAGE_TYPES.values(), 0.0)
    for part in value.split("+"):
        match = re.fullmatch(
            r"\s*(\d+(?:\.\d+)?)\s*(GB|TB)\s+(SSD|HDD|Flash Storage|Hybrid)\s*",
            part, flags=re.I)
        if match is None:
            raise ValueError(f"Unrecognized storage specification: {part!r}")
        capacity, unit, kind = match.groups()
        capacity = float(capacity) * (1000 if unit.upper() == "TB" else 1)
        result[STORAGE_TYPES[kind.upper()]] += capacity
    return result


def add_storage_features(frame):
    """Return the same four storage capacities for training and prediction."""
    storage = pd.DataFrame(frame["Memory"].map(extract_storage).tolist(), index=frame.index)
    return frame.join(storage)


def prepare_laptop_features(raw):
    """Validate raw laptop specifications and produce the model's input columns."""
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing laptop specifications: {sorted(missing)}")
    frame = raw[RAW_COLUMNS].copy()
    for col in frame.columns:
        if col not in ["Ram", "Weight", "Inches"]:
            frame[col] = (frame[col].astype("string").str.strip()
                          .str.replace(r"\s+", " ", regex=True))
    frame = frame.replace(r"^\s*(?:\?)?\s*$", np.nan, regex=True)
    for col, unit in [("Ram", "GB"), ("Weight", "kg"), ("Inches", "")]:
        frame[col] = parse_numeric(frame[col], unit)
    if frame.isna().any().any():
        raise ValueError("Some laptop specifications are missing or unparseable.")
    valid = (frame["Inches"].between(10, 20) & frame["Weight"].between(0.5, 6)
             & (frame["Ram"] > 0) & (frame["Ram"] % 1 == 0))
    if not valid.all():
        raise ValueError("Screen size, weight or RAM is outside the project's accepted domain.")
    frame["Ram"] = frame["Ram"].astype(int)
    frame = add_storage_features(add_processor_os_features(add_screen_features(frame)))
    result = frame[INPUT_COLUMNS].copy()
    # Match ordinary pandas object categories used during training.
    for col in result.select_dtypes(include=["string"]).columns:
        result[col] = result[col].astype(object)
    if result.isna().any().any() or not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Feature extraction produced invalid values.")
    return result

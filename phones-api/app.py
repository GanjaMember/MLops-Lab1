import pandas as pd
from flask import Flask, jsonify, request
from flask_httpauth import HTTPBasicAuth
from werkzeug.security import check_password_hash, generate_password_hash

DEFAULT_ITEMS_PER_PAGE = 100

def _read_phones(file_path):
    try:
        phones = pd.read_csv(file_path)
        if phones.empty:
            raise ValueError("The phones DataFrame is empty.")
        # Optional: convert column names to snake_case for consistency (not required, but cleaner)
        phones.columns = [col.strip().replace(" ", "_").replace("(", "_").replace(")", "") for col in phones.columns]
        phones = phones.rename(columns={"price_¢": "price_c"})
        return phones
    except FileNotFoundError:
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    except Exception as e:
        raise e


app = Flask(__name__)
app.config["phones"] = _read_phones("~/airflow/phones-api/phones.csv")

auth = HTTPBasicAuth()
# users = {
#         os.environ.get("API_USER", "airflow"): generate_password_hash(
#         os.environ.get("API_PASSWORD", "airflow"), method="sha256"
#     )
# }

users = { "airflow": generate_password_hash("airflow", method="pbkdf2")}

@auth.verify_password
def verify_password(username, password):
    if username in users:
        return check_password_hash(users.get(username), password)
    return False


@app.route("/")
def hello():
    return "Hello from the Phone Data API!"


@app.route("/phones")
@auth.login_required
def phones():
    """
    Returns phone records with optional filtering and pagination.

    Query Parameters
    ----------------
    brand : str
        Partial or full match for brand (case-insensitive).
    model : str
        Partial or full match for model (case-insensitive).
    sd_card : str
        SD card support: 'yes' or 'no'.
    display : str
        Partial or full match for display type (case-insensitive).
    sim_card : str
        SIM card type: 'Single' or 'Dual' (case-insensitive).
    os : str
        Partial or full match for OS (case-insensitive).
    color : str
        Partial or full match for color (case-insensitive).
    region : str
        Partial or full match for region (case-insensitive).
    location : str
        Partial or full match for location (case-insensitive).
    min_screen_size : float
        Minimum screen size in inches (inclusive).
    max_screen_size : float
        Maximum screen size in inches (inclusive).
    min_battery : float
        Minimum battery capacity in mAh (inclusive).
    max_battery : float
        Maximum battery capacity in mAh (inclusive).
    min_storage : float
        Minimum storage in GB (inclusive).
    max_storage : float
        Maximum storage in GB (inclusive).
    min_ram : float
        Minimum RAM in GB (inclusive).
    max_ram : float
        Maximum RAM in GB (inclusive).
    min_selfie_camera : float
        Minimum selfie camera in MP (inclusive).
    max_selfie_camera : float
        Maximum selfie camera in MP (inclusive).
    min_price : float
        Minimum price in cents (inclusive).
    max_price : float
        Maximum price in cents (inclusive).
    offset : int
        Pagination offset (default: 0).
    limit : int
        Max number of results (default: 100).
    """
    phones_df = app.config["phones"]

    # String filters
    str_filters = [
        ("brand", "brand"),
        ("model", "model"),
        ("display", "display"),
        ("os", "os"),
        ("color", "color"),
        ("region", "region"),
        ("location", "location"),
    ]
    for param, col in str_filters:
        if param in request.args:
            query = request.args[param].lower()
            phones_df = phones_df[phones_df[col].astype(str).str.lower().str.contains(query)]

    # Exact string filters
    if "sd_card" in request.args:
        phones_df = phones_df[phones_df["sd_card"].astype(str).str.lower() == request.args["sd_card"].lower()]

    if "sim_card" in request.args:
        phones_df = phones_df[phones_df["sim_card"].astype(str).str.lower() == request.args["sim_card"].lower()]

    # Numeric range filters
    range_filters = [
        ("min_screen_size", "max_screen_size", "screen_size_inch"),
        ("min_battery",     "max_battery",      "battery_mAh"),
        ("min_storage",     "max_storage",      "storage_GB"),
        ("min_ram",         "max_ram",          "ram_GB"),
        ("min_selfie_camera","max_selfie_camera","selfie_camera_MP"),
        ("min_price",       "max_price",        "price_c"),
    ]
    for min_param, max_param, col in range_filters:
        if min_param in request.args:
            phones_df = phones_df[phones_df[col] >= float(request.args[min_param])]
        if max_param in request.args:
            phones_df = phones_df[phones_df[col] <= float(request.args[max_param])]

    # Pagination
    offset = int(request.args.get("offset", 0))
    limit = int(request.args.get("limit", DEFAULT_ITEMS_PER_PAGE))

    subset = phones_df.iloc[offset : offset + limit]

    return jsonify(
        {
            "result": subset.to_dict(orient="records"),
            "offset": offset,
            "limit": limit,
            "total": len(phones_df),
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8081)
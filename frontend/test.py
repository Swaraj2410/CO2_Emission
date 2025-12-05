# app.py - robust version with fixes for grouping -> JSON and plotting/forecasting
from flask import Flask, send_from_directory, request, Response
import pandas as pd
import numpy as np
import os, io, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# forecasting libraries (you already had these)
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

app = Flask(
    __name__,
    static_folder="C:\\Users\\shree\\Downloads\\Ds\\frontend\\static",
    template_folder="C:\\Users\\shree\\Downloads\\Ds\\frontend\\templates"
)

# authoritative CSV path (unchanged)
CSV_PATH = "C:\\Users\\shree\\Downloads\\Ds\\Agrofood_co2_emission1.csv"

# ---------------- utilities ----------------
def safe_read_csv(path):
    if path is None:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        print(f"safe_read_csv: failed to read {path}: {e}")
        return pd.DataFrame()

def _make_json_safe(obj):
    if isinstance(obj, dict):
        return {k: _make_json_safe(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return _make_json_safe(obj.to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return _make_json_safe(obj.tolist())
    try:
        if isinstance(obj, np.ndarray):
            return _make_json_safe(obj.tolist())
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
    except Exception:
        pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj
    try:
        return str(obj)
    except Exception:
        return None

def make_json_response(pyobj, status=200):
    safe = _make_json_safe(pyobj)
    return Response(json.dumps(safe, ensure_ascii=False), status=status, mimetype="application/json")

# ---------------- cleaning (matches dscp.ipynb steps) ----------------
def clean_dataframe(df):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()

    # strip column names
    df.columns = [c.strip() for c in df.columns]

    # drop full-empty columns
    df = df.dropna(axis=1, how='all')

    # strip string columns & drop duplicates
    for c in df.select_dtypes(include=['object']).columns:
        try:
            df[c] = df[c].astype(str).str.strip()
        except Exception:
            pass

    df = df.drop_duplicates()

    # ensure total_emission exists (create by summing numeric columns if needed)
    if "total_emission" not in df.columns and "Total_emission" not in df.columns:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # remove obvious year-like numeric columns from automatic summation
        numeric_cols = [c for c in numeric_cols if c.lower() not in ("year", "yr", "time")]
        if numeric_cols:
            # convert to numeric and sum (coerce errors)
            for c in numeric_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
            df["total_emission"] = df[numeric_cols].sum(axis=1)
    else:
        if "Total_emission" in df.columns and "total_emission" not in df.columns:
            df["total_emission"] = pd.to_numeric(df["Total_emission"], errors="coerce")
        else:
            df["total_emission"] = pd.to_numeric(df["total_emission"], errors="coerce")

    # identify year column (explicit variants, else detect by scanning for 4-digit values)
    year_candidates = [c for c in df.columns if c.lower() in ("year","yr","time")]
    year_col = None
    if year_candidates:
        year_col = year_candidates[0]
        df[year_col] = df[year_col].astype(str).str.replace(r"\D", "", regex=True)
        df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
        # If conversion produced NaNs broadly, we'll attempt detection below
        if df[year_col].isnull().all():
            year_col = None

    if year_col is None:
        for c in df.columns:
            s = df[c].dropna().astype(str)
            # look for many 4-digit year tokens
            if s.str.match(r"^\d{4}$").sum() > 0:
                year_col = c
                df[year_col] = pd.to_numeric(df[year_col].astype(str).str.replace(r"\D","",regex=True), errors="coerce")
                break

    # identify area-like column
    area_col = next((c for c in df.columns if c.lower() in ("area","country","location","entity","region","country_name")), None)
    if area_col is not None:
        # ensure consistent strings
        df[area_col] = df[area_col].astype(str).str.strip().replace({'nan': None})

    # drop rows missing year & total_emission (if year detected)
    if year_col is not None:
        df = df.dropna(subset=[year_col, "total_emission"])
        try:
            df[year_col] = df[year_col].astype(int)
        except Exception:
            df[year_col] = pd.to_numeric(df[year_col], errors="coerce").fillna(0).astype(int)
    else:
        # if there's no year column, keep rows that have total_emission but warn
        df = df.dropna(subset=["total_emission"])

    return df

# ---------------- helper functions ----------------
def get_countries_list(df):
    if df is None or df.empty:
        return ["All"]
    area_col = next((c for c in df.columns if c.lower() in ("area","country","location","entity","region","country_name")), None)
    if area_col is None:
        return ["All"]
    vals = sorted([v for v in df[area_col].dropna().astype(str).unique().tolist()])
    if "All" not in vals:
        vals.insert(0, "All")
    return vals

def build_yearly_series(df, country, agg='sum'):
    """
    Build pandas Series indexed by the first day of each year (YYYY-01-01).
    Returns a Series (DatetimeIndex) or empty Series.
    Robust detection of area column, year column, and generation of total_emission if missing.
    """
    if df is None or df.empty:
        print("build_yearly_series: empty input df")
        return pd.Series(dtype=float)

    # detect area & year columns
    area_col = next((c for c in df.columns if c.lower() in ("area","country","location","entity","region","country_name")), None)
    year_col = next((c for c in df.columns if c.lower() in ("year","yr","time")), None)

    # fallback detection for year col: column with many 4-digit values
    if year_col is None:
        for c in df.columns:
            s = df[c].dropna().astype(str)
            if s.str.match(r"^\d{4}$").sum() > 0:
                year_col = c
                break

    print(f"build_yearly_series: detected area_col={area_col}, year_col={year_col}, requested country='{country}'")

    # ensure total_emission exists
    if "total_emission" not in df.columns:
        # try to create it as sum of numeric columns (excluding year)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c.lower() not in ("year", "yr", "time")]
        if numeric_cols:
            try:
                df["total_emission"] = df[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
            except Exception:
                df["total_emission"] = pd.to_numeric(df.get(numeric_cols[0], np.nan), errors="coerce")
    else:
        df["total_emission"] = pd.to_numeric(df["total_emission"], errors="coerce")

    if year_col is None:
        print("build_yearly_series: no year column found -> cannot build series")
        return pd.Series(dtype=float)

    # normalize area for matching
    if area_col is not None:
        df[area_col] = df[area_col].astype(str).str.strip()

    # filter by country
    if country is None or str(country).strip().lower() in ("all", ""):
        df_sel = df.copy()
        print(f"build_yearly_series: using full dataset, rows={len(df_sel)}")
    else:
        if area_col is None:
            print("build_yearly_series: no area-like column to filter on")
            return pd.Series(dtype=float)
        ser = df[area_col].astype(str).str.strip()
        target = str(country).strip().lower()
        exact_mask = ser.str.lower() == target
        if exact_mask.any():
            mask = exact_mask
            match_type = "exact"
        else:
            # try contains and also try tokenized matching (handles "United States of America" vs "United States")
            contains_mask = ser.str.lower().str.contains(target, na=False)
            if not contains_mask.any():
                # try token-based heuristic: check if any token equals target
                token_mask = ser.apply(lambda x: any(token.strip() == target for token in str(x).lower().split()))
                mask = token_mask
                match_type = "token"
            else:
                mask = contains_mask
                match_type = "contains"
        matched_count = mask.sum()
        print(f"build_yearly_series: match_type={match_type}, matches={matched_count}")
        if matched_count == 0:
            sample_vals = sorted(ser.dropna().unique())[:80]
            print(f"build_yearly_series: no matches for '{country}'. sample area values (first 80): {sample_vals}")
            return pd.Series(dtype=float)
        df_sel = df[mask].copy()
        print(f"build_yearly_series: df_sel rows={len(df_sel)}; sample head:\n{df_sel.head(3).to_dict(orient='records')}")

    if df_sel.empty:
        print("build_yearly_series: df_sel empty after filtering")
        return pd.Series(dtype=float)

    # clean year values and drop bad rows
    try:
        df_sel[year_col] = df_sel[year_col].astype(str).str.replace(r"\D", "", regex=True)
        df_sel[year_col] = pd.to_numeric(df_sel[year_col], errors="coerce").astype("Int64")
    except Exception:
        df_sel[year_col] = pd.to_numeric(df_sel[year_col], errors="coerce").astype("Int64")

    df_sel = df_sel.dropna(subset=[year_col, "total_emission"])
    if df_sel.empty:
        print("build_yearly_series: df_sel empty after dropping rows missing year/total_emission")
        return pd.Series(dtype=float)

    # group and aggregate by integer year
    try:
        df_group = df_sel.groupby(df_sel[year_col].astype(int))["total_emission"].agg('sum' if agg!='mean' else 'mean').reset_index()
    except Exception as e:
        print("build_yearly_series: grouping failed:", e)
        return pd.Series(dtype=float)

    if df_group.empty:
        print("build_yearly_series: df_group empty after aggregation")
        return pd.Series(dtype=float)

    df_group = df_group.sort_values(by=df_group.columns[0])
    years = df_group.iloc[:,0].astype(int)
    values = pd.to_numeric(df_group.iloc[:,1], errors="coerce").fillna(0).astype(float)

    # create DatetimeIndex for each year (YYYY-01-01)
    idx = pd.to_datetime(years.astype(str) + "-01-01", errors='coerce')
    ts = pd.Series(values.values, index=idx)
    ts.index.name = 'ds'

    print(f"build_yearly_series: produced series with {len(ts)} points, years: {list(years.astype(int))[:30]}")
    return ts

# ---------------- train/test + metrics ----------------
def split_train_test(series):
    n = len(series)
    if n <= 4:
        return series, pd.Series(dtype=float)
    if n >= 8:
        test_size = 5
    else:
        test_size = max(1, n // 3)
    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]
    return train, test

def mape(true, pred):
    true = np.array(true, dtype=float)
    pred = np.array(pred, dtype=float)
    mask = true != 0
    if not mask.any():
        return float('inf')
    return np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100

# ---------------- forecasting (4 models) ----------------
def evaluate_and_forecast(series, forecast_horizon=10):
    if series is None or series.empty:
        return {"history": [], "forecasts": {}, "metrics": [], "best_model": None, "forecast_years": []}

    series = series.sort_index()
    series = pd.Series(pd.to_numeric(series.values.flatten(), errors="coerce"), index=series.index).dropna()
    if series.empty:
        return {"history": [], "forecasts": {}, "metrics": [], "best_model": None, "forecast_years": []}

    # prepare history output
    history = [{"year": int(pd.to_datetime(idx).year), "value": float(val)} for idx, val in zip(series.index, series.values)]

    train, test = split_train_test(series)
    last_year = int(pd.to_datetime(series.index.max()).year)
    future_years = [int(y) for y in range(last_year+1, last_year+1+int(forecast_horizon))]

    forecasts = {}
    metrics = []

    def safe_metrics(true, pred):
        try:
            true = np.array(true, dtype=float)
            pred = np.array(pred, dtype=float)
            mae = float(mean_absolute_error(true, pred))
            rmse = float(math.sqrt(mean_squared_error(true, pred)))
            mape_val = float(mape(true, pred))
            return mae, rmse, mape_val
        except Exception:
            return None, None, None

    # ARIMA(2,1,2)
    try:
        name = "ARIMA(2,1,2)"
        model = ARIMA(train if len(train) > 0 else series, order=(2,1,2)).fit()
        test_pred = None
        if len(test) > 0:
            test_pred = model.forecast(steps=len(test))
        future_pred = model.forecast(steps=int(forecast_horizon))
        forecasts[name] = [{"year": y, "value": float(v) if v is not None else None} for y,v in zip(future_years, np.array(future_pred).flatten())]
        if test_pred is not None:
            mae, rmse, mape_v = safe_metrics(test.values.flatten(), np.array(test_pred).flatten())
        else:
            mae = rmse = mape_v = None
        metrics.append({"model": name, "mae": mae, "rmse": rmse, "mape": mape_v})
    except Exception as e:
        print("ARIMA failed:", e)
        forecasts["ARIMA(2,1,2)"] = [{"year": y, "value": None} for y in future_years]
        metrics.append({"model": "ARIMA(2,1,2)", "mae": None, "rmse": None, "mape": None})

    # AutoARIMA
    try:
        name = "AutoARIMA"
        am = auto_arima(train if len(train) > 0 else series, seasonal=False, suppress_warnings=True, error_action='ignore')
        test_pred = None
        if len(test) > 0:
            test_pred = am.predict(n_periods=len(test))
        future_pred = am.predict(n_periods=int(forecast_horizon))
        forecasts[name] = [{"year": y, "value": float(v) if v is not None else None} for y,v in zip(future_years, np.array(future_pred).flatten())]
        if test_pred is not None:
            mae, rmse, mape_v = safe_metrics(test.values.flatten(), np.array(test_pred).flatten())
        else:
            mae = rmse = mape_v = None
        metrics.append({"model": name, "mae": mae, "rmse": rmse, "mape": mape_v})
    except Exception as e:
        print("AutoARIMA failed:", e)
        forecasts["AutoARIMA"] = [{"year": y, "value": None} for y in future_years]
        metrics.append({"model": "AutoARIMA", "mae": None, "rmse": None, "mape": None})

    # SARIMA
    try:
        name = "SARIMA(1,1,1)(1,1,1,4)"
        sm = SARIMAX(train if len(train) > 0 else series, order=(1,1,1), seasonal_order=(1,1,1,4)).fit(disp=False)
        test_pred = None
        if len(test) > 0:
            test_pred = sm.forecast(steps=len(test))
        future_pred = sm.forecast(steps=int(forecast_horizon))
        forecasts[name] = [{"year": y, "value": float(v) if v is not None else None} for y,v in zip(future_years, np.array(future_pred).flatten())]
        if test_pred is not None:
            mae, rmse, mape_v = safe_metrics(test.values.flatten(), np.array(test_pred).flatten())
        else:
            mae = rmse = mape_v = None
        metrics.append({"model": name, "mae": mae, "rmse": rmse, "mape": mape_v})
    except Exception as e:
        print("SARIMA failed:", e)
        forecasts["SARIMA(1,1,1)(1,1,1,4)"] = [{"year": y, "value": None} for y in future_years]
        metrics.append({"model": "SARIMA(1,1,1)(1,1,1,4)", "mae": None, "rmse": None, "mape": None})

    # Log-ARIMA
    try:
        name = "Log-ARIMA(1,1,1)"
        eps = 1e-6
        tv = train.copy()
        if (tv <= 0).any():
            shift = abs(tv.min()) + eps
            train_log = np.log(tv + shift)
            apply_shift = True
        else:
            train_log = np.log(tv)
            apply_shift = False
        lm = ARIMA(train_log, order=(1,1,1)).fit()
        test_pred = None
        if len(test) > 0:
            lp = lm.forecast(steps=len(test))
            if apply_shift:
                tp = np.exp(lp) - shift
            else:
                tp = np.exp(lp)
            test_pred = np.array(tp).flatten()
        lf = lm.forecast(steps=int(forecast_horizon))
        if apply_shift:
            future_pred = np.exp(lf) - shift
        else:
            future_pred = np.exp(lf)
        forecasts[name] = [{"year": y, "value": float(v) if v is not None else None} for y,v in zip(future_years, np.array(future_pred).flatten())]
        if test_pred is not None:
            mae, rmse, mape_v = safe_metrics(test.values.flatten(), np.array(test_pred).flatten())
        else:
            mae = rmse = mape_v = None
        metrics.append({"model": name, "mae": mae, "rmse": rmse, "mape": mape_v})
    except Exception as e:
        print("Log-ARIMA failed:", e)
        forecasts["Log-ARIMA(1,1,1)"] = [{"year": y, "value": None} for y in future_years]
        metrics.append({"model": "Log-ARIMA(1,1,1)", "mae": None, "rmse": None, "mape": None})

    # pick best model by mape (fallbacks)
    best_model = None
    best_mape = None
    for m in metrics:
        if m.get("mape") is None:
            continue
        try:
            v = float(m["mape"])
            if best_mape is None or v < best_mape:
                best_mape = v
                best_model = m["model"]
        except Exception:
            continue
    if best_model is None:
        if "AutoARIMA" in forecasts:
            best_model = "AutoARIMA"
        else:
            best_model = next(iter(forecasts), None)

    return {"history": history, "forecasts": forecasts, "metrics": metrics, "best_model": best_model, "forecast_years": future_years}

# ---------------- EDA helpers ----------------
def dataset_overview(df):
    if df is None or df.empty:
        return {"message": "empty"}
    out = {}
    out["head"] = df.head(10).to_dict(orient="records")
    out["dtypes"] = {c: str(dtype) for c, dtype in df.dtypes.items()}
    out["isnull_sum"] = df.isnull().sum().to_dict()
    try:
        out["describe"] = df.describe(include='all').to_dict()
    except Exception:
        out["describe"] = {}
    uniq = {}
    for col in df.select_dtypes(include=['object']).columns:
        try:
            uniq[col] = df[col].dropna().unique().tolist()[:200]
        except Exception:
            uniq[col] = []
    out["unique_values"] = uniq
    out["shape"] = {"rows": df.shape[0], "cols": df.shape[1]}
    return out

def top_countries_totals(df, n=10):
    if df is None or df.empty:
        return []
    area_col = next((c for c in df.columns if c.lower() in ("area","country","location","entity","region","country_name")), None)
    if area_col:
        s = df.groupby(area_col)["total_emission"].sum().nlargest(n)
        return [{"area": a, "total_emission": float(v)} for a, v in s.items()]
    return []

# ---------------- plotting helpers ----------------
def plot_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

# ---------------- endpoints ----------------
@app.route('/api/forecast')
def api_forecast():
    country = request.args.get('country', 'All')
    horizon = request.args.get('horizon', None)
    try:
        horizon = int(horizon) if horizon is not None else 10
    except Exception:
        horizon = 10

    df_raw = safe_read_csv(CSV_PATH)
    df = clean_dataframe(df_raw)

    print(f"api_forecast: requested country={country}; cleaned rows={len(df)}; cols={df.columns.tolist() if not df.empty else 'EMPTY'}")

    if df is None or df.empty:
        return make_json_response({"error": "CSV not found or cleaned to empty.", "csv_path": CSV_PATH}, status=400)

    ts = build_yearly_series(df, country, agg='sum')
    if ts is None or ts.empty:
        debug = {"available_countries": get_countries_list(df)[:200], "sample_head": df.head(6).to_dict(orient='records')}
        return make_json_response({"error": f"No time-series data found for country '{country}'", "debug": debug}, status=404)

    result = evaluate_and_forecast(ts, forecast_horizon=horizon)

    # attach arrays for easy frontend consumption
    hist = result.get('history', [])
    result['history_years'] = [int(h['year']) for h in hist]
    result['history_values'] = [None if h.get('value') is None else float(h.get('value')) for h in hist]

    forecasts = result.get('forecasts', {})
    best = result.get('best_model')
    chosen = None
    if best and best in forecasts:
        chosen = forecasts[best]
    else:
        for k in forecasts:
            chosen = forecasts[k]
            break
    if chosen:
        result['forecast_years'] = [int(p['year']) for p in chosen]
        result['forecast_values'] = [None if p.get('value') is None else float(p.get('value')) for p in chosen]
    else:
        result['forecast_years'] = result.get('forecast_years', [])
        result['forecast_values'] = []

    summary = {"dataset_overview": dataset_overview(df), "top_countries": top_countries_totals(df, n=10)}
    payload = {"country": country, "result": result, "summary": summary}
    return make_json_response(payload)

@app.route('/plot/forecast.png')
def plot_forecast():
    country = request.args.get('country', 'All')
    horizon = request.args.get('horizon', None)
    try:
        horizon = int(horizon) if horizon is not None else 10
    except Exception:
        horizon = 10

    df_raw = safe_read_csv(CSV_PATH)
    df = clean_dataframe(df_raw)
    if df is None or df.empty:
        return make_json_response({"error":"CSV not found or cleaned to empty","csv_path":CSV_PATH}, status=400)

    ts = build_yearly_series(df, country, agg='sum')
    if ts is None or ts.empty:
        return make_json_response({"error":f"No data for {country}"}, status=404)

    res = evaluate_and_forecast(ts, forecast_horizon=horizon)
    future_years = res.get('forecast_years', [])

    fig = plt.figure(figsize=(14,7))
    ax = fig.add_subplot(1,1,1)

    years_hist = [int(pd.to_datetime(d).year) for d in ts.index]
    ax.plot(years_hist, ts.values, label='Historical', marker='o')

    try:
        ma = pd.Series(ts.values, index=ts.index).rolling(window=3, min_periods=1).mean().values
        ax.plot(years_hist, ma, label='3-Year Moving Avg', linestyle='dashed')
    except Exception:
        pass

    for model_name, preds in res.get('forecasts', {}).items():
        ys = [None if p.get('value') is None else float(p.get('value')) for p in preds]
        if any(v is not None for v in ys):
            ys_plot = [v if v is not None else np.nan for v in ys]
            ax.plot(future_years, ys_plot, label=model_name, marker='o', linestyle='--')

    ax.set_title(f"{country} - CO₂ Emissions: Historical + Forecasts")
    ax.set_xlabel('Year'); ax.set_ylabel('Total Emission'); ax.legend(); ax.grid(True)
    png = plot_to_png_bytes(fig)
    return Response(png, mimetype='image/png')

@app.route('/plot/acf_pacf.png')
def plot_acf_pacf():
    country = request.args.get('country', 'All')
    df_raw = safe_read_csv(CSV_PATH)
    df = clean_dataframe(df_raw)
    if df is None or df.empty:
        return make_json_response({"error":"CSV not found or cleaned to empty","csv_path":CSV_PATH}, status=400)

    ts = build_yearly_series(df, country, agg='sum')
    if ts is None or ts.empty:
        return make_json_response({"error":f"No data for {country}"}, status=404)

    fig = plt.figure(figsize=(14,6))
    ax1 = fig.add_subplot(1,2,1); ax2 = fig.add_subplot(1,2,2)

    n = len(ts)
    nlags_acf = min(50, max(1, n - 1))
    nlags_pacf = min(50, max(1, max(1, (n // 2) - 1)))

    try:
        plot_acf(ts.values.flatten(), lags=nlags_acf, ax=ax1)
        ax1.set_title('Autocorrelation Function (ACF)')
    except Exception as e:
        print('plot_acf failed:', e)
        ax1.text(0.5,0.5,'ACF failed', ha='center')

    try:
        plot_pacf(ts.values.flatten(), lags=max(1, nlags_pacf), ax=ax2, method='ywm')
        ax2.set_title('Partial Autocorrelation Function (PACF)')
    except Exception as e:
        print('plot_pacf failed:', e)
        ax2.text(0.5,0.5,'PACF failed', ha='center')

    png = plot_to_png_bytes(fig)
    return Response(png, mimetype='image/png')

@app.route('/api/countries')
def api_countries():
    df_raw = safe_read_csv(CSV_PATH)
    df = clean_dataframe(df_raw)
    return make_json_response(get_countries_list(df))

# static route
@app.route('/', defaults={'path':''})
@app.route('/<path:path>')
def catch_all(path):
    if path == '' or path == 'index.html':
        return send_from_directory("C:\\Users\\shree\\Downloads\\Ds\\frontend\\templates", "index.html")
    if path.startswith('static/'):
        return send_from_directory("C:\\Users\\shree\\Downloads\\Ds\\frontend", path)
    return send_from_directory("C:\\Users\\shree\\Downloads\\Ds\\frontend\\templates", "index.html")

if __name__ == '__main__':
    print('Starting app.py - CSV path:', CSV_PATH)
    app.run(host='0.0.0.0', port=5000)

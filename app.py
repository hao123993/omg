import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from datetime import datetime, date
from calendar import monthrange
import sys

# ===================== 1. 頁面設定 =====================
st.set_page_config(page_title="業務績效全能分析", layout="wide")
st.title("📊 業務績效全能分析 (多重篩選版)")

# 檢查必要套件
try:
    import openpyxl
except ImportError:
    st.error("❌ 缺少套件：openpyxl，請執行 pip install openpyxl")
    st.stop()

# ===================== 2. 核心邏輯函式 =====================

def parse_date_robust(v):
    if pd.isna(v): return pd.NaT
    if isinstance(v, (pd.Timestamp, datetime)): return v.date()
    if isinstance(v, date): return v
    s = str(v).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        try: return datetime.strptime(digits[:8], "%Y%m%d").date()
        except: pass
    if len(digits) >= 6:
        try: return datetime.strptime(digits[:6] + "01", "%Y%m%d").date()
        except: pass
    try: return pd.to_datetime(v).date()
    except: return pd.NaT

def parse_request_month_end(v):
    if pd.isna(v): return pd.NaT
    d = parse_date_robust(v)
    if pd.isna(d): return pd.NaT
    return date(d.year, d.month, monthrange(d.year, d.month)[1])

def int_to_yw(v):
    if pd.isna(v): return (np.nan, np.nan)
    v = int(v)
    return v // 100, v % 100

def yw_to_monday(yw):
    try:
        if pd.isna(yw): return pd.NaT
        yw_int = int(yw)
        y = yw_int // 100
        w = yw_int % 100
        return date.fromisocalendar(y, w, 1)
    except: return pd.NaT

def weeks_diff(y1, w1, y2, w2):
    if pd.isna(y1) or pd.isna(w1) or pd.isna(y2) or pd.isna(w2): return np.nan
    try:
        d1 = date.fromisocalendar(int(y1), int(w1), 1)
        d2 = date.fromisocalendar(int(y2), int(w2), 1)
        return int((d2 - d1).days // 7)
    except: return np.nan

def iso_year_week(d):
    if pd.isna(d): return (np.nan, np.nan)
    iso = d.isocalendar()
    return (int(iso[0]), int(iso[1]))

def yw_to_int(y, w):
    if pd.isna(y) or pd.isna(w):
        return np.nan
    try:
        return int(f"{int(y)}{int(w):02d}")
    except:
        return np.nan

def robust_center_scale(x: pd.Series):
    x = x.dropna().astype(float)
    if x.empty: return 0.0, 1.0
    mu = np.median(x)
    mad = np.median(np.abs(x - mu))
    sigma = 1.4826 * mad
    if sigma <= 0: sigma = x.std(ddof=1)
    if not np.isfinite(sigma) or sigma <= 0: sigma = 1e-6
    return float(mu), float(sigma)

def two_sided_cusum(z: pd.Series, k: float, h: float):
    z = z.astype(float).fillna(0.0).values
    n = len(z)
    Cplus = np.zeros(n)
    Cminus = np.zeros(n)
    up_hit_idx = None
    down_hit_idx = None
    for i in range(n):
        if i == 0:
            Cplus[i]  = max(0.0, z[i] - k)
            Cminus[i] = max(0.0, -z[i] - k)
        else:
            Cplus[i]  = max(0.0, Cplus[i-1]  + (z[i] - k))
            Cminus[i] = max(0.0, Cminus[i-1] + (-z[i] - k))
        if up_hit_idx is None and Cplus[i] > h: up_hit_idx = i
        if down_hit_idx is None and Cminus[i] > h: down_hit_idx = i
    return up_hit_idx, down_hit_idx

# ===================== 3. 資料處理核心 =====================

@st.cache_data
def process_data_pct(file, threshold_x_error, cusum_k, cusum_h):
    # 1. 讀取
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file, engine='openpyxl')
    except Exception as e:
        st.error(f"讀取失敗: {e}")
        st.stop()
        
    # 2. 欄位對照
    colmap = {
        "SALES_NAME": "SALES_NAME",
        "PRODUCT_NAME": "PRODUCT_NAME",
        "AREA_NAME": "AREA_NAME",
        "PP_GROUP_ID": "PP_GROUP_ID", # 新增產品群組
        "DONE_DATE": "DONE_YEAR_MON" if "DONE_YEAR_MON" in df.columns else "DONE_DATE",
        "REQUEST_DATE": "REQUEST_DATE",
        "BFC_QTY": "BFC_QTY",
        "SHIPMENT_QTY": "SHIPMENT_QTY",
    }
    
    # 建立標準化 dfn
    dfn = pd.DataFrame()
    for t, s in colmap.items():
        if s in df.columns: dfn[t] = df[s]
        else: dfn[t] = np.nan
            
    dfn["BFC_QTY"] = pd.to_numeric(dfn["BFC_QTY"], errors="coerce").fillna(0)
    dfn["SHIPMENT_QTY"] = pd.to_numeric(dfn["SHIPMENT_QTY"], errors="coerce")
    dfn["DONE_DATE"] = dfn["DONE_DATE"].apply(parse_date_robust)
    dfn["REQUEST_DATE"] = dfn["REQUEST_DATE"].apply(parse_request_month_end)
    
    done_yw = dfn["DONE_DATE"].apply(iso_year_week)
    dfn["DONE_YW"] = [yw_to_int(y, w) for y, w in done_yw]
    
    # 排除無效資料
    dfn = dfn[~dfn["SHIPMENT_QTY"].isna() & ~dfn["DONE_YW"].isna()].copy()
    
    # === 計算開始 ===
    dfn.sort_values(["DONE_YW", "DONE_DATE"], inplace=True)
    # 分組鍵加入 PP_GROUP_ID
    GROUP_KEYS = ["SALES_NAME", "PRODUCT_NAME", "AREA_NAME", "PP_GROUP_ID"]
    # 如果 Excel 沒這欄位，要防呆
    if dfn["PP_GROUP_ID"].isna().all():
        GROUP_KEYS.remove("PP_GROUP_ID")
    
    # A. 修訂頻率
    weekly_agg = dfn.groupby(GROUP_KEYS + ["DONE_YW"], dropna=False, as_index=False)["BFC_QTY"].sum()
    weekly_agg.sort_values(GROUP_KEYS + ["DONE_YW"], inplace=True)
    weekly_agg["PREV_QTY"] = weekly_agg.groupby(GROUP_KEYS)["BFC_QTY"].shift(1)
    weekly_agg["IS_REV"] = (weekly_agg["PREV_QTY"].notna()) & (weekly_agg["BFC_QTY"] != weekly_agg["PREV_QTY"])
    rev_counts = weekly_agg.groupby(GROUP_KEYS)["IS_REV"].sum().reset_index(name="修訂次數")
    
    # B. 產品層級指標
    latest = dfn.drop_duplicates(subset=GROUP_KEYS + ["DONE_YW"], keep="last").copy()
    pred = latest["BFC_QTY"].astype(float)
    act = latest["SHIPMENT_QTY"].astype(float)
    latest["ABS_PCT_ERR"] = np.where(act==0, np.nan, (pred-act).abs()/act)
    
    def calc_metrics(g):
        g = g.sort_values("DONE_YW")
        if g.empty: return pd.Series()

        start_yw = g.iloc[0]["DONE_YW"]
        sy, sw = int_to_yw(start_yw)
        actual_qty = g.iloc[-1]["SHIPMENT_QTY"]
        final_forecast = g.iloc[-1]["BFC_QTY"]
        
        # 1. 反應速度 (X) - 幾週內誤差壓到 20%
        bx = np.nan
        if actual_qty > 0:
            x_mask = g["ABS_PCT_ERR"] <= threshold_x_error
            if x_mask.any():
                f = g.loc[x_mask].iloc[0]
                fy, fw = int_to_yw(f["DONE_YW"])
                bx = weeks_diff(sy, sw, fy, fw)
        
        # 2. 最終準確率 (Y)
        final_acc_pct = 0.0
        if actual_qty > 0:
            err = abs(final_forecast - actual_qty) / actual_qty
            final_acc_pct = max(0.0, 1.0 - err) # 轉成百分比小數 (0~1)

        # 3. 回退偵測
        has_backslide = False
        if actual_qty > 0 and pd.notna(bx):
            ok_indices = g.index[g["ABS_PCT_ERR"] <= threshold_x_error]
            if len(ok_indices) > 0:
                first_idx = ok_indices[0]
                loc_idx = g.index.get_loc(first_idx)
                post_data = g.iloc[loc_idx+1:]
                bad_mask = post_data["ABS_PCT_ERR"] > threshold_x_error
                if bad_mask.any():
                    has_backslide = True

        # 4. CUSUM
        cusum_up = False
        cusum_down = False
        if actual_qty > 0 and len(g) > 1:
            g_temp = g.copy()
            g_temp["SPE"] = (g_temp["BFC_QTY"] - actual_qty) / actual_qty
            mu, sigma = robust_center_scale(g_temp["SPE"])
            g_temp["Z"] = ((g_temp["SPE"] - mu) / sigma).clip(-6, 6)
            up_idx, down_idx = two_sided_cusum(g_temp["Z"], k=cusum_k, h=cusum_h)
            if up_idx is not None: cusum_up = True
            if down_idx is not None: cusum_down = True
            
        return pd.Series({
            "實際銷量": actual_qty,
            "最終預測": final_forecast,
            "反應速度X": bx,
            "最終準確率Y": final_acc_pct, # 0.85 = 85%
            "是否回退": has_backslide,
            "CUSUM偏移(高估)": cusum_up,
            "CUSUM偏移(低估)": cusum_down
        })

    summary = latest.groupby(GROUP_KEYS, dropna=False).apply(calc_metrics).reset_index()
    summary = pd.merge(summary, rev_counts, on=GROUP_KEYS, how="left")
    summary["修訂次數"] = summary["修訂次數"].fillna(0)
    
    return summary

# ===================== 4. 介面呈現 =====================

uploaded_file = st.file_uploader("📂 請上傳 Excel 檔案", type=['xlsx', 'csv'])

if uploaded_file is not None:
    # 側邊欄
    st.sidebar.header("⚙️ 參數設定")
    cutoff_weeks = st.sidebar.slider("反應速度門檻 (週) - X軸", 4, 20, 8)
    cutoff_acc = st.sidebar.slider("準確率門檻 (%) - Y軸", 50, 100, 80) / 100.0
    thr_x_error = st.sidebar.number_input("反應誤差認定 (0.2=20%)", 0.05, 0.5, 0.2, 0.01)

    with st.spinner('🚀 運算中...'):
        df_res = process_data_pct(uploaded_file, thr_x_error, 0.5, 5.0)
        
    # 定義象限 (注意：現在 Y 越大越好，目標是左上角)
    def get_quadrant(row):
        x = row["反應速度X"]
        y = row["最終準確率Y"]
        
        x_pass = (pd.notna(x) and x <= cutoff_weeks)
        y_pass = (y >= cutoff_acc)
        
        if x_pass and y_pass: return "1.黃金區 (快且準)"
        elif not x_pass and y_pass: return "2.保守區 (慢但準)"
        elif x_pass and not y_pass: return "3.賭徒區 (快但不準)"
        else: return "4.問題區 (慢且不準)"

    df_res["所屬象限"] = df_res.apply(get_quadrant, axis=1)
    
    # 繪圖數值處理
    max_x_val = max(df_res["反應速度X"].max(), 25)
    if pd.isna(max_x_val): max_x_val = 25
    
    df_res["Plot_X"] = df_res["反應速度X"].fillna(max_x_val + 2)
    df_res["Plot_Y"] = df_res["最終準確率Y"]

    # ================= 🔍 多重篩選器 (連動版) =================
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 多重篩選條件")
    
    # 1. 區域篩選
    all_areas = sorted(df_res["AREA_NAME"].astype(str).unique())
    sel_area = st.sidebar.multiselect("1. 選擇區域", all_areas)
    
    # 資料先做第一層過濾，讓後面的選單只顯示剩下的選項
    df_step1 = df_res[df_res["AREA_NAME"].isin(sel_area)] if sel_area else df_res
    
    # 2. 業務篩選 (只顯示該區域的業務)
    avail_sales = sorted(df_step1["SALES_NAME"].astype(str).unique())
    sel_sales = st.sidebar.multiselect("2. 選擇業務", avail_sales)
    
    df_step2 = df_step1[df_step1["SALES_NAME"].isin(sel_sales)] if sel_sales else df_step1
    
    # 3. 產品群組篩選 (如果有這欄)
    if "PP_GROUP_ID" in df_res.columns:
        avail_groups = sorted(df_step2["PP_GROUP_ID"].astype(str).unique())
        sel_group = st.sidebar.multiselect("3. 選擇產品群組", avail_groups)
        df_step3 = df_step2[df_step2["PP_GROUP_ID"].isin(sel_group)] if sel_group else df_step2
    else:
        df_step3 = df_step2

    # 4. 產品名稱篩選
    avail_products = sorted(df_step3["PRODUCT_NAME"].astype(str).unique())
    sel_prod = st.sidebar.multiselect("4. 選擇產品", avail_products)
    
    # 最終篩選結果
    df_show = df_step3[df_step3["PRODUCT_NAME"].isin(sel_prod)] if sel_prod else df_step3

    # ================= 繪圖與明細 =================
    st.subheader(f"📈 業務象限圖 (目標：左上角)")
    st.markdown(f"**X軸**: 反應速度 (≦{cutoff_weeks}週 Pass) | **Y軸**: 最終準確率 (≧{int(cutoff_acc*100)}% Pass)")

    color_map = {
        "1.黃金區 (快且準)": "green",
        "2.保守區 (慢但準)": "orange",
        "3.賭徒區 (快但不準)": "purple",
        "4.問題區 (慢且不準)": "red"
    }
    
    fig = px.scatter(
        df_show, x="Plot_X", y="Plot_Y", color="所屬象限",
        hover_data=["SALES_NAME", "PRODUCT_NAME", "實際銷量", "最終預測", "AREA_NAME"],
        color_discrete_map=color_map,
        labels={"Plot_X": "反應速度X (週)", "Plot_Y": "最終準確率Y (%)"},
        height=600
    )
    
    fig.add_vline(x=cutoff_weeks, line_dash="dash", line_color="red", annotation_text=f"X={cutoff_weeks}")
    fig.add_hline(y=cutoff_acc, line_dash="dash", line_color="red", annotation_text=f"Y={int(cutoff_acc*100)}%")
    
    fig.update_xaxes(range=[-1, max_x_val+5], title_text="反應速度 (週) -> 越左越好")
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title_text="最終準確率 (%) -> 越上越好")
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader(f"📋 明細資料 (共 {len(df_show)} 筆)")
    
    df_table = df_show.drop(columns=["Plot_X", "Plot_Y"]).copy()
    df_table["最終準確率Y"] = df_table["最終準確率Y"].apply(lambda x: f"{x:.1%}")
    df_table["是否回退"] = df_table["是否回退"].apply(lambda x: "⚠️是" if x else "-")
    
    st.dataframe(df_table, use_container_width=True)

else:
    st.info("請上傳檔案")
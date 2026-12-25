import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ตั้งค่าหน้าเว็บ Dashboard
st.set_page_config(
    page_title="Sleep, Stress & Health Thailand Dashboard",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ส่วนหัวของ Dashboard
st.title("🌙 Dashboard: วิเคราะห์พฤติกรรม ความเครียด การนอน และภาระโรคในไทย")
st.caption("Mini Project 1 | เปรียบเทียบข้อมูลสังเคราะห์ (Kaggle, n=374) กับข้อมูลจริงของประเทศไทย (อสม., n=134,149 & รายงาน BOD พ.ศ. 2565)")

# โหลดข้อมูล
@st.cache_data
def load_sleep_data():
    df = pd.read_csv('Sleep_health_and_lifestyle_dataset.csv')
    df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')
    df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
    df['BMI Category'] = df['BMI Category'].replace({'Normal Weight': 'Normal'})
    return df

@st.cache_data
def load_vhv_data():
    try:
        return pd.read_csv('Thailand Village Health Volunteers Mental Health.csv')
    except FileNotFoundError:
        return None

# เทรนโมเดลสดและแคชไว้ (แก้ปัญหาเวอร์ชัน scikit-learn ไม่ตรงกันเมื่อโหลด .pkl)
@st.cache_resource
def load_model(df):
    df_m = df.copy()
    def group_sleep_quality(q):
        if q <= 6:
            return 'Low (<=6)'
        elif q <= 8:
            return 'Good (7-8)'
        else:
            return 'Excellent (9)'
    df_m['Sleep_Quality_Group'] = df_m['Quality of Sleep'].apply(group_sleep_quality)
    features = [
        'Gender', 'Age', 'Occupation', 'Sleep Duration',
        'Physical Activity Level', 'Stress Level', 'BMI Category',
        'Systolic', 'Diastolic', 'Heart Rate', 'Daily Steps'
    ]
    X = df_m[features].copy()
    y = df_m['Sleep_Quality_Group']
    encoders = {}
    for col in ['Gender', 'Occupation', 'BMI Category']:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X, y)
    return {'model': rf_model, 'encoders': encoders, 'features': features}

df_sleep = load_sleep_data()
df_vhv = load_vhv_data()
model_bundle = load_model(df_sleep)

# --- ข้อมูลสรุปจาก รายงานภาระโรคและการบาดเจ็บของประชากรไทย พ.ศ. 2565 (BOD 2022) ---
df_bod_le = pd.DataFrame({
    'Year': [2009, 2014, 2019, 2022],
    'LE (อายุคาดเฉลี่ยรวม)': [73.9, 74.9, 75.6, 74.3],
    'HALE (อายุสุขภาพดีรวม)': [66.2, 67.7, 68.7, 67.8],
    'LE ชาย': [70.5, 71.3, 71.9, 70.5],
    'LE หญิง': [77.3, 78.5, 79.5, 78.3]
})

df_bod_dalys = pd.DataFrame({
    'กลุ่มโรค': ['NCDs (โรคไม่ติดต่อเรื้อรัง)', 'Injuries (การบาดเจ็บ)', 'Infections & Others (โรคติดเชื้อ/อื่นๆ)'],
    'สัดส่วน (%)': [73, 15, 12]
})

df_bod_top5 = pd.DataFrame({
    'อันดับ': [1, 2, 3, 4, 5],
    'สาเหตุหลัก (ชาย)': ['หลอดเลือดสมอง', 'อุบัติเหตุทางถนน', 'หัวใจขาดเลือด', 'ตับแข็ง/ตับเรื้อรัง', 'เบาหวาน'],
    'ชาย (%)': [9.4, 9.0, 6.7, 5.1, 5.0],
    'สาเหตุหลัก (หญิง)': ['หลอดเลือดสมอง', 'เบาหวาน', 'ไตเรื้อรัง', 'อุบัติเหตุทางถนน', 'หัวใจขาดเลือด'],
    'หญิง (%)': [9.6, 8.0, 7.0, 4.7, 4.1]
})

# Sidebar สำหรับกรองข้อมูล
st.sidebar.header("🎛️ ตัวกรองข้อมูล (Filter)")
selected_genders = st.sidebar.multiselect(
    "เลือกเพศ",
    options=df_sleep['Gender'].unique().tolist(),
    default=df_sleep['Gender'].unique().tolist()
)
selected_occupations = st.sidebar.multiselect(
    "เลือกอาชีพ",
    options=df_sleep['Occupation'].unique().tolist(),
    default=df_sleep['Occupation'].unique().tolist()
)
age_range = st.sidebar.slider(
    "ช่วงอายุ (ปี)",
    int(df_sleep['Age'].min()),
    int(df_sleep['Age'].max()),
    (int(df_sleep['Age'].min()), int(df_sleep['Age'].max()))
)

# กรองข้อมูลตาม Sidebar
df_filtered = df_sleep[
    (df_sleep['Gender'].isin(selected_genders)) &
    (df_sleep['Occupation'].isin(selected_occupations)) &
    (df_sleep['Age'].between(age_range[0], age_range[1]))
]

# KPI Metrics Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("จำนวนกลุ่มตัวอย่าง (ที่กรอง)", f"{len(df_filtered)} คน", f"จากทั้งหมด {len(df_sleep)} คน")
k2.metric("ชั่วโมงนอนเฉลี่ย", f"{df_filtered['Sleep Duration'].mean():.1f} ชม./คืน" if len(df_filtered) > 0 else "-")
k3.metric("ระดับความเครียดเฉลี่ย", f"{df_filtered['Stress Level'].mean():.1f} / 10" if len(df_filtered) > 0 else "-")
k4.metric("HALE ประเทศไทย (ปี 2565)", "67.8 ปี", "-0.9 ปี จากปี 2562", delta_color="inverse")

st.divider()

# แบ่งแท็บการใช้งาน Dashboard
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. ภาพรวมพฤติกรรม & การนอน",
    "🇹🇭 2. ข้อมูลจริงประเทศไทย (อสม. & BOD)",
    "🤖 3. พยากรณ์คุณภาพการนอน",
    "📋 4. ตารางข้อมูลดิบ"
])

with tab1:
    st.subheader("ความสัมพันธ์ระหว่างความเครียด พฤติกรรม และคุณภาพการนอน (Kaggle Dataset)")
    col1, col2 = st.columns(2)
    with col1:
        fig_scatter = px.scatter(
            df_filtered,
            x='Stress Level',
            y='Sleep Duration',
            color='Sleep Disorder',
            size='Quality of Sleep',
            hover_data=['Age', 'Occupation', 'BMI Category', 'Heart Rate'],
            title='ระดับความเครียด vs ระยะเวลาการนอน (แยกตามภาวะผิดปกติ)',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col2:
        occ_avg = df_filtered.groupby('Occupation')[['Sleep Duration', 'Quality of Sleep', 'Stress Level']].mean().reset_index()
        occ_avg = occ_avg.sort_values('Sleep Duration', ascending=True)
        fig_occ = px.bar(
            occ_avg,
            x='Sleep Duration',
            y='Occupation',
            color='Stress Level',
            color_continuous_scale='RdYlGn_r',
            orientation='h',
            title='ชั่วโมงการนอนเฉลี่ยและระดับความเครียดแยกตามอาชีพ'
        )
        st.plotly_chart(fig_occ, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig_box = px.box(
            df_filtered,
            x='BMI Category',
            y='Quality of Sleep',
            color='BMI Category',
            title='การกระจายของคะแนนคุณภาพการนอนแยกตาม BMI'
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col4:
        num_cols = ['Age', 'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level', 'Stress Level', 'Systolic', 'Diastolic', 'Heart Rate', 'Daily Steps']
        corr = df_filtered[num_cols].corr()
        fig_heat = px.imshow(
            corr,
            text_auto='.2f',
            color_continuous_scale='RdBu_r',
            zmin=-1,
            zmax=1,
            title='Correlation Heatmap ปัจจัยด้านพฤติกรรมและสุขภาพ'
        )
        st.plotly_chart(fig_heat, use_container_width=True)

with tab2:
    st.subheader("เชื่อมโยงสู่บริบทจริงของประเทศไทย (ข้อมูล อสม. และรายงานภาระโรค BOD 2565)")
    c1, c2 = st.columns(2)
    with c1:
        fig_le = go.Figure()
        fig_le.add_trace(go.Scatter(x=df_bod_le['Year'], y=df_bod_le['LE (อายุคาดเฉลี่ยรวม)'], mode='lines+markers+text',
                                    name='LE (อายุคาดเฉลี่ย)', text=df_bod_le['LE (อายุคาดเฉลี่ยรวม)'], textposition='top center'))
        fig_le.add_trace(go.Scatter(x=df_bod_le['Year'], y=df_bod_le['HALE (อายุสุขภาพดีรวม)'], mode='lines+markers+text',
                                    name='HALE (อายุคาดเฉลี่ยมีสุขภาพดี)', text=df_bod_le['HALE (อายุสุขภาพดีรวม)'], textposition='bottom center'))
        fig_le.update_layout(title='แนวโน้มอายุคาดเฉลี่ย (LE) และอายุสุขภาพดี (HALE) ของไทย', xaxis_title='ปี ค.ศ.', yaxis_title='ปี', yaxis_range=[63, 79])
        st.plotly_chart(fig_le, use_container_width=True)

    with c2:
        fig_pie = px.pie(
            df_bod_dalys,
            names='กลุ่มโรค',
            values='สัดส่วน (%)',
            title='สัดส่วนการสูญเสียปีสุขภาวะ (DALYs) ของไทย ปี 2565 (20.5 ล้านปี)',
            color_discrete_sequence=['#e74c3c', '#f39c12', '#3498db']
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("#### 5 อันดับสาเหตุหลักของการสูญเสียปีสุขภาวะ (DALYs) ในไทย ปี 2565")
    st.dataframe(df_bod_top5, use_container_width=True, hide_index=True)

    if df_vhv is not None:
        st.markdown("#### ข้อมูลการคัดกรองความเครียด (ST5) จาก อสม. ไทย (n = 134,149)")
        st5_counts = df_vhv['ST5'].value_counts().reset_index()
        st5_counts.columns = ['ระดับความเครียด (ST5)', 'จำนวน (คน)']
        fig_st5 = px.bar(st5_counts, x='ระดับความเครียด (ST5)', y='จำนวน (คน)', color='ระดับความเครียด (ST5)',
                         title='การกระจายระดับความเครียด ST5 ในกลุ่ม อสม. ไทย')
        st.plotly_chart(fig_st5, use_container_width=True)
    else:
        st.info("หากต้องการแสดงกราฟข้อมูล อสม. ไทย ให้นำไฟล์ `Thailand Village Health Volunteers Mental Health.csv` มาวางไว้ในโฟลเดอร์เดียวกับ `app.py`")

with tab3:
    st.subheader("🤖 ทดลองพยากรณ์ระดับคุณภาพการนอนของคุณ")
    model = model_bundle['model']
    encoders = model_bundle['encoders']
    with st.form("prediction_form"):
        p1, p2, p3 = st.columns(3)
        gender = p1.selectbox("เพศ", ['Male', 'Female'])
        age = p2.number_input("อายุ (ปี)", 18, 80, 28)
        occupation = p3.selectbox("อาชีพ", df_sleep['Occupation'].unique().tolist())

        sleep_dur = p1.slider("ชั่วโมงการนอนเฉลี่ย / คืน", 4.0, 10.0, 6.5, 0.1)
        activity = p2.slider("กิจกรรมทางกาย (นาที / วัน)", 10, 120, 45)
        stress = p3.slider("ระดับความเครียด (1 = น้อยสุด, 10 = มากสุด)", 1, 10, 6)

        bmi = p1.selectbox("BMI Category", ['Normal', 'Overweight', 'Obese'])
        systolic = p2.number_input("ความดันตัวบน (Systolic)", 90, 180, 120)
        diastolic = p3.number_input("ความดันตัวล่าง (Diastolic)", 60, 120, 80)

        hr = p1.number_input("อัตราการเต้นหัวใจ (bpm)", 50, 120, 72)
        steps = p2.number_input("จำนวนก้าวเดิน / วัน", 1000, 20000, 6000)

        submitted = st.form_submit_button("🔮 พยากรณ์คุณภาพการนอน")

    if submitted:
        input_data = pd.DataFrame([{
            'Gender': encoders['Gender'].transform([gender])[0],
            'Age': age,
            'Occupation': encoders['Occupation'].transform([occupation])[0],
            'Sleep Duration': sleep_dur,
            'Physical Activity Level': activity,
            'Stress Level': stress,
            'BMI Category': encoders['BMI Category'].transform([bmi])[0],
            'Systolic': systolic,
            'Diastolic': diastolic,
            'Heart Rate': hr,
            'Daily Steps': steps
        }])
        pred = model.predict(input_data)[0]
        probs = model.predict_proba(input_data)[0]
        prob_df = pd.DataFrame({'ระดับคุณภาพการนอน': model.classes_, 'ความน่าจะเป็น (%)': probs * 100})

        if pred == 'Excellent (9)':
            st.success(f"ผลการพยากรณ์: **{pred}** — คุณภาพการนอนของคุณอยู่ในเกณฑ์ดีเยี่ยม! 🌟")
        elif pred == 'Good (7-8)':
            st.info(f"ผลการพยากรณ์: **{pred}** — คุณภาพการนอนอยู่ในเกณฑ์ดี")
        else:
            st.error(f"ผลการพยากรณ์: **{pred}** — คุณภาพการนอนอยู่ในเกณฑ์ต่ำ ควรปรับลดความเครียดและเพิ่มชั่วโมงการนอน")

        fig_prob = px.bar(prob_df, x='ระดับคุณภาพการนอน', y='ความน่าจะเป็น (%)', color='ระดับคุณภาพการนอน',
                          title='ความน่าจะเป็นของแต่ละระดับคุณภาพการนอน')
        st.plotly_chart(fig_prob, use_container_width=True)

with tab4:
    st.subheader("ตารางข้อมูลหลังการกรอง (Filtered Data)")
    st.dataframe(df_filtered, use_container_width=True)

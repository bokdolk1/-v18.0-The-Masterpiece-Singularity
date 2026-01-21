import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
from datetime import datetime
import requests
import xml.etree.ElementTree as ET

# --- [1. 시스템 설정: 화이트 & 블랙 순정 테마] ---
st.set_page_config(page_title="v18.0 Singularity", layout="wide")

st.markdown("""
    <style>
    /* 전체 배경: 순백색 */
    .stApp { background-color: #ffffff; color: #000000; font-family: 'sans-serif'; }
    
    /* 제목: 깔끔한 검정 */
    h1 { 
        color: #000000; 
        font-weight: 900; 
        border-bottom: 3px solid #000000;
        padding-bottom: 15px;
    }
    
    /* 입력창: 기본 스타일 */
    .stTextInput>div>div>input { 
        background-color: #f0f2f6; 
        color: #000000; 
        border: 1px solid #ccc; 
    }
    
    /* 버튼: 검정 배경 + 흰 글씨 (클래식) */
    .stButton>button { 
        background-color: #000000; 
        color: #ffffff; 
        font-weight: bold; 
        border-radius: 5px; 
        height: 3.5em; 
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #333333;
        color: #ffffff;
    }
    
    /* 결과 박스 (메트릭): 깔끔한 회색 테두리 */
    .stMetric {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        padding: 15px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
        border-radius: 8px;
    }
    div[data-testid="stMetricValue"] { color: #000000 !important; }
    div[data-testid="stMetricLabel"] { color: #555555 !important; }
    
    /* 테이블 스타일링 */
    thead tr th:first-child {display:none}
    tbody th {display:none}
    </style>
    """, unsafe_allow_html=True)

# --- [2. 진짜 차분한 명상 음악 엔진] ---
def play_calm_piano():
    # 검증된 아주 느리고 차분한 피아노 곡 (SoundHelix-Song-16)
    calm_url = "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-16.mp3"
    
    with st.sidebar:
        st.markdown("### 🎹 BGM 설정")
        bgm_on = st.checkbox("차분한 피아노 음악 켜기", value=True)
        if bgm_on:
            st.markdown(f"""
                <audio autoplay loop><source src="{calm_url}" type="audio/mp3"></audio>
                <div style='color:#666; font-size:0.8rem; margin-top:5px;'>♪ 마음이 편안해지는 연주 중</div>
                """, unsafe_allow_html=True)

play_calm_piano()

# --- [3. 스마트 한글 검색 엔진 (Singularity급)] ---
def get_stock_code_smart(name):
    """네이버 자동완성 API를 사용하여 '삼전'이라고 쳐도 '삼성전자'를 찾아냄"""
    try:
        # 1. 숫자 6자리만 들어오면 바로 반환
        if name.isdigit() and len(name) == 6:
            return name
            
        # 2. 네이버 모바일 자동완성 API 활용 (정확도 최상)
        url = f"https://ac.finance.naver.com/ac?_q_enc=euc-kr&st=1&r_format=json&q={name}"
        res = requests.get(url, timeout=3).json()
        
        if res['items']:
            # 가장 첫 번째 검색 결과의 코드 반환
            return res['items'][0][0][0][0]
    except:
        pass
    return None

@st.cache_data(ttl=600)
def get_singularity_data(user_input):
    code = get_stock_code_smart(user_input)
    if not code:
        return None, "종목을 찾을 수 없습니다. (정확한 한글명이나 코드를 입력하세요)"
    
    # 네이버 시세 데이터 (XML 파싱)
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count=1200&requestType=0"
    try:
        res = requests.get(url, timeout=5)
        root = ET.fromstring(res.text)
        data = [item.get('data').split('|') for item in root.findall('.//item')]
        
        df = pd.DataFrame(data, columns=['ds', 'Open', 'High', 'Low', 'Close', 'Volume'])
        df['ds'] = pd.to_datetime(df['ds'])
        df['y'] = df['Close'].astype(float)
        
        # Singularity급 내부 연산 (화면엔 안 보여도 뒤에서 계산함)
        df['ma5'] = df['y'].rolling(window=5).mean()
        df['ma20'] = df['y'].rolling(window=20).mean()
        df['std'] = df['y'].rolling(window=20).std()
        df['upper'] = df['ma20'] + (df['std'] * 2)
        df['lower'] = df['ma20'] - (df['std'] * 2)
        
        df = df.ffill().bfill()
        
        return df, code
    except Exception as e:
        return None, f"데이터 통신 오류: {str(e)}"

# --- [4. 메인 화면: v13.5 스타일 깔끔한 리포트] ---
st.title("🏆 [한계 돌파] v18.0: The Masterpiece : Singularity")
st.write("모든 군더더기를 뺀 **순정 화이트 테마**와 **스마트 한글 검색**이 적용되었습니다.")

input_name = st.text_input("분석할 종목명을 입력하세요 (예: 삼성전자, 카카오)", value="삼성전자")

if st.button("Singularity 분석 시작"):
    df, result = get_singularity_data(input_name)
    
    if df is not None:
        with st.spinner(f"코드 [{result}] 정밀 시뮬레이션 중..."):
            # Prophet 모델 가동
            m = Prophet(changepoint_prior_scale=0.15, daily_seasonality=True)
            # 보조지표 학습
            for col in ['ma5', 'ma20', 'upper', 'lower']:
                m.add_regressor(col)
            
            m.fit(df)
            
            future = m.make_future_dataframe(periods=365)
            for col in ['ma5', 'ma20', 'upper', 'lower']:
                future[col] = df[col].iloc[-1]
            
            forecast = m.predict(future)
            
            last_price = df['y'].iloc[-1]
            pred_price = forecast['yhat'].iloc[-1]
            ror = ((pred_price - last_price) / last_price) * 100
            
            # --- [v13.5 스타일 리포트] ---
            st.markdown(f"### 📈 [{input_name}] 분석 결과 보고서")
            
            # 1. 핵심 지표 (깔끔한 메트릭)
            col1, col2, col3 = st.columns(3)
            col1.metric("현재 주가", f"{int(last_price):,}원")
            col2.metric("1년 뒤 예상가", f"{int(pred_price):,}원")
            col3.metric("예상 수익률", f"{ror:+.2f}%", delta=f"{ror:+.2f}%")
            
            # 2. 시각화 (White 테마 차트)
            fig = go.Figure()
            # 실제 주가 (검정)
            fig.add_trace(go.Scatter(x=df['ds'], y=df['y'], name='실제 주가', line=dict(color='#000000', width=1.5)))
            # 예측 주가 (빨강)
            fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name='AI 예측', line=dict(color='#ff0000', width=2)))
            # 예측 범위 (회색 음영)
            fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], line_color='rgba(0,0,0,0)', showlegend=False))
            fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], fill='tonexty', fillcolor='rgba(0,0,0,0.1)', line_color='rgba(0,0,0,0)', name='예측 범위'))
            
            fig.update_layout(
                template="plotly_white", # 순정 화이트 템플릿
                hovermode="x unified",
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # 3. 상세 예측표 (사용자님이 원하시던 방식)
            st.markdown("#### 📅 기간별 상세 예측표")
            timeline_data = []
            for days, label in zip([1, 7, 30, 90, 180, 365], ["내일", "1주 뒤", "1달 뒤", "3달 뒤", "6개월 뒤", "1년 뒤"]):
                idx = len(df) + days - 1
                if idx < len(forecast):
                    val = forecast.iloc[idx]['yhat']
                    diff = ((val - last_price) / last_price) * 100
                    
                    # 투자 의견
                    if diff > 10: reco = "🔥 강력 매수"
                    elif diff > 0: reco = "📈 매수"
                    else: reco = "✋ 관망"
                    
                    timeline_data.append([label, f"{int(val):,}원", f"{diff:+.2f}%", reco])
            
            # 깔끔한 데이터프레임 테이블 출력
            st.table(pd.DataFrame(timeline_data, columns=["시점", "AI 예상가", "수익률", "투자 의견"]))
            
    else:
        st.error(result)
        st.info("💡 팁: '삼성'이라고만 쳐도 자동으로 '삼성전자'를 찾아줍니다.")
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Game Emotion Adaptation Engine",
    page_icon="🎮",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────
# MODEL DEFINITION
# ─────────────────────────────────────────
class EmotionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=96,
                 num_layers=2, num_classes=4, dropout=0.35):
        super(EmotionLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        self.attention = nn.Linear(hidden_size, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 48), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(48, num_classes)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)
        return self.classifier(context)

@st.cache_resource
def load_model():
    feature_cols = joblib.load(os.path.join(BASE_DIR, 'models', 'feature_cols.pkl'))
    scaler       = joblib.load(os.path.join(BASE_DIR, 'models', 'scaler.pkl'))
    model        = EmotionLSTM(input_size=len(feature_cols))
    model.load_state_dict(torch.load(
        os.path.join(BASE_DIR, 'models', 'best_model.pth'),
        map_location='cpu'))
    model.eval()
    return model, scaler, feature_cols

model, scaler, feature_cols = load_model()

EMOTION_NAMES   = ['bored', 'flow', 'frustrated', 'overwhelmed']
EMOTION_COLORS  = {'flow': '#2ecc71', 'bored': '#95a5a6',
                   'frustrated': '#e74c3c', 'overwhelmed': '#e67e22'}
EMOTION_EMOJIS  = {'flow': '🟢', 'bored': '⚪',
                   'frustrated': '🔴', 'overwhelmed': '🟠'}
DIFFICULTY_ADVICE = {
    'flow':        ("Perfect Balance", "Player is in the zone. Keep difficulty steady."),
    'bored':       ("Too Easy",        "Player is disengaged. Increase difficulty now!"),
    'frustrated':  ("Too Hard",        "Player is struggling. Reduce difficulty slightly."),
    'overwhelmed': ("Way Too Hard",    "Player is lost. Reduce difficulty significantly!")
}

# ─────────────────────────────────────────
# CORE: BUILD SEQUENCE FROM 1 EVENT
# ─────────────────────────────────────────
def build_sequence_from_event(rt, acc, pause, clicks, misses, score_d, seq_len=30):
    """
    Given one behavioral snapshot, build a realistic
    30-event sequence by adding natural variation around it.
    This simulates the recent history a player would have.
    """
    np.random.seed(42)
    rows = []
    cumulative = 0

    for i in range(seq_len):
        # Add slight noise to simulate natural variation
        noise = 0.05 * (i / seq_len)   # noise increases slightly over time
        r = {
            'reaction_time_ms':  max(50,  rt    + np.random.normal(0, rt * 0.08 + noise)),
            'accuracy':          np.clip(acc   + np.random.normal(0, 0.05 + noise), 0, 1),
            'pause_duration_ms': max(0,   pause + np.random.normal(0, pause * 0.10 + noise)),
            'click_speed':       max(0.5, clicks+ np.random.normal(0, 0.2 + noise)),
            'miss_streak':       max(0, int(misses + np.random.normal(0, 0.5))),
            'score_delta':       score_d + np.random.normal(0, abs(score_d) * 0.1 + 1),
        }
        cumulative += r['score_delta']
        r['cumulative_score'] = cumulative
        rows.append(r)

    df = pd.DataFrame(rows)
    base_cols = ['reaction_time_ms', 'accuracy', 'pause_duration_ms',
                 'click_speed', 'miss_streak', 'score_delta']

    for col in base_cols:
        df[f'{col}_mean10'] = df[col].rolling(10, min_periods=1).mean()
        df[f'{col}_std10']  = df[col].rolling(10, min_periods=1).std().fillna(0)
        df[f'{col}_min10']  = df[col].rolling(10, min_periods=1).min()
        df[f'{col}_max10']  = df[col].rolling(10, min_periods=1).max()

    df['reaction_trend'] = df['reaction_time_ms'].diff().rolling(5, min_periods=1).mean().fillna(0)
    df['miss_momentum']  = df['miss_streak'].rolling(5, min_periods=1).sum()
    df['accuracy_trend'] = df['accuracy'].diff().rolling(5, min_periods=1).mean().fillna(0)
    df['score_momentum'] = df['score_delta'].rolling(8, min_periods=1).sum()

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    seq = df[feature_cols].values.astype(np.float32)
    seq_scaled = scaler.transform(seq)
    return torch.FloatTensor(seq_scaled).unsqueeze(0), df

def predict_emotion(seq_tensor):
    with torch.no_grad():
        output = model(seq_tensor)
        probs  = torch.softmax(output, dim=1).numpy()[0]
        pred   = EMOTION_NAMES[np.argmax(probs)]
    return pred, probs

# ─────────────────────────────────────────
# PRESET SCENARIOS
# ─────────────────────────────────────────
PRESETS = {
    "🟢 Flow State":      dict(rt=450, acc=0.78, pause=220, clicks=3.2, misses=1,  score=12),
    "⚪ Bored":           dict(rt=650, acc=0.88, pause=480, clicks=1.9, misses=0,  score=6),
    "🔴 Frustrated":      dict(rt=300, acc=0.45, pause=180, clicks=4.8, misses=4,  score=-3),
    "🟠 Overwhelmed":     dict(rt=200, acc=0.28, pause=700, clicks=6.0, misses=7,  score=-12),
}

# ─────────────────────────────────────────
# UI
# ─────────────────────────────────────────
st.title("🎮 Game Emotion Adaptation Engine")
st.markdown("*Detects player emotional state from a single behavioral snapshot — no camera, no mic*")
st.divider()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", "LSTM + Attention")
col2.metric("Test Accuracy", "78%")
col3.metric("Emotions", "4 Classes")
col4.metric("Events Needed", "1 Snapshot")
st.divider()

# ── Preset buttons ──
st.subheader("⚡ Quick Test — Try a Preset")
st.markdown("Click any preset to instantly load a realistic player scenario:")

p1, p2, p3, p4 = st.columns(4)
preset_selected = None
if p1.button("🟢 Flow State",   use_container_width=True): preset_selected = "🟢 Flow State"
if p2.button("⚪ Bored",        use_container_width=True): preset_selected = "⚪ Bored"
if p3.button("🔴 Frustrated",   use_container_width=True): preset_selected = "🔴 Frustrated"
if p4.button("🟠 Overwhelmed",  use_container_width=True): preset_selected = "🟠 Overwhelmed"

if preset_selected:
    st.session_state['preset'] = PRESETS[preset_selected]

preset = st.session_state.get('preset', PRESETS["🟢 Flow State"])

st.divider()

# ── Manual input ──
st.subheader("🎛️ Or Manually Set Player Behavior")
st.markdown("Adjust sliders to describe the player's current behavioral state:")

c1, c2, c3 = st.columns(3)
with c1:
    rt     = st.slider("⏱ Reaction Time (ms)",   50,   1200, preset['rt'])
    acc    = st.slider("🎯 Accuracy",             0.0,  1.0,  preset['acc'])
with c2:
    pause  = st.slider("⏸ Pause Duration (ms)",  0,    1500, preset['pause'])
    clicks = st.slider("🖱 Click Speed (/sec)",   0.5,  10.0, preset['clicks'])
with c3:
    misses = st.slider("❌ Miss Streak",          0,    15,   preset['misses'])
    score  = st.slider("📊 Score Delta",          -30,  30,   preset['score'])

st.divider()

# ── Predict ──
if st.button("🧠 Detect Emotion", use_container_width=True):
    seq_tensor, seq_df = build_sequence_from_event(rt, acc, pause, clicks, misses, score)
    emotion, probs = predict_emotion(seq_tensor)
    title, advice  = DIFFICULTY_ADVICE[emotion]
    color = EMOTION_COLORS[emotion]
    emoji = EMOTION_EMOJIS[emotion]

    st.subheader("🧠 Detection Result")
    r1, r2, r3 = st.columns([2, 2, 3])

    with r1:
        st.markdown(f"""
        <div style='background:{color}22; border-left:6px solid {color};
                    padding:24px; border-radius:10px; text-align:center'>
            <div style='font-size:48px'>{emoji}</div>
            <h2 style='color:{color}; margin:8px 0'>{emotion.upper()}</h2>
            <p style='font-size:15px; margin:0'><b>{title}</b></p>
        </div>
        """, unsafe_allow_html=True)

    with r2:
        st.markdown(f"""
        <div style='background:#1e1e2e; padding:24px;
                    border-radius:10px; height:100%'>
            <h4 style='margin:0 0 12px 0'>🎮 Difficulty Advice</h4>
            <p style='font-size:15px'>{advice}</p>
            <hr>
            <p style='font-size:13px; color:#888'>
            Confidence: <b style='color:{color}'>{max(probs)*100:.1f}%</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

    with r3:
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor('#1e1e2e')
        ax.set_facecolor('#1e1e2e')
        colors = [EMOTION_COLORS[e] for e in EMOTION_NAMES]
        bars = ax.barh(EMOTION_NAMES, probs, color=colors, edgecolor='none')
        ax.set_xlim(0, 1)
        ax.set_xlabel('Confidence', color='white')
        ax.tick_params(colors='white')
        ax.spines[:].set_visible(False)
        for bar, prob in zip(bars, probs):
            ax.text(bar.get_width() + 0.02,
                    bar.get_y() + bar.get_height()/2,
                    f'{prob*100:.1f}%', va='center',
                    fontsize=10, color='white')
        plt.tight_layout()
        st.pyplot(fig)

    # Behavioral timeline
    st.subheader("📈 Simulated Behavioral Context")
    st.caption("This shows the 30-event context window built from your snapshot")

    fig2, axes = plt.subplots(1, 3, figsize=(14, 3))
    fig2.patch.set_facecolor('#1e1e2e')

    plots = [
        ('reaction_time_ms', 'Reaction Time (ms)', 'steelblue'),
        ('accuracy',         'Accuracy',           '#2ecc71'),
        ('miss_streak',      'Miss Streak',         '#e74c3c'),
    ]
    for ax, (col, title, c) in zip(axes, plots):
        ax.set_facecolor('#1e1e2e')
        ax.plot(seq_df[col], color=c, linewidth=1.5)
        ax.set_title(title, color='white', fontsize=11)
        ax.tick_params(colors='white')
        ax.spines[:].set_color('#444')

    plt.tight_layout()
    st.pyplot(fig2)
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pickle, numpy as np, os, json, hashlib
from datetime import datetime
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
 
app = Flask(__name__)
app.secret_key = 'spirovision_secret_2024'
 
# ═══════════════════════
# LOAD MODELS
# ═══════════════════════
def load_pkl(folder, names):
    for name in names:
        path = os.path.join('model', folder, name)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
    return None
 
model_vt = load_pkl('vt', ['model_vt.pkl'])
model_fv = load_pkl('fv', ['model_fv.pkl'])
model_ft = load_pkl('ft', ['model_ft.pkl'])
le = (load_pkl('vt', ['label_encoder_vt.pkl']) or
      load_pkl('fv', ['label_encoder_fv.pkl']) or
      load_pkl('ft', ['label_encoder_ft.pkl']))
 
print("\n=== SpiroVision AI ===")
print("VT:", "LOADED" if model_vt else "NOT FOUND")
print("FV:", "LOADED" if model_fv else "NOT FOUND")
print("FT:", "LOADED" if model_ft else "NOT FOUND")
print("LE:", "LOADED" if le else "NOT FOUND")
print("=====================\n")
 
# ═══════════════════════
# USER DB
# ═══════════════════════
USERS_FILE   = 'users.json'
HISTORY_FILE = 'history.json'
 
def load_json(f):
    return json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}
 
def save_json(data, f):
    with open(f, 'w', encoding='utf-8') as fp:
        json.dump(data, fp, indent=2)
 
def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()
 
# ═══════════════════════
# PREDICTION ENGINE
# ═══════════════════════
def predict_disease(fev1, fvc, age, smoke=0):
    ratio = fev1 / fvc if fvc > 0 else 0
    k = ratio * 0.06 + 0.02
    t = np.linspace(0, 12, 1200)
    v = np.clip(fvc * (1 - np.exp(-k * t * 7)), 0, fvc)
    f = np.clip(np.gradient(v, t), 0, None)
 
    area_under   = round(float(np.trapz(v, t)), 4)
    max_flow     = round(float(f.max()), 4)
    end_flow     = round(float(f[-1]), 4)
    mid_flow     = round(float(np.interp(6.0, t, f)), 4)
    mid_volume   = round(float(np.interp(6.0, t, v)), 4)
    end_volume   = round(float(v[-1]), 4)
    rise_speed   = round(float(f.max() / (t[f.argmax()] + 0.001)), 4)
    peak_vol     = round(float(v[f.argmax()]), 4)
    flow_drop    = round(float(f.max() - f[-1]), 4)
    concavity    = round(float(f.mean() - f[len(f)//2]), 4)
    time_to_peak = round(float(t[f.argmax()]), 4)
    flow_at_1sec = round(float(np.interp(1.0, t, f)), 4)
    flow_at_3sec = round(float(np.interp(3.0, t, f)), 4)
    decay_rate   = round((max_flow - end_flow) / 12.0, 4)
 
    base = {'FEV1': fev1, 'FVC': fvc, 'FEV1_FVC_ratio': round(ratio, 4)}
 
    X_vt = pd.DataFrame([{**base,
        'max_volume': round(float(v.max()), 4),
        'rise_speed': rise_speed,
        'end_volume': end_volume,
        'mid_volume': mid_volume,
        'area_under': area_under,
    }])
    X_fv = pd.DataFrame([{**base,
        'max_flow': max_flow, 'peak_vol': peak_vol,
        'area_under': area_under, 'end_flow': end_flow,
        'mid_flow': mid_flow, 'flow_drop': flow_drop, 'concavity': concavity,
    }])
    X_ft = pd.DataFrame([{**base,
        'max_flow': max_flow, 'time_to_peak': time_to_peak,
        'area_under': area_under, 'end_flow': end_flow,
        'mid_flow': mid_flow, 'flow_at_1sec': flow_at_1sec,
        'flow_at_3sec': flow_at_3sec, 'decay_rate': decay_rate,
    }])
 
    model = model_vt or model_fv or model_ft
    X     = X_vt if model_vt else X_fv if model_fv else X_ft
 
    if model and le:
        try:
            pred       = model.predict(X)[0]
            prob       = model.predict_proba(X)[0]
            disease    = le.inverse_transform([pred])[0]
            confidence = round(float(prob.max()) * 100, 1)
        except Exception as e:
            print("Predict error:", e)
            disease, confidence = _rule_based(ratio), 80.0
    else:
        disease, confidence = _rule_based(ratio), 80.0
 
    disease_display = disease.replace('_', ' ')
    info  = _stage_info(disease)
    risks = _risk_timeline(ratio, age)
 
    return {
        'disease':    disease_display,
        'confidence': confidence,
        'ratio':      round(ratio, 3),
        'fev1':       round(fev1, 2),
        'fvc':        round(fvc, 2),
        'stage':      info['stage'],
        'stage_pct':  info['stage_pct'],
        'color':      info['color'],
        'advice':     info['advice'],
        'risks':      risks,
    }
 
def _rule_based(ratio):
    if ratio >= 0.75: return 'Normal'
    if ratio >= 0.65: return 'Mild_COPD'
    if ratio >= 0.45: return 'Moderate_COPD'
    return 'Severe_COPD'
 
def _stage_info(d):
    m = {
        'Normal':        {'stage': 'Healthy Lungs — No Disease Detected',  'stage_pct': 5,  'color': 'green',
                          'advice': 'Your lungs are healthy. Exercise regularly and avoid smoking.'},
        'Mild_COPD':     {'stage': 'Stage 1 — Mild COPD',                  'stage_pct': 30, 'color': 'amber',
                          'advice': 'Mild airflow limitation detected. Quit smoking. Consult a doctor soon.'},
        'Moderate_COPD': {'stage': 'Stage 2 — Moderate COPD',              'stage_pct': 65, 'color': 'orange',
                          'advice': 'Moderate obstruction. Bronchodilator medication needed. See a specialist.'},
        'Severe_COPD':   {'stage': 'Stage 3 — Severe COPD',                'stage_pct': 95, 'color': 'red',
                          'advice': 'Severe obstruction. Urgent specialist consultation required immediately.'},
    }
    return m.get(d, m['Normal'])
 
def _risk_timeline(ratio, age):
    base = 5 if ratio >= 0.75 else 15 if ratio >= 0.65 else 35 if ratio >= 0.45 else 55
    af   = 1.0 + (age - 40) * 0.01 if age > 40 else 1.0
    result = []
    for y in range(1, 6):
        pct = min(95, round(base * af + y * base * 0.35))
        label = 'Low' if pct < 25 else 'Medium' if pct < 50 else 'High'
        result.append({'year': y, 'pct': pct, 'label': label})
    return result
 
# ═══════════════════════
# CHATBOT
# ═══════════════════════
CHAT = {
    'copd':      'COPD is Chronic Obstructive Pulmonary Disease — a progressive lung condition. FEV1/FVC below 0.70 confirms obstruction.',
    'fev1':      'FEV1 is Forced Expiratory Volume in 1 second. Normal is above 80% of predicted. Lower values mean airflow obstruction.',
    'fvc':       'FVC is Forced Vital Capacity — total air you can exhale. Normal adult range is 3.5 to 5.5 litres.',
    'ratio':     'FEV1/FVC ratio is the key COPD marker. Normal is above 0.75. Below 0.70 means obstruction. Below 0.45 is severe.',
    'symptom':   'COPD symptoms include: shortness of breath, chronic cough, wheezing, chest tightness, and frequent infections.',
    'treatment': 'COPD treatment: bronchodilators, corticosteroids, oxygen therapy, pulmonary rehabilitation, and quitting smoking.',
    'improve':   'Improve lung health: quit smoking, exercise daily, avoid air pollution, do breathing exercises, and stay hydrated.',
    'exercise':  'Best exercises: pursed lip breathing, diaphragmatic breathing, walking 30 minutes daily, yoga breathing.',
    'smoking':   'Smoking is the number one cause of COPD. Quitting at any stage significantly slows disease progression.',
    'stage':     'COPD has 4 stages: Mild (FEV1/FVC < 0.70), Moderate (FEV1 < 80%), Severe (FEV1 < 50%), Very Severe (FEV1 < 30%).',
    'diet':      'For lung health eat: berries, leafy greens, nuts, omega-3 fish. Avoid processed food. Stay well hydrated.',
    'normal':    'Normal lung function means FEV1/FVC above 0.75 and FVC within predicted range for your age and height.',
    'fev':       'FEV1 is Forced Expiratory Volume in 1 second. It measures how much air you can blow out in 1 second.',
    'breath':    'Breathing exercises help: try 4-7-8 breathing, pursed lip breathing, or diaphragmatic breathing daily.',
    'age':       'Lung function naturally declines about 1% per year after age 25. Smoking greatly accelerates this decline.',
    'medicine':  'Common COPD medicines: Salbutamol (reliever), Tiotropium (long-acting), Fluticasone (steroid inhaler).',
}
 
# ═══════════════════════
# ROUTES
# ═══════════════════════
@app.route('/')
def index():
    return render_template('index.html',
                           name=session.get('name', 'Guest'),
                           username=session.get('username', ''))
 
@app.route('/login')
def login_page():
    return render_template('login.html')
 
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))
 
@app.route('/api/login', methods=['POST'])
def api_login():
    d = request.get_json()
    users = load_json(USERS_FILE)
    u, p = d.get('username', '').strip(), d.get('password', '')
    if u in users and users[u]['password'] == hash_pw(p):
        session['username'] = u
        session['name']     = users[u].get('name', u)
        return jsonify({'success': True, 'name': session['name']})
    return jsonify({'success': False, 'message': 'Invalid username or password'})
 
@app.route('/api/signup', methods=['POST'])
def api_signup():
    d = request.get_json()
    u, p, name = d.get('username', '').strip(), d.get('password', ''), d.get('name', '').strip()
    if not u or not p or not name:
        return jsonify({'success': False, 'message': 'All fields required'})
    users = load_json(USERS_FILE)
    if u in users:
        return jsonify({'success': False, 'message': 'Username already exists'})
    users[u] = {'password': hash_pw(p), 'name': name, 'created': datetime.now().strftime('%Y-%m-%d')}
    save_json(users, USERS_FILE)
    session['username'] = u
    session['name']     = name
    return jsonify({'success': True, 'name': name})
 
@app.route('/api/predict', methods=['POST'])
def api_predict():
    d = request.get_json()
    try:
        result = predict_disease(
            float(d.get('fev1', 2.5)),
            float(d.get('fvc',  3.5)),
            int(d.get('age',   50)),
            int(d.get('smoke', 0))
        )
        # Save history only if logged in
        if 'username' in session:
            hist = load_json(HISTORY_FILE)
            u = session['username']
            if u not in hist:
                hist[u] = []
            hist[u].append({
                'date':       datetime.now().strftime('%d %b %Y %I:%M %p'),
                'fev1':       result['fev1'],
                'fvc':        result['fvc'],
                'ratio':      result['ratio'],
                'disease':    result['disease'],
                'confidence': result['confidence'],
                'stage':      result['stage'],
            })
            hist[u] = hist[u][-20:]
            save_json(hist, HISTORY_FILE)
        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
 
@app.route('/api/history')
def api_history():
    if 'username' not in session:
        return jsonify([])
    return jsonify(load_json(HISTORY_FILE).get(session['username'], []))
 
@app.route('/api/chat', methods=['POST'])
def api_chat():
    msg   = request.get_json().get('message', '').lower()
    reply = 'I can answer questions about COPD, FEV1, FVC, symptoms, treatments, diet, and exercises. Please ask!'
    for key, resp in CHAT.items():
        if key in msg:
            reply = resp
            break
    return jsonify({'reply': reply})
 
if __name__ == '__main__':
    app.run(debug=True, port=5000)
 











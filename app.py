import os
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from url_features import extract_url_features
from network_features import extract_network_features, get_feature_labels

# All files (templates, static, models) live in the same directory as app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, template_folder=BASE_DIR, static_folder=BASE_DIR)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB

# ── Load models once at startup ────────────────────────────────────────────

def _load(name):
    return joblib.load(os.path.join(BASE_DIR, name))

try:
    NET_MODEL   = _load('network_model.pkl')
    NET_SCALER  = _load('network_scaler.pkl')
    NET_CLASSES = _load('network_classes.pkl')
    URL_MODEL   = _load('url_model.pkl')
    URL_SCALER  = _load('url_scaler.pkl')
    URL_FEAT_NAMES = _load('url_feature_names.pkl')
    METRICS     = _load('metrics.pkl')
    MODELS_LOADED = True
except FileNotFoundError:
    NET_MODEL = NET_SCALER = NET_CLASSES = None
    URL_MODEL = URL_SCALER = URL_FEAT_NAMES = None
    METRICS = {}
    MODELS_LOADED = False
    print("WARNING: Model files not found. Run `python train_models.py` first.")


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', metrics=METRICS, models_loaded=MODELS_LOADED)


@app.route('/analyze_network', methods=['POST'])
def analyze_network():
    if not MODELS_LOADED:
        return jsonify({'error': 'Models not loaded. Run train_models.py first.'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded.'}), 400

    f = request.files['file']
    if not f.filename:
        return jsonify({'error': 'No file selected.'}), 400
    if not f.filename.lower().endswith('.csv'):
        return jsonify({'error': 'Only CSV files are supported.'}), 400

    feature_matrix, row_previews, err = extract_network_features(f)
    if err:
        return jsonify({'error': err}), 400

    X = np.array(feature_matrix)
    X_scaled = NET_SCALER.transform(X)
    all_proba = NET_MODEL.predict_proba(X_scaled)
    all_preds = NET_MODEL.predict(X_scaled)

    mean_proba = all_proba.mean(axis=0)
    top_idx = int(np.argmax(mean_proba))
    threat_label = NET_CLASSES[top_idx]
    confidence = float(mean_proba[top_idx])

    pred_counts = {c: 0 for c in NET_CLASSES}
    for p in all_preds:
        pred_counts[NET_CLASSES[p]] += 1

    importances = NET_MODEL.feature_importances_
    top3 = np.argsort(importances)[::-1][:3]
    feature_labels = get_feature_labels()
    key_features = [
        {'name': feature_labels[i], 'importance': round(float(importances[i]), 4)}
        for i in top3
    ]

    preview_cols = ['duration', 'protocol_type', 'src_bytes', 'dst_bytes', 'count', 'serror_rate']
    table_preview = [
        {col: row.get(col, 'N/A') for col in preview_cols}
        for row in (row_previews or [])[:5]
    ]

    summaries = {
        'Benign':       ('No threats detected. Traffic appears normal.',          'safe'),
        'DDoS':         ('High-volume flood traffic from concentrated sources.',  'critical'),
        'PortScan':     ('Systematic probe of multiple ports — reconnaissance.',  'high'),
        'Infiltration': ('Suspicious privileged activity — possible compromise.', 'critical'),
        'Botnet':       ('Periodic beaconing pattern — possible botnet C2.',      'high'),
    }
    summary, severity = summaries.get(threat_label, ('Unknown threat detected.', 'high'))

    return jsonify({
        'threat': threat_label, 'confidence': round(confidence * 100, 1),
        'severity': severity, 'summary': summary,
        'key_features': key_features, 'table_preview': table_preview,
        'preview_cols': preview_cols, 'rows_analyzed': len(feature_matrix),
        'class_distribution': pred_counts,
    })


@app.route('/check_url', methods=['POST'])
def check_url():
    if not MODELS_LOADED:
        return jsonify({'error': 'Models not loaded. Run train_models.py first.'}), 503

    data = request.get_json(silent=True) or {}
    url = data.get('url', '').strip() or request.form.get('url', '').strip()

    if not url:
        return jsonify({'error': 'No URL provided.'}), 400
    if len(url) > 2048:
        return jsonify({'error': 'URL too long (max 2048 characters).'}), 400

    try:
        feat_vector, feat_names, feat_dict = extract_url_features(url)
    except Exception as e:
        return jsonify({'error': f'Feature extraction failed: {str(e)}'}), 400

    X = URL_SCALER.transform([feat_vector])
    proba = URL_MODEL.predict_proba(X)[0]
    pred_idx = int(np.argmax(proba))
    verdict = 'Phishing' if pred_idx == 1 else 'Legitimate'
    confidence = float(proba[pred_idx])

    red_flags = []
    checks = [
        ('uses_https',        0, 'No HTTPS — connection is unencrypted'),
        ('has_ip_address',    1, 'IP address used instead of domain name'),
        ('at_symbol',         1, '@ symbol in URL (redirects to different host)'),
        ('suspicious_tld',    1, 'Suspicious top-level domain (e.g. .xyz, .tk, .ru)'),
        ('is_url_shortener',  1, 'URL shortening service — hides real destination'),
        ('brand_in_subdomain',1, 'Legitimate brand name used in subdomain (spoofing)'),
        ('brand_in_path',     1, 'Legitimate brand name found in URL path'),
        ('has_login_keyword', 1, 'Suspicious keywords: login / verify / secure / password'),
        ('double_slash',      1, 'Double slash in path — unusual redirection'),
        ('hex_encoding',      1, 'Hex-encoded characters detected (%XX)'),
        ('has_redirect',      1, 'Redirect parameter in query string'),
    ]
    for key, trigger_val, msg in checks:
        if feat_dict.get(key) == trigger_val:
            red_flags.append(msg)
    if feat_dict.get('url_length', 0) > 100:
        red_flags.append(f'Unusually long URL ({feat_dict["url_length"]} chars)')
    if feat_dict.get('subdomain_count', 0) >= 3:
        red_flags.append(f'Excessive subdomains ({feat_dict["subdomain_count"]}) — common phishing pattern')

    importances = URL_MODEL.feature_importances_
    top5 = np.argsort(importances)[::-1][:5]
    radar_data = [
        {'feature': URL_FEAT_NAMES[i].replace('_', ' ').title(),
         'value': round(float(feat_vector[i]), 4),
         'importance': round(float(importances[i]), 4)}
        for i in top5
    ]

    if verdict == 'Phishing':
        summary  = 'This URL displays characteristics commonly associated with phishing attacks.'
        severity = 'danger'
    else:
        summary  = 'This URL appears to be legitimate based on extracted features.'
        severity = 'safe'

    return jsonify({
        'verdict': verdict, 'confidence': round(confidence * 100, 1),
        'severity': severity, 'summary': summary,
        'red_flags': red_flags, 'radar_data': radar_data,
        'feature_count': len(feat_vector), 'url_analyzed': url,
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'models_loaded': MODELS_LOADED})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)

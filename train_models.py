"""
Training script for both ML models.
Run: python train_models.py

Saves all .pkl files to the current directory (no subfolders needed).
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from url_features import extract_url_features, FEATURE_NAMES

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

NETWORK_CLASSES = ['Benign', 'DDoS', 'PortScan', 'Infiltration', 'Botnet']


def _gen_network_samples(n_per_class=800):
    X, y = [], []

    for _ in range(n_per_class):
        x = [np.random.exponential(2), np.random.choice([0,1,2]),
             np.random.exponential(2000), np.random.exponential(1500),
             0, np.random.choice([0,0,0,1],p=[0.97,0.01,0.01,0.01]),
             0, np.random.poisson(1), 0, 1,
             0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
             np.random.randint(1,20), np.random.randint(1,15),
             0.01, 0.01, 0.0, 0.0,
             np.random.uniform(0.7,1.0), np.random.uniform(0.0,0.1),
             np.random.uniform(0.0,0.2), np.random.randint(10,100)]
        X.append(x); y.append(0)

    for _ in range(n_per_class):
        x = [np.random.uniform(0,0.5), np.random.choice([1,2]),
             np.random.exponential(60), np.random.exponential(10),
             0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
             np.random.randint(200,512), np.random.randint(200,512),
             np.random.uniform(0.7,1.0), np.random.uniform(0.7,1.0),
             np.random.uniform(0.0,0.1), np.random.uniform(0.0,0.1),
             np.random.uniform(0.9,1.0), np.random.uniform(0.0,0.05),
             np.random.uniform(0.0,0.05), np.random.randint(200,256)]
        X.append(x); y.append(1)

    for _ in range(n_per_class):
        x = [np.random.uniform(0,0.1), 0,
             np.random.exponential(20), 0,
             0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
             np.random.randint(100,512), np.random.randint(1,10),
             np.random.uniform(0.0,0.1), np.random.uniform(0.0,0.1),
             np.random.uniform(0.6,1.0), np.random.uniform(0.6,1.0),
             np.random.uniform(0.0,0.1), np.random.uniform(0.5,1.0),
             np.random.uniform(0.1,0.5), np.random.randint(50,256)]
        X.append(x); y.append(2)

    for _ in range(n_per_class):
        x = [np.random.exponential(30), 0,
             np.random.exponential(5000), np.random.exponential(8000),
             0,0,0, np.random.randint(2,15), np.random.randint(0,3), 1,
             np.random.randint(1,10),
             np.random.choice([0,1],p=[0.6,0.4]),
             np.random.choice([0,1],p=[0.7,0.3]),
             np.random.randint(0,5), np.random.randint(0,3),
             np.random.randint(0,2), np.random.randint(0,3), 0,0,0,
             np.random.randint(1,20), np.random.randint(1,10),
             0.0,0.0,0.0,0.0,
             np.random.uniform(0.3,0.8), np.random.uniform(0.1,0.5),
             np.random.uniform(0.0,0.3), np.random.randint(5,50)]
        X.append(x); y.append(3)

    for _ in range(n_per_class):
        x = [np.random.choice([60,120,300])+np.random.normal(0,2),
             np.random.choice([0,1]),
             np.random.exponential(500), np.random.exponential(200),
             0,0,0,0,0, np.random.choice([0,1]),
             0,0,0,0,0,0,0,0,0,0,
             np.random.randint(2,30), np.random.randint(1,5),
             np.random.uniform(0.0,0.2), np.random.uniform(0.0,0.2),
             np.random.uniform(0.0,0.2), np.random.uniform(0.0,0.2),
             np.random.uniform(0.8,1.0), np.random.uniform(0.0,0.1),
             np.random.uniform(0.1,0.4), np.random.randint(10,80)]
        X.append(x); y.append(4)

    return np.array(X), np.array(y)


print("Training Network Threat Detection model...")
X_net, y_net = _gen_network_samples(n_per_class=900)
X_tr, X_te, y_tr, y_te = train_test_split(X_net, y_net, test_size=0.2, random_state=RANDOM_STATE)

scaler_net = StandardScaler()
X_tr_s = scaler_net.fit_transform(X_tr)
X_te_s = scaler_net.transform(X_te)

clf_net = RandomForestClassifier(n_estimators=150, max_depth=18, random_state=RANDOM_STATE, n_jobs=-1)
clf_net.fit(X_tr_s, y_tr)

y_pred = clf_net.predict(X_te_s)
acc_net = accuracy_score(y_te, y_pred)
print(f"  Network model accuracy: {acc_net:.4f}")
print(classification_report(y_te, y_pred, target_names=NETWORK_CLASSES))

joblib.dump(clf_net,    'network_model.pkl')
joblib.dump(scaler_net, 'network_scaler.pkl')
joblib.dump(NETWORK_CLASSES, 'network_classes.pkl')
print("  Saved: network_model.pkl, network_scaler.pkl, network_classes.pkl")


# ── URL model ──────────────────────────────────────────────────────────────

LEGIT_BASES = ['google.com','github.com','amazon.com','microsoft.com','apple.com',
               'wikipedia.org','stackoverflow.com','reddit.com','youtube.com',
               'linkedin.com','twitter.com','bbc.co.uk','cnn.com','coursera.org']
LEGIT_PATHS = ['/about','/contact','/products','/blog','/news','/support',
               '/help','/faq','/login','/signup','/account','/settings',
               '/api/v1/data','/download/file.pdf','/gallery']
BRANDS = ['paypal','amazon','google','apple','microsoft','facebook',
          'instagram','netflix','ebay','chase','wellsfargo','bankofamerica']
BAD_TLDS = ['xyz','tk','ml','cf','gq','pw','ru','top','click','info','biz','online']
SEED_LEGIT = [
    'https://www.google.com/search?q=python',
    'https://github.com/scikit-learn/scikit-learn',
    'https://stackoverflow.com/questions/tagged/python',
    'https://en.wikipedia.org/wiki/Machine_learning',
    'https://docs.python.org/3/library/os.html',
]
SEED_PHISH = [
    'http://paypal.com.secure-login.xyz/verify?token=abc123',
    'http://192.168.1.1/admin/login.php',
    'http://bit.ly/3xAbCdEf',
    'http://apple-id-verify.tk/account/signin',
    'http://amazon-security-alert.cf/update-payment',
]

print("\nBuilding URL training dataset...")
rng = np.random.default_rng(RANDOM_STATE)
all_urls, all_labels = list(SEED_LEGIT), [0]*len(SEED_LEGIT)
all_urls += SEED_PHISH; all_labels += [1]*len(SEED_PHISH)

for _ in range(1200):
    base = rng.choice(LEGIT_BASES)
    ext  = rng.choice(LEGIT_PATHS)
    scheme = 'https' if rng.random() > 0.1 else 'http'
    all_urls.append(f'{scheme}://www.{base}{ext}'); all_labels.append(0)

for _ in range(1200):
    brand = rng.choice(BRANDS); tld = rng.choice(BAD_TLDS)
    rand_str = ''.join([str(rng.integers(0,9)) for _ in range(6)])
    url = rng.choice([
        f'http://{brand}.com.secure-{rand_str}.{tld}/login',
        f'http://{brand}-account-verify.{tld}/update?token={rand_str}',
        f'http://secure-{brand}.{tld}/signin?redirect=true',
        f'http://192.168.{rng.integers(0,255)}.{rng.integers(1,255)}/login.php?id={rand_str}',
        f'http://bit.ly/{rand_str}',
    ])
    all_urls.append(url); all_labels.append(1)

X_url_raw, valid_labels = [], []
for url, label in zip(all_urls, all_labels):
    try:
        feats, _, _ = extract_url_features(url)
        X_url_raw.append(feats); valid_labels.append(label)
    except Exception:
        pass

X_url = np.array(X_url_raw); y_url = np.array(valid_labels)
X_tr_u, X_te_u, y_tr_u, y_te_u = train_test_split(X_url, y_url, test_size=0.2, random_state=RANDOM_STATE)

scaler_url = StandardScaler()
clf_url = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
clf_url.fit(scaler_url.fit_transform(X_tr_u), y_tr_u)

acc_url = accuracy_score(y_te_u, clf_url.predict(scaler_url.transform(X_te_u)))
print(f"  URL model accuracy: {acc_url:.4f}")
print(classification_report(y_te_u, clf_url.predict(scaler_url.transform(X_te_u)),
                             target_names=['Legitimate','Phishing']))

joblib.dump(clf_url,    'url_model.pkl')
joblib.dump(scaler_url, 'url_scaler.pkl')
joblib.dump(FEATURE_NAMES, 'url_feature_names.pkl')

metrics = {
    'network': {'accuracy': round(acc_net*100,1), 'model': 'Random Forest (150 trees)',
                'features': 30, 'classes': NETWORK_CLASSES, 'dataset': 'Synthetic CICIDS2017-style'},
    'url':     {'accuracy': round(acc_url*100,1), 'model': 'Random Forest (150 trees)',
                'features': len(FEATURE_NAMES), 'classes': ['Legitimate','Phishing'],
                'dataset': 'Synthetic PhishTank-style'}
}
joblib.dump(metrics, 'metrics.pkl')
print("\nAll models trained and saved to current directory.")

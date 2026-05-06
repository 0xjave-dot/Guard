import re
import urllib.parse
import ipaddress
import math
from collections import Counter


SUSPICIOUS_TLDS = {
    '.xyz', '.tk', '.ml', '.ga', '.cf', '.gq', '.pw', '.top', '.click',
    '.link', '.download', '.ru', '.cn', '.ws', '.info', '.biz', '.cc',
    '.online', '.site', '.website', '.space', '.store', '.tech', '.club'
}

LEGITIMATE_BRANDS = [
    'paypal', 'google', 'microsoft', 'apple', 'amazon', 'facebook',
    'instagram', 'twitter', 'netflix', 'ebay', 'chase', 'wellsfargo',
    'bankofamerica', 'citibank', 'linkedin', 'dropbox', 'adobe'
]

URL_SHORTENERS = [
    'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'buff.ly',
    'adf.ly', 'short.link', 'rb.gy', 'cutt.ly', 'is.gd', 'tiny.cc'
]


def _entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def extract_url_features(url):
    features = {}
    raw = url.strip()

    try:
        parsed = urllib.parse.urlparse(raw if '://' in raw else 'http://' + raw)
        scheme = parsed.scheme or 'http'
        netloc = parsed.netloc or ''
        path = parsed.path or ''
        query = parsed.query or ''
        fragment = parsed.fragment or ''
        hostname = netloc.split(':')[0].lower()
        subdomain_parts = hostname.split('.')
        tld = '.' + subdomain_parts[-1] if subdomain_parts else ''
        domain_body = subdomain_parts[-2] if len(subdomain_parts) >= 2 else hostname
    except Exception:
        hostname = ''
        scheme = 'http'
        path = ''
        query = ''
        fragment = ''
        tld = ''
        domain_body = ''
        subdomain_parts = []

    features['url_length'] = len(raw)
    features['hostname_length'] = len(hostname)
    features['path_length'] = len(path)
    features['query_length'] = len(query)
    features['dot_count'] = raw.count('.')
    features['hyphen_count'] = raw.count('-')
    features['underscore_count'] = raw.count('_')
    features['slash_count'] = raw.count('/')
    features['question_mark_count'] = raw.count('?')
    features['equals_count'] = raw.count('=')
    features['at_symbol'] = 1 if '@' in raw else 0
    features['double_slash'] = 1 if '//' in raw[7:] else 0
    features['hex_encoding'] = 1 if '%' in raw else 0
    features['uses_https'] = 1 if scheme == 'https' else 0
    features['has_ip_address'] = 0
    try:
        ipaddress.ip_address(hostname)
        features['has_ip_address'] = 1
    except ValueError:
        pass

    digit_count = sum(c.isdigit() for c in raw)
    features['digit_ratio'] = digit_count / max(len(raw), 1)
    letter_count = sum(c.isalpha() for c in raw)
    features['letter_ratio'] = letter_count / max(len(raw), 1)
    features['suspicious_tld'] = 1 if tld in SUSPICIOUS_TLDS else 0
    features['is_url_shortener'] = 1 if any(s in hostname for s in URL_SHORTENERS) else 0
    features['subdomain_count'] = max(len(subdomain_parts) - 2, 0)
    features['path_depth'] = len([p for p in path.split('/') if p])

    features['brand_in_subdomain'] = 0
    subdomain = '.'.join(subdomain_parts[:-2]) if len(subdomain_parts) > 2 else ''
    for brand in LEGITIMATE_BRANDS:
        if brand in subdomain:
            features['brand_in_subdomain'] = 1
            break

    features['brand_in_path'] = 0
    for brand in LEGITIMATE_BRANDS:
        if brand in path.lower():
            features['brand_in_path'] = 1
            break

    features['hostname_entropy'] = _entropy(hostname)
    features['has_port'] = 1 if ':' in (hostname or '') else 0
    features['query_param_count'] = len(query.split('&')) if query else 0
    features['has_fragment'] = 1 if fragment else 0
    features['consecutive_digits'] = len(re.findall(r'\d{4,}', raw))
    features['has_login_keyword'] = 1 if any(
        kw in raw.lower() for kw in ['login', 'signin', 'verify', 'secure', 'account', 'update', 'confirm', 'banking', 'password']
    ) else 0
    features['has_redirect'] = 1 if any(kw in query.lower() for kw in ['redirect', 'url=', 'return=', 'goto=']) else 0
    features['domain_body_length'] = len(domain_body)
    features['tld_length'] = len(tld)

    return list(features.values()), list(features.keys()), features


FEATURE_NAMES = list(extract_url_features('http://example.com')[1])

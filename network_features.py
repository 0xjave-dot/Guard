import csv
import io


FEATURE_LABELS = [
    'duration', 'protocol_type_enc', 'src_bytes', 'dst_bytes', 'land',
    'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files',
    'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count'
]

PROTOCOL_MAP = {'tcp': 0, 'udp': 1, 'icmp': 2}


def _safe_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _row_to_features(row):
    protocol_raw = str(row.get('protocol_type', 'tcp')).lower().strip()
    protocol_enc = PROTOCOL_MAP.get(protocol_raw, 0)
    return [
        _safe_float(row.get('duration', 0)),
        protocol_enc,
        _safe_float(row.get('src_bytes', 0)),
        _safe_float(row.get('dst_bytes', 0)),
        _safe_float(row.get('land', 0)),
        _safe_float(row.get('wrong_fragment', 0)),
        _safe_float(row.get('urgent', 0)),
        _safe_float(row.get('hot', 0)),
        _safe_float(row.get('num_failed_logins', 0)),
        _safe_float(row.get('logged_in', 0)),
        _safe_float(row.get('num_compromised', 0)),
        _safe_float(row.get('root_shell', 0)),
        _safe_float(row.get('su_attempted', 0)),
        _safe_float(row.get('num_root', 0)),
        _safe_float(row.get('num_file_creations', 0)),
        _safe_float(row.get('num_shells', 0)),
        _safe_float(row.get('num_access_files', 0)),
        _safe_float(row.get('num_outbound_cmds', 0)),
        _safe_float(row.get('is_host_login', 0)),
        _safe_float(row.get('is_guest_login', 0)),
        _safe_float(row.get('count', 0)),
        _safe_float(row.get('srv_count', 0)),
        _safe_float(row.get('serror_rate', 0.0)),
        _safe_float(row.get('srv_serror_rate', 0.0)),
        _safe_float(row.get('rerror_rate', 0.0)),
        _safe_float(row.get('srv_rerror_rate', 0.0)),
        _safe_float(row.get('same_srv_rate', 0.0)),
        _safe_float(row.get('diff_srv_rate', 0.0)),
        _safe_float(row.get('srv_diff_host_rate', 0.0)),
        _safe_float(row.get('dst_host_count', 0)),
    ]


def extract_network_features(file_storage):
    try:
        raw = file_storage.read()
        try:
            content = raw.decode('utf-8')
        except UnicodeDecodeError:
            content = raw.decode('latin-1')

        reader = csv.DictReader(io.StringIO(content))
        fieldnames = [f.strip().lower() for f in (reader.fieldnames or [])]

        if not fieldnames:
            return None, None, "CSV file appears to be empty or has no headers."

        rows = []
        previews = []
        for i, row in enumerate(reader):
            normalized = {k.strip().lower(): v.strip() for k, v in row.items()}
            rows.append(normalized)
            if i < 5:
                previews.append(normalized)
            if i >= 500:
                break

        if not rows:
            return None, None, "CSV file contains no data rows."

        feature_matrix = [_row_to_features(r) for r in rows]
        return feature_matrix, previews, None

    except Exception as e:
        return None, None, f"Failed to parse file: {str(e)}"


def get_feature_labels():
    return FEATURE_LABELS

#!/usr/bin/env bash
# Generate a local ML-DSA-65 test PKI for n Sieve parties:
#   - ca.key, ca.crt         (unless --self-signed is set)
#   - party_<id>.key/.crt    with CN=party-<id> and SAN=DNS:party-<id>
#   - tls_peers.conf         mapping <id> -> SHA-256(DER SubjectPublicKeyInfo)
#
# Uses the OpenSSL binary in $OPENSSL (default: openssl), which must be
# OpenSSL >= 3.5 with ML-DSA-65 support.

set -euo pipefail

OPENSSL="${OPENSSL:-openssl}"
N=3
OUT_DIR=""
SELF_SIGNED=0
DAYS=365

usage() {
    cat >&2 <<EOF
Usage: $0 -n <parties> --out-dir <dir> [--self-signed] [--days <days>]
  -n <parties>      Number of parties, 1..255 (default: 3)
  --out-dir <dir>   Output directory for certificates, keys, and tls_peers.conf
  --self-signed     Emit self-signed per-party certificates (for SPKI pinning)
  --days <days>     Certificate validity period in days (default: 365)
  -h, --help        Show this help message
Environment:
  OPENSSL           OpenSSL >= 3.5 binary to invoke (default: openssl)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n) N="$2"; shift 2 ;;
        --out-dir|-o) OUT_DIR="$2"; shift 2 ;;
        --self-signed) SELF_SIGNED=1; shift ;;
        --days) DAYS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "${OUT_DIR}" ]]; then
    echo "Error: --out-dir is required" >&2
    usage
    exit 1
fi

if ! [[ "${N}" =~ ^[0-9]+$ ]] || (( N < 1 || N > 255 )); then
    echo "Error: -n must be an integer in 1..255 (got ${N})" >&2
    exit 1
fi

if ! command -v "${OPENSSL}" >/dev/null 2>&1; then
    echo "Error: openssl binary not found: ${OPENSSL}" >&2
    exit 1
fi

if ! "${OPENSSL}" genpkey -algorithm ML-DSA-65 >/dev/null 2>&1; then
    OSSL_VER="$("${OPENSSL}" version 2>/dev/null || echo unknown)"
    echo "Error: ${OPENSSL} (${OSSL_VER}) lacks ML-DSA-65 support; OpenSSL >= 3.5 is required." >&2
    echo "Build OpenSSL 3.5 with scripts/build_openssl.sh and set OPENSSL=<prefix>/bin/openssl." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
PEERS_FILE="${OUT_DIR}/tls_peers.conf"
: > "${PEERS_FILE}"
echo "# Sieve TLS peer SPKI SHA-256 table (n=${N})" >> "${PEERS_FILE}"

if (( SELF_SIGNED == 0 )); then
    CA_EXT="${OUT_DIR}/ca_ext.cnf"
    cat > "${CA_EXT}" <<'EOF'
[req]
distinguished_name = dn
x509_extensions = v3_ca
prompt = no

[dn]
CN = sieve-test-ca

[v3_ca]
basicConstraints = critical,CA:TRUE,pathlen:0
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
EOF
    "${OPENSSL}" genpkey -algorithm ML-DSA-65 -out "${OUT_DIR}/ca.key"
    chmod 600 "${OUT_DIR}/ca.key"
    "${OPENSSL}" req -new -x509 -key "${OUT_DIR}/ca.key" \
        -days "${DAYS}" -config "${CA_EXT}" -extensions v3_ca \
        -out "${OUT_DIR}/ca.crt" >/dev/null 2>&1
    rm -f "${CA_EXT}"
fi

for (( id = 1; id <= N; id++ )); do
    KEY_FILE="${OUT_DIR}/party_${id}.key"
    CRT_FILE="${OUT_DIR}/party_${id}.crt"
    CSR_FILE="${OUT_DIR}/party_${id}.csr"
    EXT_FILE="${OUT_DIR}/party_${id}_ext.cnf"

    "${OPENSSL}" genpkey -algorithm ML-DSA-65 -out "${KEY_FILE}"
    chmod 600 "${KEY_FILE}"

    cat > "${EXT_FILE}" <<EOF
[req]
distinguished_name = dn
req_extensions = v3_leaf
x509_extensions = v3_leaf
prompt = no

[dn]
CN = party-${id}

[v3_leaf]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = serverAuth,clientAuth
subjectAltName = DNS:party-${id}
EOF

    if (( SELF_SIGNED == 1 )); then
        "${OPENSSL}" req -new -x509 -key "${KEY_FILE}" \
            -days "${DAYS}" -config "${EXT_FILE}" -extensions v3_leaf \
            -out "${CRT_FILE}" >/dev/null 2>&1
    else
        "${OPENSSL}" req -new -key "${KEY_FILE}" -config "${EXT_FILE}" \
            -out "${CSR_FILE}" >/dev/null 2>&1
        "${OPENSSL}" x509 -req -in "${CSR_FILE}" \
            -CA "${OUT_DIR}/ca.crt" -CAkey "${OUT_DIR}/ca.key" \
            -CAcreateserial -days "${DAYS}" \
            -extfile "${EXT_FILE}" -extensions v3_leaf \
            -out "${CRT_FILE}" >/dev/null 2>&1
        rm -f "${CSR_FILE}" "${OUT_DIR}/ca.srl"
    fi
    rm -f "${EXT_FILE}"

    SPKI_HEX="$(
        "${OPENSSL}" x509 -in "${CRT_FILE}" -pubkey -noout \
            | "${OPENSSL}" pkey -pubin -outform DER \
            | "${OPENSSL}" dgst -sha256 \
            | awk '{print $NF}'
    )"
    echo "${id} ${SPKI_HEX}" >> "${PEERS_FILE}"
done

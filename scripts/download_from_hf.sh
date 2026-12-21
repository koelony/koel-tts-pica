#!/usr/bin/env bash
set -euo pipefail

REPO_ID="koelony/koel-tts-sulphurea-preview"
DEST_DIR="./models/koel-tts-sulphurea-preview"
REVISION="main"
VERIFY_SHA="1"

usage() {
  cat <<'EOF'
Download Koelony Sulphurea Preview BF16 weights from Hugging Face and verify SHA-256.

Usage:
  ./scripts/download_from_hf.sh [options]

Options:
  --repo ID         Hugging Face repo ID (default: koelony/koel-tts-sulphurea-preview)
  --dest DIR        Local output directory (default: ./models/koel-tts-sulphurea-preview)
  --revision REV    Git revision / branch / commit (default: main)
  --no-verify       Skip SHA-256 verification against SHA256SUMS.txt
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)
      REPO_ID="$2"
      shift 2
      ;;
    --dest)
      DEST_DIR="$2"
      shift 2
      ;;
    --revision)
      REVISION="$2"
      shift 2
      ;;
    --no-verify)
      VERIFY_SHA="0"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SHA_FILE="${ROOT_DIR}/SHA256SUMS.txt"

mkdir -p "${DEST_DIR}"

if command -v hf >/dev/null 2>&1; then
  hf download "${REPO_ID}" --revision "${REVISION}" --local-dir "${DEST_DIR}"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "${REPO_ID}" --revision "${REVISION}" --local-dir "${DEST_DIR}"
else
  echo "Error: neither 'hf' nor 'huggingface-cli' was found on PATH." >&2
  echo "Install huggingface_hub first: pip install -U huggingface_hub" >&2
  exit 1
fi

if [[ "${VERIFY_SHA}" == "1" && -f "${SHA_FILE}" ]]; then
  echo "Verifying SHA-256 against ${SHA_FILE}..."
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "${DEST_DIR}" && sha256sum -c "${SHA_FILE}")
  elif command -v shasum >/dev/null 2>&1; then
    (cd "${DEST_DIR}" && shasum -a 256 -c "${SHA_FILE}")
  else
    echo "Warning: neither sha256sum nor shasum found; skipping checksum check." >&2
  fi
fi

echo "Done: ${DEST_DIR}"

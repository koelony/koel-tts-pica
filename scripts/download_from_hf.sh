#!/usr/bin/env bash
set -euo pipefail

RELEASE_REPO="koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview"
DEST_DIR="./models/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview"
RELEASE_REVISION="61a8c42b11799eb03f00df75d9488b2c6e899258"
REPO_ID="$RELEASE_REPO"
REVISION=""
VERIFY_SHA="1"

usage() {
  cat <<'EOF'
Download Koelony Pica Preview BF16 weights from Hugging Face and verify SHA-256.

Usage:
  ./scripts/download_from_hf.sh [options]

Options:
  --repo ID         Hugging Face repo ID (default: koelony/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview)
  --dest DIR        Local output directory (default: ./models/Pica-Qwen3-TTS-1.7B-Cantonese-HK-Preview)
  --revision REV    Git revision / branch / commit (default: pinned preview commit, or main for other repos)
  --no-verify       Skip SHA-256 verification. SHA256SUMS.txt only covers the release this
                    checkout describes, so use this for another repo or revision.
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo|--dest|--revision)
      if [[ -z "${2:-}" || "$2" == -* ]]; then
        echo "Error: $1 needs a value" >&2
        exit 2
      fi
      ;;
  esac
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

if [[ -z "$REVISION" ]]; then
  if [[ "$REPO_ID" == "$RELEASE_REPO" ]]; then
    REVISION="$RELEASE_REVISION"
  else
    REVISION="main"
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SHA_FILE="${ROOT_DIR}/SHA256SUMS.txt"

SHA_CMD=()
if [[ "${VERIFY_SHA}" == "1" ]]; then
  if [[ ! -f "${SHA_FILE}" ]]; then
    echo "Error: ${SHA_FILE} not found. Pass --no-verify to download without checking." >&2
    exit 1
  elif command -v sha256sum >/dev/null 2>&1; then
    SHA_CMD=(sha256sum)
  elif command -v shasum >/dev/null 2>&1; then
    SHA_CMD=(shasum -a 256)
  else
    echo "Error: neither sha256sum nor shasum found. Pass --no-verify to download without checking." >&2
    exit 1
  fi
fi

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

if [[ "${VERIFY_SHA}" == "1" ]]; then
  echo "Verifying SHA-256 against ${SHA_FILE}..."
  if ! (cd "${DEST_DIR}" && "${SHA_CMD[@]}" -c "${SHA_FILE}"); then
    echo "Error: the files in ${DEST_DIR} do not match SHA256SUMS.txt." >&2
    echo "Run the download again, or pass --no-verify if you chose another --repo or --revision." >&2
    exit 1
  fi
fi

echo "Done: ${DEST_DIR}"

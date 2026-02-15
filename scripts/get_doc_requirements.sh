#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# --- Configuration ---
TAGS_DIR="apidocs/tags"

# External Tag File Configuration
TAG_URL="https://upload.cppreference.com/mwiki/images/f/f8/cppreference-doxygen-web.tag.xml"
TAG_FILE_NAME="cppreference-doxygen-web.tag.xml"
TAG_FILE_PATH="$TAGS_DIR/$TAG_FILE_NAME"

# doxyYoda theme — download release tarball from GitHub
DOXYYODA_VERSION="0.1.0"
DOXYYODA_URL="https://github.com/HaoZeke/doxyYoda/releases/download/v${DOXYYODA_VERSION}/doxyYoda_${DOXYYODA_VERSION}.tar.gz"
DOXYYODA_DIR="apidocs/doxyYoda"

# --- Logic ---

# 1. Get External Doxygen Tags
echo "--- Checking for Doxygen tag file ---"
mkdir -p "$TAGS_DIR"

if [ -f "$TAG_FILE_PATH" ]; then
    echo "Tag file '$TAG_FILE_NAME' already exists. Skipping download."
else
    echo "Tag file not found. Downloading from $TAG_URL..."
    curl -L "$TAG_URL" -o "$TAG_FILE_PATH"
    echo "Tag file downloaded successfully."
fi

echo ""

# 2. Get doxyYoda theme
echo "--- Checking for doxyYoda theme (v${DOXYYODA_VERSION}) ---"

if [ -d "$DOXYYODA_DIR" ] && [ -f "$DOXYYODA_DIR/version.txt" ]; then
    installed_version=$(cat "$DOXYYODA_DIR/version.txt")
    if [ "$installed_version" = "$DOXYYODA_VERSION" ]; then
        echo "doxyYoda v${DOXYYODA_VERSION} already present. Skipping download."
    else
        echo "Upgrading doxyYoda from v${installed_version} to v${DOXYYODA_VERSION}..."
        rm -rf "$DOXYYODA_DIR"
    fi
fi

if [ ! -d "$DOXYYODA_DIR" ]; then
    echo "Downloading doxyYoda v${DOXYYODA_VERSION}..."
    curl -L "$DOXYYODA_URL" -o "/tmp/doxyYoda_${DOXYYODA_VERSION}.tar.gz"
    mkdir -p "$(dirname "$DOXYYODA_DIR")"
    tar -xzf "/tmp/doxyYoda_${DOXYYODA_VERSION}.tar.gz" -C "$(dirname "$DOXYYODA_DIR")"
    rm -f "/tmp/doxyYoda_${DOXYYODA_VERSION}.tar.gz"
    echo "doxyYoda v${DOXYYODA_VERSION} installed to '$DOXYYODA_DIR'."
fi

echo ""
echo "Asset setup finished."

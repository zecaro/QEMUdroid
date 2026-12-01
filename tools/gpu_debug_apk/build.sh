#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${DIR}/../.." && pwd)"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
BT="${BUILD_TOOLS:-$(ls -d "${SDK}"/build-tools/* 2>/dev/null | sort -V | tail -n 1)}"
ANDROID_JAR="${ANDROID_JAR:-$(ls "${SDK}"/platforms/android-*/android.jar 2>/dev/null | sort -V | tail -n 1)}"

if [[ -z "${BT}" || ! -x "${BT}/d8" || -z "${ANDROID_JAR}" || ! -f "${ANDROID_JAR}" ]]; then
    echo "Android SDK build-tools/platform not found under ${SDK}. Set ANDROID_HOME." >&2
    exit 1
fi

BUILD="${DIR}/build"
rm -rf "${BUILD}"
mkdir -p "${BUILD}/classes" "${BUILD}/dex"

echo "[gpu_debug_apk] 1. Compiling Java sources..."
javac --release 11 -classpath "${ANDROID_JAR}" -d "${BUILD}/classes" \
    "${DIR}/src/com/qemudroid/gpudebug/MainActivity.java"

echo "[gpu_debug_apk] 2. Converting bytecode to DEX (d8)..."
"${BT}/d8" --min-api 28 --lib "${ANDROID_JAR}" --output "${BUILD}/dex" \
    $(find "${BUILD}/classes" -name '*.class')

echo "[gpu_debug_apk] 3. Linking APK manifest (aapt2)..."
"${BT}/aapt2" link \
    -o "${BUILD}/unsigned.apk" \
    -I "${ANDROID_JAR}" \
    --manifest "${DIR}/AndroidManifest.xml" \
    --min-sdk-version 28 \
    --target-sdk-version 33

echo "[gpu_debug_apk] 4. Packaging classes.dex..."
(cd "${BUILD}/dex" && zip -q -u "${BUILD}/unsigned.apk" classes.dex)

echo "[gpu_debug_apk] 5. Aligning & signing APK..."
"${BT}/zipalign" -f 4 "${BUILD}/unsigned.apk" "${BUILD}/aligned.apk"

KEYSTORE="${DIR}/debug.keystore"
if [[ ! -f "${KEYSTORE}" ]]; then
    keytool -genkeypair -v -keystore "${KEYSTORE}" -alias androiddebugkey \
        -keyalg RSA -keysize 2048 -validity 10000 \
        -storepass android -keypass android \
        -dname "CN=QEMUdroid,O=Research,C=BR" >/dev/null 2>&1
fi

OUT_APK="${BUILD}/GpuDebug.apk"
"${BT}/apksigner" sign --ks "${KEYSTORE}" --ks-pass pass:android --key-pass pass:android \
    --out "${OUT_APK}" "${BUILD}/aligned.apk"
"${BT}/apksigner" verify "${OUT_APK}"

echo "[gpu_debug_apk] Built signed APK: ${OUT_APK} ($(wc -c < "${OUT_APK}") bytes)"

# Package into a 64 MiB FAT32 virtual microSD card image for QEMUdroid MSDC1
SD_IMG="${ROOT}/emmc/sdcard.img"
SD_STAGE="${BUILD}/sd_stage"
mkdir -p "${SD_STAGE}" "${ROOT}/emmc"
cp "${OUT_APK}" "${SD_STAGE}/GpuDebug.apk"
rm -f "${SD_IMG}" "${BUILD}/sdcard.dmg"
hdiutil create -size 64m -fs MS-DOS -volname "QEMUSD" -layout MBRSPUD \
    -srcfolder "${SD_STAGE}" -format UDTO "${BUILD}/sdcard.cdr" >/dev/null
mv "${BUILD}/sdcard.cdr" "${SD_IMG}"
echo "[gpu_debug_apk] Packed virtual microSD image: ${SD_IMG}"

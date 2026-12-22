#!/usr/bin/env bash
# 手工构建 Android APK（无需 Gradle，避免首次构建下载大量依赖）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
JDK="${JAVA_HOME:-$ROOT/env/android-tools/jdk}"
SDK="${ANDROID_SDK_ROOT:-$ROOT/env/android-sdk}"
BUILD_TOOLS="$SDK/build-tools/34.0.0"
ANDROID_JAR="$SDK/platforms/android-34/android.jar"
OUT="${1:-$ROOT/dist/receipt_camera.apk}"

if [ ! -x "$JDK/bin/javac" ]; then
  echo "找不到 JDK：$JDK" >&2
  exit 1
fi
if [ ! -f "$ANDROID_JAR" ] || [ ! -x "$BUILD_TOOLS/aapt2" ]; then
  echo "找不到 Android SDK 34 平台或 build-tools 34.0.0：$SDK" >&2
  exit 1
fi

export JAVA_HOME="$JDK"
export PATH="$JDK/bin:$BUILD_TOOLS:$PATH"

cd "$HERE"
rm -rf build
mkdir -p build/classes build/dex build/gen

"$BUILD_TOOLS/aapt2" compile --dir res -o build/res.zip

"$BUILD_TOOLS/aapt2" link \
  -o build/base.apk \
  -I "$ANDROID_JAR" \
  --manifest AndroidManifest.xml \
  -R build/res.zip \
  -A assets \
  --java build/gen \
  --min-sdk-version 26 \
  --target-sdk-version 34 \
  --version-code 10 \
  --version-name 2.0.8 \
  -0 wasm \
  -0 onnx

# Windows（Git Bash/MSYS）下 aapt2.exe 会把 assets 路径写成反斜杠，Android 的 AssetManager
# 按正斜杠查找会读不到；用同目录脚本规范化未签名 APK 的 ZIP 文件名（Linux/macOS 上无操作）。
if command -v python3 >/dev/null 2>&1; then
  python3 "$HERE/fix_zip_names.py" build/base.apk
elif command -v python >/dev/null 2>&1; then
  python "$HERE/fix_zip_names.py" build/base.apk
else
  echo "找不到 python：构建需要 python 规范化 ZIP 文件名" >&2
  exit 1
fi

mapfile -t JAVA_SOURCES < <(find src build/gen -name '*.java' -print)
"$JDK/bin/javac" -source 8 -target 8 -encoding UTF-8 \
  -classpath "$ANDROID_JAR" -d build/classes "${JAVA_SOURCES[@]}"

mapfile -t CLASS_FILES < <(find build/classes -name '*.class' -print)
"$BUILD_TOOLS/d8" --lib "$ANDROID_JAR" --min-api 26 --output build/dex "${CLASS_FILES[@]}"

( cd build && zip -q -j base.apk dex/classes.dex )
"$BUILD_TOOLS/zipalign" -f 4 build/base.apk build/aligned.apk

KEYSTORE="$HERE/debug.keystore"
if [ ! -f "$KEYSTORE" ]; then
  "$JDK/bin/keytool" -genkeypair -v \
    -keystore "$KEYSTORE" \
    -storepass android -keypass android \
    -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US" >/dev/null
fi

mkdir -p "$(dirname "$OUT")"
"$BUILD_TOOLS/apksigner" sign \
  --ks "$KEYSTORE" --ks-pass pass:android --key-pass pass:android \
  --v1-signing-enabled true --v2-signing-enabled true --v3-signing-enabled true \
  --v4-signing-enabled false --out "$OUT" build/aligned.apk

"$BUILD_TOOLS/apksigner" verify --verbose "$OUT"
echo "APK 输出：$OUT"

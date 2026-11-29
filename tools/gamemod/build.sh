#!/bin/bash
# repack tools/gamemod/game.droid into the original APK, align + sign -> game_mod.apk
set -e; cd "$(dirname "$0")"
export JAVA_HOME=../jdk PATH=../jdk/bin:$PATH; BT=../android-sdk/build-tools/34.0.0
rm -rf build && mkdir -p build/assets && cp game_original.apk build/mod.apk && cp ${DROID:-game.droid} build/assets/game.droid
(cd build && zip -q -d mod.apk 'META-INF/*.SF' 'META-INF/*.RSA' 'META-INF/*.MF' 2>/dev/null; zip -q mod.apk assets/game.droid)
$BT/zipalign -f -p 4 build/mod.apk build/mod_aligned.apk
$BT/apksigner sign --ks mod.keystore --ks-pass pass:modpass --out ${OUT:-game_mod.apk} build/mod_aligned.apk
rm -rf build; ls -la ${OUT:-game_mod.apk}

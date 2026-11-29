#!/bin/bash
# usage: tools/emu.sh N [extra emulator args]   -> boots AVD tankN (cloned from tank0) on port 5554+2N
cd "$(dirname "$0")"
export JAVA_HOME=$PWD/jdk ANDROID_SDK_ROOT=$PWD/android-sdk ANDROID_HOME=$PWD/android-sdk ANDROID_AVD_HOME=$PWD/avd
N=$1; shift
if [ ! -d avd/tank$N.avd ]; then
  cp -r avd/tank0.avd avd/tank$N.avd
  sed "s#tank0.avd#tank$N.avd#g; s#tank0#tank$N#g" avd/tank0.ini > avd/tank$N.ini
  rm -f avd/tank$N.avd/*.lock 2>/dev/null; rm -rf avd/tank$N.avd/*.lock.d 2>/dev/null
  sed -i "s/^hw.ramSize=.*/hw.ramSize=1536/" avd/tank$N.avd/config.ini
  sed -i "s#tank0#tank$N#g" avd/tank$N.avd/config.ini
fi
ADBS="platform-tools/adb -s emulator-$((5554 + 2*N))"
PORT=$((5554 + 2*N))
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia DISPLAY=${DISPLAY:-:1} nohup android-sdk/emulator/emulator -avd tank$N -port $PORT -no-snapshot -no-boot-anim \
  -no-audio -accel on ${EMU_GPU:--gpu host} "$@" > avd/tank$N.log 2>&1 &
echo "emulator-$PORT"
# once booted: lock landscape, cut network (ads), keep screen on
( $ADBS wait-for-device; until [ "$($ADBS shell getprop sys.boot_completed | tr -d '\r')" = "1" ]; do sleep 2; done
  $ADBS shell settings put system accelerometer_rotation 0; $ADBS shell settings put system user_rotation 1
  $ADBS shell svc wifi disable; $ADBS shell svc data disable
  $ADBS shell settings put system screen_off_timeout 2147483647 ) >/dev/null 2>&1 &

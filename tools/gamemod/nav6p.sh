#!/bin/bash
# from the main menu of the (modded) game on emulator-5554: Team vs Team 6 -> 6P -> sand killing map (row1 col1, rmTank6P)
A="$(dirname "$0")/../platform-tools/adb -s ${SERIAL:-emulator-5554}"
$A shell input swipe 1335 882 1335 882 120; sleep 2.5
$A shell input swipe 1620 525 1620 525 120; sleep 2.5
$A shell input swipe ${TILE_X:-291} ${TILE_Y:-177} ${TILE_X:-291} ${TILE_Y:-177} 120; sleep 4

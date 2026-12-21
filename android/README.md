# Fyodor for Android

The native Java client runs on Android 8.0 or newer. Inference runs on the
computer hosting Fyodor. Start the [remote gateway](../scripts/remote/) with a
certificate matching the hostname or IP address you use on the phone. Android
must trust its issuing CA through the system or the device's user CA store.

1. Enter the gateway address, for example `wss://host:8443/ws`.
2. Paste the 64-hex-character `FYODOR_REMOTE_TOKEN` from that gateway.
3. Choose a loaded generation model by its numeric ID. If the list is empty,
   load a model on the computer and tap **Refresh models**.
4. Send a message. **Stop** cancels a reply in progress. **Chats** lets you
   start a conversation or resume one. **Menu** includes reply length, history
   removal and disconnect.

## Update the app

Tap **Get updates on GitHub** on the connection screen or in **Menu** during
a chat. The menu shows the installed version. This opens the
[latest Fyodor release](https://github.com/Colin1337X/fyodor/releases/latest)
in your browser without sending your gateway address, token or messages.
There are no background update checks.

Download the new `Fyodor-<version>-android.apk`, verify its SHA-256 digest
against `SHA256SUMS.txt` and open the APK. Choose **Update** to keep the
existing app data. If Android reports a conflicting signing identity, check
that you downloaded an official release before proceeding. See the
[signing notes](#signed-android-releases) for debug installations.

## Connection and local history

The client requires WSS and checks certificates and hostnames. The token is
never written to preferences. Chat history is kept in memory for the session
by default. Saving recent chats is optional and stores up to 12 conversations
of 24 turns each as private app data on the device, keyed by server address.
Turning off saving leaves earlier saved conversations intact. **Clear recent
chats** deletes saved chats for the connected server. Each request includes
at most the last 12 turns and the new message.

## Local debug build

On Windows, set JAVA_HOME to JDK 17 and ANDROID_HOME to an SDK containing
platform 35 and build tools 35.0.0. Run from the repository root.

```powershell
$output = Join-Path $env:LOCALAPPDATA 'Fyodor\android\output'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\android\build.ps1 -OutputDir $output
```

The script also accepts `-JavaHome`, `-AndroidJar` and `-BuildTools` for custom
SDK layouts. It checks pinned dependency hashes, builds with the desktop
Android icons, and verifies the APK signature and alignment. Install
`Fyodor-Android-debug.apk` from the output directory. Keep the local debug
keystore for future updates. The standard debug credentials provide no
release signing security. Never publish the output directory or its keys.

## Signed Android releases

Use PowerShell 7 on Windows with the same SDK paths. From the repository root,
run the following command under the Windows account that owns the signing key.

```powershell
pwsh -NoProfile -File .\android\build.ps1 -Release
```

The release build refuses a debuggable APK, verifies Android v2 and v3
signatures and checks the signing certificate against the saved public
certificate. Publish only `Fyodor-<version>-android.apk` from the output
directory. Install a release over an earlier APK only if the signing
identity matches. To switch from a debug build, save anything needed
from the app and uninstall that build first.

For a new, independently distributed app with no previous release, adding
`-InitializeReleaseKey` creates a dedicated PKCS#12 identity with a random
password. This option refuses to overwrite an existing identity. Reuse the
original key for every subsequent update. If the key is missing, restore it
from a secure backup before building. The credentials use Windows
[current-user DPAPI](https://learn.microsoft.com/en-us/dotnet/api/system.security.cryptography.dataprotectionscope)
and depend on the original Windows profile. See the Android
[app signing guide](https://developer.android.com/studio/publish/app-signing)
and [apksigner reference](https://developer.android.com/tools/apksigner).

## Transport test

With Node 22+, the JDK, OpenSSL and curl on PATH, install the gateway
dependencies and run this smoke test against an ephemeral loopback gateway.

```powershell
npm ci --prefix scripts/remote
node android/tests/remote.mjs $output
```

The test compiles the same transport against a standalone JSON library on
the JVM. It verifies authentication, model discovery, streamed Unicode and
cancellation using a temporary TLS certificate and a simulated inference
server. Device UI and installation testing require an Android device or emulator.
